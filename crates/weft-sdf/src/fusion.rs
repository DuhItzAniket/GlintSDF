//! Multi-target multi-cell correlation windowing, circle-intersection geometric
//! association, damped 2D Gauss-Newton range trilateration, weighted least-squares
//! 2D Doppler velocity reconstruction, and Constant-Velocity Multi-Target Extended
//! Kalman Filter (`MultiTargetEkf`) with exact Hungarian assignment, Mahalanobis
//! $\chi^2$ gating, $M$-of-$N$ track confirmation, and NLoS coasting.
//!
//! Zero `unsafe` code and zero heap allocations on the fusion & tracking hot path.

use crate::inference::RawDetection;
use glint_proto::{StageTimestamps, TargetClass, MAX_TARGETS_PER_CPI, NUM_DOPPLER_BINS};

/// Maximum number of gNB cells tracked concurrently in the correlation window.
pub const MAX_CELLS: usize = 64;

/// Maximum number of simultaneous active spatial tracks (zero-allocation fixed table).
pub const MAX_TRACKS: usize = 32;

/// Known 2D coordinates of a gNB base station in the urban scene (meters).
#[derive(Debug, Clone, Copy)]
pub struct GnbGeometry {
    pub cell_id: u16,
    pub x_m: f32,
    pub y_m: f32,
}

/// Default 4-gNB Munich street-canyon layout (20 m x 20 m intersection).
pub fn default_urban_gnb_layout(num_cells: usize) -> Vec<GnbGeometry> {
    let base = [
        GnbGeometry {
            cell_id: 0,
            x_m: 0.0,
            y_m: 0.0,
        },
        GnbGeometry {
            cell_id: 1,
            x_m: 20.0,
            y_m: 0.0,
        },
        GnbGeometry {
            cell_id: 2,
            x_m: 20.0,
            y_m: 20.0,
        },
        GnbGeometry {
            cell_id: 3,
            x_m: 0.0,
            y_m: 20.0,
        },
    ];
    (0..num_cells)
        .map(|i| {
            let b = base[i % 4];
            let ring = (i / 4) as f32 * 25.0;
            GnbGeometry {
                cell_id: i as u16,
                x_m: b.x_m + ring,
                y_m: b.y_m,
            }
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
struct CellEpochObs {
    valid: bool,
    cell_id: u16,
    count: usize,
    detections: [RawDetection; MAX_TARGETS_PER_CPI],
    timestamps: StageTimestamps,
}

impl Default for CellEpochObs {
    fn default() -> Self {
        Self {
            valid: false,
            cell_id: 0,
            count: 0,
            detections: [RawDetection::default(); MAX_TARGETS_PER_CPI],
            timestamps: StageTimestamps::default(),
        }
    }
}

/// Fused multi-cell observation for one target in a CPI epoch.
#[derive(Debug, Clone, Copy)]
pub struct FusedTarget {
    pub cpi_epoch: u32,
    pub target_class: TargetClass,
    pub confidence: f32,
    pub contributing_cells_mask: u32,
    pub num_cells: u8,
    pub range_m: f32,
    pub pos_x_m: f32,
    pub pos_y_m: f32,
    pub vel_x_mps: f32,
    pub vel_y_mps: f32,
    pub speed_mps: f32,
    pub aoa_deg: f32,
    /// Preserves the freshest RF ingress and Cleave timestamps among contributing cells.
    pub timestamps: StageTimestamps,
}

impl Default for FusedTarget {
    fn default() -> Self {
        Self {
            cpi_epoch: 0,
            target_class: TargetClass::Unknown,
            confidence: 0.0,
            contributing_cells_mask: 0,
            num_cells: 0,
            range_m: 0.0,
            pos_x_m: 0.0,
            pos_y_m: 0.0,
            vel_x_mps: 0.0,
            vel_y_mps: 0.0,
            speed_mps: 0.0,
            aoa_deg: 0.0,
            timestamps: StageTimestamps::default(),
        }
    }
}

/// Number of concurrent in-flight CPI epochs buffered in [`MultiCellCorrelator`]
/// so faster lock-free per-cell DSP workers never clobber a pending epoch before
/// straggler cells finish (zero heap allocation).
const EPOCH_RING: usize = 4;

#[derive(Debug, Clone, Copy)]
struct EpochBucket {
    epoch: u32,
    emitted: bool,
    cells: [CellEpochObs; MAX_CELLS],
}

impl Default for EpochBucket {
    fn default() -> Self {
        Self {
            epoch: u32::MAX,
            emitted: false,
            cells: [CellEpochObs::default(); MAX_CELLS],
        }
    }
}

/// Time-aligned multi-cell correlation window with a 4-epoch zero-allocation ring
/// buffer, multi-target circle-intersection hypothesis clustering, damped 2D
/// Gauss-Newton range trilateration, and weighted least-squares 2D Doppler velocity.
pub struct MultiCellCorrelator {
    gnbs: Vec<GnbGeometry>,
    window_ns: u64,
    min_cells_for_fusion: usize,
    buckets: Box<[EpochBucket; EPOCH_RING]>,
}

impl MultiCellCorrelator {
    pub fn new(gnbs: Vec<GnbGeometry>, window_ns: u64, min_cells_for_fusion: usize) -> Self {
        Self {
            gnbs,
            window_ns,
            min_cells_for_fusion: min_cells_for_fusion.max(1),
            buckets: Box::new([EpochBucket::default(); EPOCH_RING]),
        }
    }

    /// Inserts all detections (possibly 0 for clutter-only CPIs) from one gNB cell
    /// for `cpi_epoch`.
    ///
    /// Returns `None` while waiting for `min_cells_for_fusion` cells to report for
    /// `cpi_epoch`. Once enough cells have reported, associates and fuses up to
    /// [`MAX_TARGETS_PER_CPI`] simultaneous targets into `out` and returns `Some(count)`.
    pub fn push_multi(
        &mut self,
        cell_id: u16,
        cpi_epoch: u32,
        detections: &[RawDetection],
        timestamps: StageTimestamps,
        out: &mut [FusedTarget; MAX_TARGETS_PER_CPI],
    ) -> Option<usize> {
        let b_idx = (cpi_epoch as usize) % EPOCH_RING;

        // Reset bucket if it belongs to an older epoch.
        if self.buckets[b_idx].epoch != cpi_epoch {
            if self.buckets[b_idx].epoch != u32::MAX && self.buckets[b_idx].epoch > cpi_epoch {
                // Very late straggler from an already-evicted older epoch.
                return None;
            }
            self.buckets[b_idx].epoch = cpi_epoch;
            self.buckets[b_idx].emitted = false;
            for entry in &mut self.buckets[b_idx].cells {
                entry.valid = false;
            }
        }
        if self.buckets[b_idx].emitted {
            return None;
        }

        let slot = (cell_id as usize) % MAX_CELLS;
        let mut obs = CellEpochObs {
            valid: true,
            cell_id,
            count: detections.len().min(MAX_TARGETS_PER_CPI),
            detections: [RawDetection::default(); MAX_TARGETS_PER_CPI],
            timestamps,
        };
        obs.detections[..obs.count].copy_from_slice(&detections[..obs.count]);
        self.buckets[b_idx].cells[slot] = obs;

        let ref_ns = timestamps.t_cleave_done_ns;
        let mut active_slots = [0usize; MAX_CELLS];
        let mut active_count = 0usize;

        for (i, entry) in self.buckets[b_idx].cells.iter_mut().enumerate() {
            if !entry.valid {
                continue;
            }
            let age_ns = ref_ns.saturating_sub(entry.timestamps.t_cleave_done_ns);
            if age_ns > self.window_ns {
                entry.valid = false;
            } else {
                active_slots[active_count] = i;
                active_count += 1;
            }
        }

        if active_count < self.min_cells_for_fusion {
            return None;
        }

        // Snapshot active cell geometries and track which per-cell detections are consumed.
        let mut cell_pos = [(0.0f32, 0.0f32); MAX_CELLS];
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        let mut total_dets = 0usize;
        for (k, &s_idx) in active_slots[..active_count].iter().enumerate() {
            let cid = self.buckets[b_idx].cells[s_idx].cell_id;
            let g = self.gnb_pos(cid).unwrap_or(GnbGeometry {
                cell_id: cid,
                x_m: 0.0,
                y_m: 0.0,
            });
            cell_pos[k] = (g.x_m, g.y_m);
            cx += g.x_m;
            cy += g.y_m;
            total_dets += self.buckets[b_idx].cells[s_idx].count;
        }
        let centroid = (cx / active_count as f32, cy / active_count as f32);

        let mut used = [[false; MAX_TARGETS_PER_CPI]; MAX_CELLS];
        let mut n_fused = 0usize;

        if active_count == 1 && total_dets > 0 {
            // Single-cell fallback: emit each detection along bearing / +45 deg ray.
            let entry = self.buckets[b_idx].cells[active_slots[0]];
            let (gx, gy) = cell_pos[0];
            for i in 0..entry.count.min(MAX_TARGETS_PER_CPI) {
                let d = entry.detections[i];
                let angle_rad = if d.aoa_deg.abs() > 1e-3 {
                    d.aoa_deg.to_radians()
                } else {
                    std::f32::consts::FRAC_PI_4
                };
                let px = gx + d.range_m * angle_rad.cos();
                let py = gy + d.range_m * angle_rad.sin();
                let vx = d.radial_velocity_mps * angle_rad.cos();
                let vy = d.radial_velocity_mps * angle_rad.sin();
                out[n_fused] = FusedTarget {
                    cpi_epoch,
                    target_class: d.target_class,
                    confidence: d.confidence,
                    contributing_cells_mask: if d.cell_id < 32 { 1u32 << d.cell_id } else { 0 },
                    num_cells: 1,
                    range_m: (px * px + py * py).sqrt(),
                    pos_x_m: px,
                    pos_y_m: py,
                    vel_x_mps: vx,
                    vel_y_mps: vy,
                    speed_mps: d.radial_velocity_mps.abs(),
                    aoa_deg: py.atan2(px).to_degrees(),
                    timestamps: entry.timestamps,
                };
                n_fused += 1;
            }
        } else if active_count >= 2 && total_dets > 0 {
            // Multi-target geometric hypothesis clustering via pairwise circle intersections.
            const RANGE_GATE_M: f32 = 1.85;
            // Greedy loop prioritizes 4-cell, then 3-cell, then 2-cell clusters (marking
            // consumed detections); M-of-N EKF confirmation filters transient 1-CPI ghosts.
            let min_support = 2usize;

            while n_fused < MAX_TARGETS_PER_CPI {
                let mut best_support = 0usize;
                let mut best_score = f32::INFINITY;
                let mut best_init = centroid;
                let mut best_assign = [usize::MAX; MAX_CELLS];

                for a in 0..active_count {
                    let obs_a = &self.buckets[b_idx].cells[active_slots[a]];
                    let (xa, ya) = cell_pos[a];
                    for ia in 0..obs_a.count {
                        if used[a][ia] {
                            continue;
                        }
                        let ra = obs_a.detections[ia].range_m;

                        for b in (a + 1)..active_count {
                            let obs_b = &self.buckets[b_idx].cells[active_slots[b]];
                            let (xb, yb) = cell_pos[b];
                            for ib in 0..obs_b.count {
                                if used[b][ib] {
                                    continue;
                                }
                                let rb = obs_b.detections[ib].range_m;

                                let Some(pts) = circle_intersections(xa, ya, ra, xb, yb, rb) else {
                                    continue;
                                };
                                for &(px, py) in &pts {
                                    if !px.is_finite()
                                        || !py.is_finite()
                                        || !(-35.0..=145.0).contains(&px)
                                        || !(-35.0..=145.0).contains(&py)
                                    {
                                        continue;
                                    }

                                    // Match every cell's closest unused detection within RANGE_GATE_M.
                                    let mut assign = [usize::MAX; MAX_CELLS];
                                    assign[a] = ia;
                                    assign[b] = ib;
                                    let mut support = 2usize;
                                    let mut resid_sum = ((px - xa).hypot(py - ya) - ra).abs()
                                        + ((px - xb).hypot(py - yb) - rb).abs();

                                    for c in 0..active_count {
                                        if c == a || c == b {
                                            continue;
                                        }
                                        let obs_c = &self.buckets[b_idx].cells[active_slots[c]];
                                        let (xc, yc) = cell_pos[c];
                                        let expected_r = (px - xc).hypot(py - yc);
                                        let mut best_ic = usize::MAX;
                                        let mut best_err = RANGE_GATE_M;
                                        for ic in 0..obs_c.count {
                                            if used[c][ic] {
                                                continue;
                                            }
                                            let err = (obs_c.detections[ic].range_m - expected_r).abs();
                                            if err < best_err {
                                                best_err = err;
                                                best_ic = ic;
                                            }
                                        }
                                        if best_ic != usize::MAX {
                                            assign[c] = best_ic;
                                            support += 1;
                                            resid_sum += best_err;
                                        }
                                    }

                                    // Slight interior preference resolves 2-cell mirror ambiguity cleanly.
                                    let dist_centroid = (px - centroid.0).hypot(py - centroid.1);
                                    let mean_resid = resid_sum / support as f32;
                                    let score = mean_resid + 0.015 * dist_centroid;

                                    if support > best_support
                                        || (support == best_support && score < best_score)
                                    {
                                        best_support = support;
                                        best_score = score;
                                        best_init = (px, py);
                                        best_assign = assign;
                                    }
                                }
                            }
                        }
                    }
                }

                if best_support < min_support {
                    break;
                }

                // Refine target via damped Gauss-Newton trilateration + WLS 2D velocity.
                let fused = self.solve_single_cluster(
                    b_idx,
                    cpi_epoch,
                    &active_slots[..active_count],
                    &cell_pos[..active_count],
                    &best_assign[..active_count],
                    best_init,
                    timestamps,
                );

                // Mark detections consumed and avoid emitting near-duplicate spatial ghost.
                for c in 0..active_count {
                    let det_idx = best_assign[c];
                    if det_idx != usize::MAX {
                        used[c][det_idx] = true;
                    }
                }

                let is_dup = out[..n_fused]
                    .iter()
                    .any(|prev| (prev.pos_x_m - fused.pos_x_m).hypot(prev.pos_y_m - fused.pos_y_m) < 0.75);
                if !is_dup {
                    out[n_fused] = fused;
                    n_fused += 1;
                }
            }
        }

        // Clear consumed epoch entries and mark epoch emitted.
        for &s_idx in &active_slots[..active_count] {
            self.buckets[b_idx].cells[s_idx].valid = false;
        }
        self.buckets[b_idx].emitted = true;

        Some(n_fused)
    }

    /// Backward-compatible single-detection push wrapper.
    pub fn push(
        &mut self,
        detection: RawDetection,
        timestamps: StageTimestamps,
    ) -> Option<FusedTarget> {
        let cpi_epoch = detection.frame_seq / (NUM_DOPPLER_BINS as u32);
        let mut out = [FusedTarget::default(); MAX_TARGETS_PER_CPI];
        let n = self.push_multi(
            detection.cell_id,
            cpi_epoch,
            &[detection],
            timestamps,
            &mut out,
        )?;
        if n > 0 {
            Some(out[0])
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_single_cluster(
        &self,
        b_idx: usize,
        cpi_epoch: u32,
        active_slots: &[usize],
        cell_pos: &[(f32, f32)],
        assign: &[usize],
        init_pos: (f32, f32),
        fallback_ts: StageTimestamps,
    ) -> FusedTarget {
        let mut gx = [0.0f32; MAX_CELLS];
        let mut gy = [0.0f32; MAX_CELLS];
        let mut ranges = [0.0f32; MAX_CELLS];
        let mut vrads = [0.0f32; MAX_CELLS];
        let mut weights = [0.0f32; MAX_CELLS];
        let mut n = 0usize;

        let mut mask = 0u32;
        let mut weight_sum = 0.0f32;
        let mut weighted_conf = 0.0f32;
        let mut class_votes = [0.0f32; 4];
        let mut fused_ts = fallback_ts;

        for c in 0..active_slots.len() {
            let det_idx = assign[c];
            if det_idx == usize::MAX {
                continue;
            }
            let obs = &self.buckets[b_idx].cells[active_slots[c]];
            let det = obs.detections[det_idx];
            if det.cell_id < 32 {
                mask |= 1u32 << det.cell_id;
            }
            let w = det.snr_db.max(1.0);
            gx[n] = cell_pos[c].0;
            gy[n] = cell_pos[c].1;
            ranges[n] = det.range_m;
            vrads[n] = det.radial_velocity_mps;
            weights[n] = w;
            n += 1;

            weight_sum += w;
            weighted_conf += det.confidence * w;
            let cls_idx = (det.target_class as usize).min(3);
            class_votes[cls_idx] += w * det.confidence.max(0.1);

            if obs.timestamps.t_rf_ingress_ns > fused_ts.t_rf_ingress_ns {
                fused_ts.t_rf_ingress_ns = obs.timestamps.t_rf_ingress_ns;
                fused_ts.t_cleave_done_ns = obs.timestamps.t_cleave_done_ns;
            }
        }

        // Majority SNR*confidence weighted class vote across contributing cells.
        let mut best_cls = 1usize;
        let mut best_vote = -1.0f32;
        for (i, &v) in class_votes.iter().enumerate().skip(1) {
            if v > best_vote {
                best_vote = v;
                best_cls = i;
            }
        }
        let target_class = TargetClass::from_u8(best_cls as u8);

        // Step 1: 8-iteration damped Gauss-Newton range trilateration initialized at circle intersection.
        let mut px = init_pos.0;
        let mut py = init_pos.1;
        if n >= 2 {
            for _ in 0..8 {
                let mut h00 = 1e-3f32;
                let mut h01 = 0.0f32;
                let mut h11 = 1e-3f32;
                let mut b0 = 0.0f32;
                let mut b1 = 0.0f32;

                for k in 0..n {
                    let dx = px - gx[k];
                    let dy = py - gy[k];
                    let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
                    let jx = dx / dist;
                    let jy = dy / dist;
                    let resid = ranges[k] - dist;
                    let w = weights[k];

                    h00 += w * jx * jx;
                    h01 += w * jx * jy;
                    h11 += w * jy * jy;
                    b0 += w * jx * resid;
                    b1 += w * jy * resid;
                }

                let det = h00 * h11 - h01 * h01;
                if det.abs() < 1e-6 {
                    break;
                }
                let step_x = (h11 * b0 - h01 * b1) / det;
                let step_y = (-h01 * b0 + h00 * b1) / det;
                px += step_x.clamp(-3.0, 3.0);
                py += step_y.clamp(-3.0, 3.0);
                if step_x * step_x + step_y * step_y < 1e-7 {
                    break;
                }
            }
        }
        px = px.clamp(-50.0, 150.0);
        py = py.clamp(-50.0, 150.0);

        // Step 2: Weighted Least-Squares 2D velocity reconstruction (u_k . v = v_rad_k).
        let (vel_x_mps, vel_y_mps) = if n >= 2 {
            let mut a00 = 1e-3f32;
            let mut a01 = 0.0f32;
            let mut a11 = 1e-3f32;
            let mut rhs0 = 0.0f32;
            let mut rhs1 = 0.0f32;

            for k in 0..n {
                let dx = px - gx[k];
                let dy = py - gy[k];
                let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
                let ux = dx / dist;
                let uy = dy / dist;
                let w = weights[k];

                a00 += w * ux * ux;
                a01 += w * ux * uy;
                a11 += w * uy * uy;
                rhs0 += w * ux * vrads[k];
                rhs1 += w * uy * vrads[k];
            }

            let det = a00 * a11 - a01 * a01;
            if det.abs() > 1e-4 {
                let vx = (a11 * rhs0 - a01 * rhs1) / det;
                let vy = (-a01 * rhs0 + a00 * rhs1) / det;
                (vx.clamp(-40.0, 40.0), vy.clamp(-40.0, 40.0))
            } else {
                let mean_v = (0..n).map(|k| vrads[k] * weights[k]).sum::<f32>()
                    / weight_sum.max(1e-6);
                (mean_v, 0.0)
            }
        } else {
            (vrads[0], 0.0)
        };

        let range_m = px.hypot(py);
        let speed_mps = vel_x_mps.hypot(vel_y_mps);
        let aoa_deg = py.atan2(px).to_degrees();

        FusedTarget {
            cpi_epoch,
            target_class,
            confidence: (weighted_conf / weight_sum.max(1e-6)).clamp(0.0, 1.0),
            contributing_cells_mask: mask,
            num_cells: n as u8,
            range_m,
            pos_x_m: px,
            pos_y_m: py,
            vel_x_mps,
            vel_y_mps,
            speed_mps,
            aoa_deg,
            timestamps: fused_ts,
        }
    }

    #[inline]
    fn gnb_pos(&self, cell_id: u16) -> Option<GnbGeometry> {
        self.gnbs
            .get(cell_id as usize)
            .copied()
            .or_else(|| self.gnbs.iter().find(|g| g.cell_id == cell_id).copied())
    }
}

/// Computes exact 2D intersection points of two range circles, with small tolerance
/// for near-tangent range quantization noise (`<= 0.9 m`).
#[inline]
fn circle_intersections(
    x0: f32,
    y0: f32,
    r0: f32,
    x1: f32,
    y1: f32,
    r1: f32,
) -> Option<[(f32, f32); 2]> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let d = dx.hypot(dy);
    if d < 1e-3 {
        return None;
    }
    // Reject circles that cannot intersect even with range noise margin.
    const MARGIN: f32 = 1.25;
    if d > r0 + r1 + MARGIN || d + MARGIN < (r0 - r1).abs() {
        return None;
    }

    let a = ((r0 * r0 - r1 * r1 + d * d) / (2.0 * d)).clamp(-r0 - MARGIN, r0 + MARGIN);
    let h_sq = (r0 * r0 - a * a).max(0.0);
    let h = h_sq.sqrt();

    let xm = x0 + a * (dx / d);
    let ym = y0 + a * (dy / d);
    let rx = -dy * (h / d);
    let ry = dx * (h / d);

    Some([(xm + rx, ym + ry), (xm - rx, ym - ry)])
}

/// Output track state emitted by [`MultiTargetEkf`] after association and EKF update.
#[derive(Debug, Clone, Copy)]
pub struct TrackEstimate {
    pub track_id: u32,
    pub target_class: TargetClass,
    pub track_confirmed: u8,
    pub confidence: f32,
    pub contributing_cells_mask: u32,
    pub range_m: f32,
    pub pos_x_m: f32,
    pub pos_y_m: f32,
    pub vel_x_mps: f32,
    pub vel_y_mps: f32,
    pub speed_mps: f32,
    pub aoa_deg: f32,
    pub pos_std_m: f32,
    pub is_coasted: bool,
    pub timestamps: StageTimestamps,
}

impl Default for TrackEstimate {
    fn default() -> Self {
        Self {
            track_id: 0,
            target_class: TargetClass::Unknown,
            track_confirmed: 0,
            confidence: 0.0,
            contributing_cells_mask: 0,
            range_m: 0.0,
            pos_x_m: 0.0,
            pos_y_m: 0.0,
            vel_x_mps: 0.0,
            vel_y_mps: 0.0,
            speed_mps: 0.0,
            aoa_deg: 0.0,
            pos_std_m: 0.0,
            is_coasted: false,
            timestamps: StageTimestamps::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EkfTrackSlot {
    active: bool,
    track_id: u32,
    /// State vector [x, y, vx, vy].
    x: [f32; 4],
    /// 4x4 covariance matrix P.
    p: [[f32; 4]; 4],
    /// Exponentially smoothed class evidence [clutter, ped, veh, uav].
    class_scores: [f32; 4],
    confidence: f32,
    hits: u32,
    missed_epochs: u32,
    confirmed: bool,
    last_epoch: u32,
    last_seen_ns: u64,
    last_cells_mask: u32,
    last_timestamps: StageTimestamps,
}

impl Default for EkfTrackSlot {
    fn default() -> Self {
        Self {
            active: false,
            track_id: 0,
            x: [0.0; 4],
            p: [[0.0; 4]; 4],
            class_scores: [0.0; 4],
            confidence: 0.0,
            hits: 0,
            missed_epochs: 0,
            confirmed: false,
            last_epoch: 0,
            last_seen_ns: 0,
            last_cells_mask: 0,
            last_timestamps: StageTimestamps::default(),
        }
    }
}

/// Configuration for [`MultiTargetEkf`].
#[derive(Debug, Clone, Copy)]
pub struct EkfConfig {
    /// Physical CPI period in seconds for constant-velocity prediction (default: 0.05 s = 20 Hz).
    pub cpi_dt_s: f32,
    /// Process acceleration noise std dev $\sigma_a$ (m/s^2).
    pub accel_noise_std: f32,
    /// Measurement position noise std dev $\sigma_p$ (m) at 4-cell fusion.
    pub meas_pos_std: f32,
    /// Measurement velocity noise std dev $\sigma_v$ (m/s) at 4-cell fusion.
    pub meas_vel_std: f32,
    /// Mahalanobis squared gate ($\chi^2_{4, 0.995} \approx 14.86$; default 18.0).
    pub mahalanobis_gate_sq: f32,
    /// Maximum Euclidean safety gate in meters.
    pub association_gate_m: f32,
    /// Consecutive/total hits required for track confirmation ($M$-of-$N$, default: 2).
    pub confirm_hits: u32,
    /// Maximum missed epochs to coast a track through NLoS occlusion before deletion.
    pub max_coast_epochs: u32,
    /// Wall-clock expiration timeout in nanoseconds.
    pub track_timeout_ns: u64,
}

impl Default for EkfConfig {
    fn default() -> Self {
        Self {
            cpi_dt_s: 0.05,
            accel_noise_std: 2.2,
            meas_pos_std: 0.45,
            meas_vel_std: 0.85,
            mahalanobis_gate_sq: 18.0,
            association_gate_m: 6.5,
            confirm_hits: 2,
            max_coast_epochs: 1,
            track_timeout_ns: 5_000_000_000,
        }
    }
}

/// Fixed-capacity, zero-allocation Multi-Target Constant-Velocity Extended Kalman Filter
/// with exact Hungarian assignment, Mahalanobis $\chi^2$ gating, $M$-of-$N$ confirmation,
/// and NLoS coasting.
pub struct MultiTargetEkf {
    slots: [EkfTrackSlot; MAX_TRACKS],
    next_track_id: u32,
    config: EkfConfig,
    last_epoch: Option<u32>,
}

/// Backward-compatible alias.
pub type SpatialTrackTable = MultiTargetEkf;

impl MultiTargetEkf {
    pub fn with_config(config: EkfConfig) -> Self {
        Self {
            slots: [EkfTrackSlot::default(); MAX_TRACKS],
            next_track_id: 1,
            config,
            last_epoch: None,
        }
    }

    pub fn new(association_gate_m: f32, track_timeout_ns: u64) -> Self {
        Self::with_config(EkfConfig {
            association_gate_m,
            track_timeout_ns,
            ..EkfConfig::default()
        })
    }

    /// Processes all fused detections for `cpi_epoch`:
    /// 1. Predicts all active tracks forward by `dt = (cpi_epoch - last_epoch) * cpi_dt_s`.
    /// 2. Solves global minimum-cost assignment via exact Kuhn-Munkres (Hungarian) algorithm
    ///    using 4D Mahalanobis distance with $\chi^2$ + Euclidean gating.
    /// 3. Runs EKF measurement update for matched tracks, initiates tentative tracks for
    ///    unmatched detections, and coasts unmatched confirmed tracks through NLoS occlusion.
    ///
    /// Returns the number of active track estimates written to `out`.
    pub fn update_epoch(
        &mut self,
        cpi_epoch: u32,
        fused: &[FusedTarget],
        now_ns: u64,
        out: &mut [TrackEstimate; MAX_TRACKS],
    ) -> usize {
        let delta_epochs = match self.last_epoch {
            Some(prev) if cpi_epoch > prev => (cpi_epoch - prev).min(20),
            Some(_) => 1,
            None => 1,
        };
        self.last_epoch = Some(cpi_epoch);
        let dt = (delta_epochs as f32) * self.config.cpi_dt_s;

        // 1. Expire timed-out tracks and run EKF constant-velocity prediction on active slots.
        let mut active_idx = [0usize; MAX_TRACKS];
        let mut n_active = 0usize;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if !slot.active {
                continue;
            }
            if now_ns.saturating_sub(slot.last_seen_ns) > self.config.track_timeout_ns
                || slot.missed_epochs > self.config.max_coast_epochs
            {
                slot.active = false;
                continue;
            }
            ekf_predict(slot, dt, self.config.accel_noise_std);
            active_idx[n_active] = i;
            n_active += 1;
        }

        let n_meas = fused.len().min(MAX_TARGETS_PER_CPI);

        // 2. Build Mahalanobis cost matrix [n_active x n_meas] and solve exact Hungarian assignment.
        const INF_COST: f32 = 1e6;
        let mut cost = [[INF_COST; MAX_TARGETS_PER_CPI]; MAX_TRACKS];

        for t_i in 0..n_active {
            let slot = &self.slots[active_idx[t_i]];
            for m_j in 0..n_meas {
                let m = &fused[m_j];
                let pos_dist = (slot.x[0] - m.pos_x_m).hypot(slot.x[1] - m.pos_y_m);
                if pos_dist > self.config.association_gate_m {
                    continue;
                }
                let r_scale = 4.0 / (m.num_cells.max(1) as f32);
                let r_pos = self.config.meas_pos_std * self.config.meas_pos_std * r_scale;
                let r_vel = self.config.meas_vel_std * self.config.meas_vel_std * r_scale;
                let d2 = mahalanobis_sq_4d(slot, m, r_pos, r_vel);
                if d2 <= self.config.mahalanobis_gate_sq {
                    cost[t_i][m_j] = d2;
                }
            }
        }

        // Exact Hungarian matching: meas_to_track[m_j] = Some(t_i) or usize::MAX.
        let mut meas_to_track = [usize::MAX; MAX_TARGETS_PER_CPI];
        let mut track_matched = [false; MAX_TRACKS];
        if n_active > 0 && n_meas > 0 {
            hungarian_assign(
                n_active,
                n_meas,
                &cost,
                INF_COST * 0.5,
                &mut meas_to_track,
            );
            for &t_i in meas_to_track.iter().take(n_meas) {
                if t_i < n_active {
                    track_matched[t_i] = true;
                }
            }
        }

        let mut n_out = 0usize;

        // 3a. Update matched tracks via full 4x4 EKF Kalman gain.
        for m_j in 0..n_meas {
            let m = &fused[m_j];
            let t_i = meas_to_track[m_j];
            if t_i < n_active {
                let slot = &mut self.slots[active_idx[t_i]];
                let r_scale = 4.0 / (m.num_cells.max(1) as f32);
                let r_pos = self.config.meas_pos_std * self.config.meas_pos_std * r_scale;
                let r_vel = self.config.meas_vel_std * self.config.meas_vel_std * r_scale;
                ekf_update(slot, m, r_pos, r_vel);

                // Smooth class evidence so single-frame noise doesn't cause class flicker.
                for s in &mut slot.class_scores {
                    *s *= 0.72;
                }
                let cls_idx = (m.target_class as usize).min(3);
                slot.class_scores[cls_idx] += m.confidence.max(0.2);

                slot.confidence = 0.65 * m.confidence + 0.35 * slot.confidence;
                slot.hits = slot.hits.saturating_add(1);
                slot.missed_epochs = 0;
                if slot.hits >= self.config.confirm_hits {
                    slot.confirmed = true;
                }
                slot.last_epoch = cpi_epoch;
                slot.last_seen_ns = now_ns;
                slot.last_cells_mask = m.contributing_cells_mask;
                slot.last_timestamps = m.timestamps;

                if n_out < MAX_TRACKS {
                    out[n_out] = slot_to_estimate(slot, false);
                    n_out += 1;
                }
            } else {
                // 3b. Spawn a new track for unmatched measurement.
                if let Some(free_slot) = self.alloc_slot() {
                    let id = self.next_track_id;
                    self.next_track_id = self.next_track_id.wrapping_add(1).max(1);
                    let p0_pos = self.config.meas_pos_std * self.config.meas_pos_std * 2.5;
                    let p0_vel = self.config.meas_vel_std * self.config.meas_vel_std * 2.5;
                    let mut scores = [0.0f32; 4];
                    scores[(m.target_class as usize).min(3)] = m.confidence.max(0.2);

                    let slot = &mut self.slots[free_slot];
                    *slot = EkfTrackSlot {
                        active: true,
                        track_id: id,
                        x: [m.pos_x_m, m.pos_y_m, m.vel_x_mps, m.vel_y_mps],
                        p: [
                            [p0_pos, 0.0, 0.0, 0.0],
                            [0.0, p0_pos, 0.0, 0.0],
                            [0.0, 0.0, p0_vel, 0.0],
                            [0.0, 0.0, 0.0, p0_vel],
                        ],
                        class_scores: scores,
                        confidence: m.confidence,
                        hits: 1,
                        missed_epochs: 0,
                        confirmed: self.config.confirm_hits <= 1,
                        last_epoch: cpi_epoch,
                        last_seen_ns: now_ns,
                        last_cells_mask: m.contributing_cells_mask,
                        last_timestamps: m.timestamps,
                    };
                    if n_out < MAX_TRACKS {
                        out[n_out] = slot_to_estimate(slot, false);
                        n_out += 1;
                    }
                }
            }
        }

        // 3c. Coast unmatched active tracks through temporary NLoS occlusion; drop after max_coast_epochs.
        for t_i in 0..n_active {
            if track_matched[t_i] {
                continue;
            }
            let slot = &mut self.slots[active_idx[t_i]];
            slot.missed_epochs = slot.missed_epochs.saturating_add(1);
            if slot.missed_epochs > self.config.max_coast_epochs {
                slot.active = false;
            } else if slot.confirmed && n_out < MAX_TRACKS {
                // Decay confidence slightly during coasting and emit predicted position.
                slot.confidence *= 0.90;
                slot.last_epoch = cpi_epoch;
                out[n_out] = slot_to_estimate(slot, true);
                n_out += 1;
            }
        }

        n_out
    }

    /// Backward-compatible single-target update helper.
    pub fn update(&mut self, fused: &FusedTarget, now_ns: u64) -> (u32, f32, f32, f32, f32) {
        let mut out = [TrackEstimate::default(); MAX_TRACKS];
        let n = self.update_epoch(fused.cpi_epoch, std::slice::from_ref(fused), now_ns, &mut out);
        if n > 0 {
            let e = out[0];
            (e.track_id, e.pos_x_m, e.pos_y_m, e.vel_x_mps, e.vel_y_mps)
        } else {
            (
                0,
                fused.pos_x_m,
                fused.pos_y_m,
                fused.vel_x_mps,
                fused.vel_y_mps,
            )
        }
    }

    fn alloc_slot(&self) -> Option<usize> {
        if let Some(idx) = self.slots.iter().position(|s| !s.active) {
            return Some(idx);
        }
        // Evict oldest unconfirmed or lowest-hit track if full.
        self.slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| (s.confirmed, s.last_seen_ns))
            .map(|(i, _)| i)
    }
}

fn slot_to_estimate(slot: &EkfTrackSlot, is_coasted: bool) -> TrackEstimate {
    let mut best_cls = 1usize;
    let mut best_score = -1.0f32;
    for (i, &sc) in slot.class_scores.iter().enumerate().skip(1) {
        if sc > best_score {
            best_score = sc;
            best_cls = i;
        }
    }
    let px = slot.x[0];
    let py = slot.x[1];
    let vx = slot.x[2];
    let vy = slot.x[3];
    let pos_std_m = (slot.p[0][0].max(0.0) + slot.p[1][1].max(0.0)).sqrt();

    TrackEstimate {
        track_id: slot.track_id,
        target_class: TargetClass::from_u8(best_cls as u8),
        track_confirmed: u8::from(slot.confirmed),
        confidence: slot.confidence.clamp(0.0, 0.99),
        contributing_cells_mask: slot.last_cells_mask,
        range_m: px.hypot(py),
        pos_x_m: px,
        pos_y_m: py,
        vel_x_mps: vx,
        vel_y_mps: vy,
        speed_mps: vx.hypot(vy),
        aoa_deg: py.atan2(px).to_degrees(),
        pos_std_m,
        is_coasted,
        timestamps: slot.last_timestamps,
    }
}

/// Constant-velocity EKF prediction step: $x \leftarrow F x$, $P \leftarrow F P F^T + Q$.
fn ekf_predict(slot: &mut EkfTrackSlot, dt: f32, sigma_a: f32) {
    slot.x[0] += slot.x[2] * dt;
    slot.x[1] += slot.x[3] * dt;

    let f = [
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let fp = mat4_mul(&f, &slot.p);
    let mut p_next = mat4_mul_transpose(&fp, &f);

    let sa2 = sigma_a * sigma_a;
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    let dt4 = dt2 * dt2;
    let q_pp = 0.25 * dt4 * sa2;
    let q_pv = 0.5 * dt3 * sa2;
    let q_vv = dt2 * sa2;

    p_next[0][0] += q_pp;
    p_next[0][2] += q_pv;
    p_next[2][0] += q_pv;
    p_next[2][2] += q_vv;

    p_next[1][1] += q_pp;
    p_next[1][3] += q_pv;
    p_next[3][1] += q_pv;
    p_next[3][3] += q_vv;

    slot.p = p_next;
}

/// Computes exact 4D squared Mahalanobis innovation distance $y^T (P + R)^{-1} y$.
fn mahalanobis_sq_4d(slot: &EkfTrackSlot, meas: &FusedTarget, r_pos: f32, r_vel: f32) -> f32 {
    let y = [
        meas.pos_x_m - slot.x[0],
        meas.pos_y_m - slot.x[1],
        meas.vel_x_mps - slot.x[2],
        meas.vel_y_mps - slot.x[3],
    ];
    let mut s = slot.p;
    s[0][0] += r_pos;
    s[1][1] += r_pos;
    s[2][2] += r_vel;
    s[3][3] += r_vel;

    let Some(s_inv) = mat4_invert(&s) else {
        return f32::INFINITY;
    };
    let mut acc = 0.0f32;
    for i in 0..4 {
        let mut row_dot = 0.0f32;
        for j in 0..4 {
            row_dot += s_inv[i][j] * y[j];
        }
        acc += y[i] * row_dot;
    }
    acc.max(0.0)
}

/// Full 4x4 Joseph-stabilized EKF measurement update for $H = I_4$.
fn ekf_update(slot: &mut EkfTrackSlot, meas: &FusedTarget, r_pos: f32, r_vel: f32) {
    let y = [
        meas.pos_x_m - slot.x[0],
        meas.pos_y_m - slot.x[1],
        meas.vel_x_mps - slot.x[2],
        meas.vel_y_mps - slot.x[3],
    ];
    let mut s = slot.p;
    s[0][0] += r_pos;
    s[1][1] += r_pos;
    s[2][2] += r_vel;
    s[3][3] += r_vel;

    let Some(s_inv) = mat4_invert(&s) else {
        return;
    };
    // K = P * S^{-1}
    let k = mat4_mul(&slot.p, &s_inv);
    for i in 0..4 {
        let mut delta = 0.0f32;
        for j in 0..4 {
            delta += k[i][j] * y[j];
        }
        slot.x[i] += delta;
    }

    // Joseph-form covariance update: P = (I - K) P (I - K)^T + K R K^T
    let mut ik = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            ik[i][j] = (if i == j { 1.0 } else { 0.0 }) - k[i][j];
        }
    }
    let ikp = mat4_mul(&ik, &slot.p);
    let mut p_new = mat4_mul_transpose(&ikp, &ik);

    let r_diag = [r_pos, r_pos, r_vel, r_vel];
    for i in 0..4 {
        for j in 0..4 {
            let mut krk = 0.0f32;
            for c in 0..4 {
                krk += k[i][c] * r_diag[c] * k[j][c];
            }
            p_new[i][j] += krk;
        }
    }
    // Enforce exact symmetry.
    for i in 0..4 {
        for j in (i + 1)..4 {
            let sym = 0.5 * (p_new[i][j] + p_new[j][i]);
            p_new[i][j] = sym;
            p_new[j][i] = sym;
        }
    }
    slot.p = p_new;
}

#[inline]
fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            for j in 0..4 {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[inline]
fn mat4_mul_transpose(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += a[i][k] * b[j][k];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Zero-allocation 4x4 Gauss-Jordan matrix inversion with partial pivoting.
fn mat4_invert(m: &[[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let mut aug = [[0.0f32; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            aug[i][j] = m[i][j];
        }
        aug[i][4 + i] = 1.0;
    }

    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_abs {
                max_abs = row[col].abs();
                pivot_row = r;
            }
        }
        if max_abs < 1e-8 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let inv_piv = 1.0 / aug[col][col];
        for elem in &mut aug[col] {
            *elem *= inv_piv;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor.abs() > 0.0 {
                for c in 0..8 {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
    }

    let mut inv = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            inv[i][j] = aug[i][4 + j];
        }
    }
    Some(inv)
}

/// Exact zero-allocation Kuhn-Munkres (Hungarian) rectangular assignment solver.
///
/// Assigns `n_meas <= MAX_TARGETS_PER_CPI` measurements (columns) to `n_tracks <= MAX_TRACKS`
/// active tracks (rows) minimizing total gated Mahalanobis cost.
/// Writes `meas_to_track[j] = i` for valid matches (`cost[i][j] <= gate_cap`), else `usize::MAX`.
fn hungarian_assign(
    n_tracks: usize,
    n_meas: usize,
    cost: &[[f32; MAX_TARGETS_PER_CPI]; MAX_TRACKS],
    gate_cap: f32,
    meas_to_track: &mut [usize; MAX_TARGETS_PER_CPI],
) {
    // Classic O(n^2 m) potential-based Hungarian algorithm transposed when n_meas <= n_tracks:
    // Rows = measurements (1..=n_meas), Cols = tracks (1..=n_tracks) so rows <= cols is guaranteed
    // if we pad cols to max(n_tracks, n_meas).
    const MAX_DIM: usize = MAX_TRACKS + 1;
    let rows = n_meas;
    let cols = n_tracks.max(n_meas);

    let mut u = [0.0f32; MAX_TARGETS_PER_CPI + 1];
    let mut v = [0.0f32; MAX_DIM];
    let mut p = [0usize; MAX_DIM];
    let mut way = [0usize; MAX_DIM];

    for i in 1..=rows {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = [f32::INFINITY; MAX_DIM];
        let mut used = [false; MAX_DIM];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f32::INFINITY;
            let mut j1 = 0usize;

            for j in 1..=cols {
                if !used[j] {
                    let c_val = if j <= n_tracks {
                        cost[j - 1][i0 - 1]
                    } else {
                        gate_cap * 2.0
                    };
                    let cur = c_val - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    meas_to_track.fill(usize::MAX);
    for (j, &pj) in p.iter().enumerate().take(n_tracks + 1).skip(1) {
        if pj > 0 && pj <= rows {
            let m_idx = pj - 1;
            let t_idx = j - 1;
            if cost[t_idx][m_idx] <= gate_cap {
                meas_to_track[m_idx] = t_idx;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_cell_multi_target_trilateration_recovers_two_simultaneous_targets() {
        let gnbs = default_urban_gnb_layout(4);
        let mut corr = MultiCellCorrelator::new(gnbs.clone(), 20_000_000, 4);

        // Two simultaneous targets at distinct locations & velocities.
        let targets = [
            (6.5f32, 8.0f32, 2.5f32, 0.8f32, TargetClass::Pedestrian),
            (14.0f32, 13.5f32, -8.0f32, 4.0f32, TargetClass::Vehicle),
        ];

        let mut fused = [FusedTarget::default(); MAX_TARGETS_PER_CPI];
        let mut n_fused = None;

        for (cell_idx, g) in gnbs.iter().enumerate() {
            let mut dets = [RawDetection::default(); MAX_TARGETS_PER_CPI];
            for (k, &(tx, ty, vx, vy, cls)) in targets.iter().enumerate() {
                let dx = tx - g.x_m;
                let dy = ty - g.y_m;
                let r = dx.hypot(dy);
                let v_rad = (dx * vx + dy * vy) / r;
                dets[k] = RawDetection {
                    cell_id: cell_idx as u16,
                    frame_seq: 31,
                    target_class: cls,
                    confidence: 0.94,
                    range_m: r,
                    radial_velocity_mps: v_rad,
                    snr_db: 26.0,
                    peak_d: 18,
                    peak_r: 20,
                    aoa_deg: 0.0,
                };
            }
            let ts = StageTimestamps {
                t_rf_ingress_ns: 1000 + cell_idx as u64 * 10,
                t_cleave_done_ns: 2000 + cell_idx as u64 * 10,
                ..Default::default()
            };
            n_fused = corr.push_multi(cell_idx as u16, 0, &dets[..2], ts, &mut fused);
        }

        let count = n_fused.expect("4-cell multi-target fusion should complete");
        assert_eq!(count, 2, "expected 2 fused targets, got {count}");

        for &(tx, ty, vx, vy, cls) in &targets {
            let matched = fused[..count]
                .iter()
                .find(|f| (f.pos_x_m - tx).hypot(f.pos_y_m - ty) < 0.15)
                .expect("ground-truth target must be recovered");
            assert_eq!(matched.target_class, cls);
            assert!(
                (matched.vel_x_mps - vx).abs() < 0.15 && (matched.vel_y_mps - vy).abs() < 0.15,
                "2D velocity mismatch: got ({:.2}, {:.2}), expected ({:.2}, {:.2})",
                matched.vel_x_mps,
                matched.vel_y_mps,
                vx,
                vy
            );
        }
    }

    #[test]
    fn ekf_hungarian_tracks_crossing_targets_and_coasts_through_nlos_dropout() {
        let mut ekf = MultiTargetEkf::with_config(EkfConfig {
            cpi_dt_s: 0.1,
            confirm_hits: 2,
            max_coast_epochs: 2,
            ..EkfConfig::default()
        });

        let mut out = [TrackEstimate::default(); MAX_TRACKS];
        let mut id_a = 0u32;
        let mut id_b = 0u32;

        // Target A: starts at (4, 6), moves NE at (+4, +3) m/s.
        // Target B: starts at (4, 12), moves SE at (+4, -3) m/s.
        // They cross right near (8, 9) at epoch 10!
        // At epochs 11 and 12, Target A suffers a 2-CPI NLoS dropout (missing measurement).
        for epoch in 0..16u32 {
            let t = epoch as f32 * 0.1;
            let ax = 4.0 + 4.0 * t;
            let ay = 6.0 + 3.0 * t;
            let bx = 4.0 + 4.0 * t;
            let by = 12.0 - 3.0 * t;

            let mut meas = Vec::new();
            if epoch != 11 && epoch != 12 {
                meas.push(FusedTarget {
                    cpi_epoch: epoch,
                    target_class: TargetClass::Vehicle,
                    confidence: 0.95,
                    contributing_cells_mask: 0b1111,
                    num_cells: 4,
                    pos_x_m: ax,
                    pos_y_m: ay,
                    vel_x_mps: 4.0,
                    vel_y_mps: 3.0,
                    speed_mps: 5.0,
                    ..Default::default()
                });
            }
            meas.push(FusedTarget {
                cpi_epoch: epoch,
                target_class: TargetClass::Uav,
                confidence: 0.95,
                contributing_cells_mask: 0b1111,
                num_cells: 4,
                pos_x_m: bx,
                pos_y_m: by,
                vel_x_mps: 4.0,
                vel_y_mps: -3.0,
                speed_mps: 5.0,
                ..Default::default()
            });

            let n = ekf.update_epoch(epoch, &meas, (epoch as u64 + 1) * 100_000_000, &mut out);
            assert_eq!(n, 2, "epoch {epoch}: both tracks should stay active (coasting during NLoS)");

            if epoch == 2 {
                // Record confirmed IDs before crossing.
                let ta = out[..n].iter().find(|e| e.vel_y_mps > 0.0).unwrap();
                let tb = out[..n].iter().find(|e| e.vel_y_mps < 0.0).unwrap();
                assert_eq!(ta.track_confirmed, 1);
                assert_eq!(tb.track_confirmed, 1);
                id_a = ta.track_id;
                id_b = tb.track_id;
            } else if epoch == 11 {
                // During NLoS dropout, Target A must coast with same track_id and accurate predicted pos!
                let ta = out[..n].iter().find(|e| e.track_id == id_a).unwrap();
                assert!(ta.is_coasted);
                assert!((ta.pos_x_m - ax).hypot(ta.pos_y_m - ay) < 0.25);
            } else if epoch == 15 {
                // After crossing and NLoS recovery, track IDs must NOT have swapped!
                let ta = out[..n].iter().find(|e| e.track_id == id_a).unwrap();
                let tb = out[..n].iter().find(|e| e.track_id == id_b).unwrap();
                assert!((ta.pos_x_m - ax).hypot(ta.pos_y_m - ay) < 0.35);
                assert!((tb.pos_x_m - bx).hypot(tb.pos_y_m - by) < 0.35);
                assert!(ta.pos_std_m > 0.0 && ta.pos_std_m < 1.5);
            }
        }
    }
}
