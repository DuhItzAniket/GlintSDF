//! Multi-cell correlation windowing, 2D Gauss-Newton range trilateration,
//! 2D Doppler velocity vector reconstruction, and lock-free spatial tracking.
//!
//! Time-aligns per-cell [`RawDetection`]s across 2–64 gNB base stations within a
//! CPI epoch / correlation window, solves nonlinear 2D range trilateration and
//! linear least-squares 2D velocity reconstruction with zero heap allocations,
//! and maintains a fixed-size single-writer spatial track table.

use crate::inference::RawDetection;
use glint_proto::{StageTimestamps, TargetClass, NUM_DOPPLER_BINS};

/// Maximum number of gNB cells tracked concurrently in the correlation window.
pub const MAX_CELLS: usize = 64;

/// Maximum number of simultaneous active spatial tracks (zero-allocation fixed table).
pub const MAX_TRACKS: usize = 64;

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
        GnbGeometry { cell_id: 0, x_m: 0.0, y_m: 0.0 },
        GnbGeometry { cell_id: 1, x_m: 20.0, y_m: 0.0 },
        GnbGeometry { cell_id: 2, x_m: 20.0, y_m: 20.0 },
        GnbGeometry { cell_id: 3, x_m: 0.0, y_m: 20.0 },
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
struct PendingObservation {
    valid: bool,
    cpi_epoch: u32,
    detection: RawDetection,
    timestamps: StageTimestamps,
}

impl Default for PendingObservation {
    fn default() -> Self {
        Self {
            valid: false,
            cpi_epoch: 0,
            detection: RawDetection {
                cell_id: 0,
                frame_seq: 0,
                target_class: TargetClass::Unknown,
                confidence: 0.0,
                range_m: 0.0,
                radial_velocity_mps: 0.0,
                snr_db: 0.0,
            },
            timestamps: StageTimestamps::default(),
        }
    }
}

/// Fused multi-cell observation ready for track association and alert emission.
#[derive(Debug, Clone, Copy)]
pub struct FusedTarget {
    pub cpi_epoch: u32,
    pub target_class: TargetClass,
    pub confidence: f32,
    pub contributing_cells_mask: u32,
    pub range_m: f32,
    pub pos_x_m: f32,
    pub pos_y_m: f32,
    pub vel_x_mps: f32,
    pub vel_y_mps: f32,
    pub speed_mps: f32,
    /// Preserves the freshest RF ingress and Cleave timestamps among contributing cells.
    pub timestamps: StageTimestamps,
}

/// Time-aligned multi-cell correlation window with 2D Gauss-Newton trilateration
/// and 2D Doppler velocity vector reconstruction.
pub struct MultiCellCorrelator {
    gnbs: Vec<GnbGeometry>,
    window_ns: u64,
    min_cells_for_fusion: usize,
    pending: [PendingObservation; MAX_CELLS],
    last_emitted_epoch: Option<u32>,
}

impl MultiCellCorrelator {
    pub fn new(gnbs: Vec<GnbGeometry>, window_ns: u64, min_cells_for_fusion: usize) -> Self {
        Self {
            gnbs,
            window_ns,
            min_cells_for_fusion: min_cells_for_fusion.max(1),
            pending: [PendingObservation::default(); MAX_CELLS],
            last_emitted_epoch: None,
        }
    }

    /// Inserts a single-cell detection and returns a fused multi-cell target
    /// estimate once `min_cells_for_fusion` time-aligned cells report for the
    /// same CPI epoch (coalescing duplicate alerts within the same epoch).
    pub fn push(
        &mut self,
        detection: RawDetection,
        timestamps: StageTimestamps,
    ) -> Option<FusedTarget> {
        let cpi_epoch = detection.frame_seq / (NUM_DOPPLER_BINS as u32);
        // Ignore late stragglers from a CPI epoch we already fused & emitted.
        if self.last_emitted_epoch == Some(cpi_epoch) {
            return None;
        }

        let slot = (detection.cell_id as usize) % MAX_CELLS;
        self.pending[slot] = PendingObservation {
            valid: true,
            cpi_epoch,
            detection,
            timestamps,
        };

        let ref_ns = timestamps.t_cleave_done_ns;

        // Gather all observations matching this CPI epoch within `window_ns`.
        let mut active_indices = [0usize; MAX_CELLS];
        let mut active_count = 0usize;

        for (i, obs) in self.pending.iter_mut().enumerate() {
            if !obs.valid {
                continue;
            }
            let age_ns = ref_ns.saturating_sub(obs.timestamps.t_cleave_done_ns);
            if age_ns > self.window_ns || obs.cpi_epoch < cpi_epoch.saturating_sub(1) {
                obs.valid = false;
            } else if obs.cpi_epoch == cpi_epoch {
                active_indices[active_count] = i;
                active_count += 1;
            }
        }

        if active_count < self.min_cells_for_fusion {
            return None;
        }

        // Collect contributing gNB geometry and measurements into stack arrays (zero alloc).
        let mut gx = [0.0f32; MAX_CELLS];
        let mut gy = [0.0f32; MAX_CELLS];
        let mut ranges = [0.0f32; MAX_CELLS];
        let mut vrads = [0.0f32; MAX_CELLS];
        let mut weights = [0.0f32; MAX_CELLS];

        let mut mask = 0u32;
        let mut weight_sum = 0.0f32;
        let mut weighted_conf = 0.0f32;
        let mut class_votes = [0.0f32; 4];
        let mut fused_ts = timestamps;
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;

        for (k, &idx) in active_indices[..active_count].iter().enumerate() {
            let obs = self.pending[idx];
            let det = obs.detection;
            if det.cell_id < 32 {
                mask |= 1u32 << det.cell_id;
            }
            let g = self.gnb_pos(det.cell_id).unwrap_or(GnbGeometry {
                cell_id: det.cell_id,
                x_m: 0.0,
                y_m: 0.0,
            });
            let w = det.snr_db.max(1.0);
            gx[k] = g.x_m;
            gy[k] = g.y_m;
            ranges[k] = det.range_m;
            vrads[k] = det.radial_velocity_mps;
            weights[k] = w;

            cx += g.x_m;
            cy += g.y_m;
            weight_sum += w;
            weighted_conf += det.confidence * w;

            let cls_idx = (det.target_class as usize).min(3);
            class_votes[cls_idx] += w;

            if obs.timestamps.t_rf_ingress_ns > fused_ts.t_rf_ingress_ns {
                fused_ts.t_rf_ingress_ns = obs.timestamps.t_rf_ingress_ns;
                fused_ts.t_cleave_done_ns = obs.timestamps.t_cleave_done_ns;
            }
        }

        // Majority SNR-weighted class vote across cells.
        let mut best_cls_idx = 1usize;
        let mut best_vote = -1.0f32;
        for (i, &v) in class_votes.iter().enumerate() {
            if v > best_vote {
                best_vote = v;
                best_cls_idx = i;
            }
        }
        let target_class = TargetClass::from_u8(best_cls_idx as u8);

        // Step 1: 2D Position Estimation via damped Gauss-Newton range trilateration.
        let (mut px, mut py) = if active_count == 1 {
            // Single-cell fallback: place along +45 deg ray from gNB.
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            (gx[0] + ranges[0] * inv_sqrt2, gy[0] + ranges[0] * inv_sqrt2)
        } else {
            // Initialize at gNB centroid.
            let mut x = cx / active_count as f32;
            let mut y = cy / active_count as f32;

            for _iter in 0..8 {
                // Accumulate normal equations (J^T W J) dx = J^T W r
                let mut h00 = 1e-3f32;
                let mut h01 = 0.0f32;
                let mut h11 = 1e-3f32;
                let mut b0 = 0.0f32;
                let mut b1 = 0.0f32;

                for k in 0..active_count {
                    let dx = x - gx[k];
                    let dy = y - gy[k];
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
                x += step_x.clamp(-5.0, 5.0);
                y += step_y.clamp(-5.0, 5.0);
                if step_x * step_x + step_y * step_y < 1e-6 {
                    break;
                }
            }
            (x, y)
        };

        // Clamp to sensible urban cell bounding box.
        px = px.clamp(-50.0, 150.0);
        py = py.clamp(-50.0, 150.0);

        // Step 2: 2D Velocity Vector Reconstruction via weighted least-squares on
        // radial Doppler equations: u_k . v = v_rad_k.
        let (vel_x_mps, vel_y_mps) = if active_count == 1 {
            (vrads[0], 0.0)
        } else {
            let mut a00 = 1e-3f32;
            let mut a01 = 0.0f32;
            let mut a11 = 1e-3f32;
            let mut rhs0 = 0.0f32;
            let mut rhs1 = 0.0f32;

            for k in 0..active_count {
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
                let mean_v = (0..active_count)
                    .map(|k| vrads[k] * weights[k])
                    .sum::<f32>()
                    / weight_sum.max(1e-6);
                (mean_v, 0.0)
            }
        };

        let range_m = (px * px + py * py).sqrt();
        let speed_mps = (vel_x_mps * vel_x_mps + vel_y_mps * vel_y_mps).sqrt();

        // Clear consumed epoch entries and mark epoch emitted.
        for &idx in &active_indices[..active_count] {
            self.pending[idx].valid = false;
        }
        self.last_emitted_epoch = Some(cpi_epoch);

        Some(FusedTarget {
            cpi_epoch,
            target_class,
            confidence: (weighted_conf / weight_sum.max(1e-6)).clamp(0.0, 1.0),
            contributing_cells_mask: mask,
            range_m,
            pos_x_m: px,
            pos_y_m: py,
            vel_x_mps,
            vel_y_mps,
            speed_mps,
            timestamps: fused_ts,
        })
    }

    #[inline]
    fn gnb_pos(&self, cell_id: u16) -> Option<GnbGeometry> {
        self.gnbs
            .get(cell_id as usize)
            .copied()
            .or_else(|| self.gnbs.iter().find(|g| g.cell_id == cell_id).copied())
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TrackSlot {
    active: bool,
    track_id: u32,
    target_class: u8,
    pos_x_m: f32,
    pos_y_m: f32,
    vel_x_mps: f32,
    vel_y_mps: f32,
    last_seen_ns: u64,
}

/// Fixed-capacity single-writer lock-free spatial track table.
pub struct SpatialTrackTable {
    slots: [TrackSlot; MAX_TRACKS],
    next_track_id: u32,
    association_gate_m: f32,
    track_timeout_ns: u64,
    alpha: f32,
}

impl SpatialTrackTable {
    pub fn new(association_gate_m: f32, track_timeout_ns: u64) -> Self {
        Self {
            slots: [TrackSlot::default(); MAX_TRACKS],
            next_track_id: 1,
            association_gate_m,
            track_timeout_ns,
            alpha: 0.70,
        }
    }

    /// Associates a fused detection with an existing track or allocates a new
    /// track ID, returning `(track_id, smoothed_x, smoothed_y, smoothed_vx, smoothed_vy)`.
    pub fn update(&mut self, fused: &FusedTarget, now_ns: u64) -> (u32, f32, f32, f32, f32) {
        let mut best_idx: Option<usize> = None;
        let mut best_dist = self.association_gate_m;
        let mut free_idx: Option<usize> = None;

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.active && now_ns.saturating_sub(slot.last_seen_ns) > self.track_timeout_ns {
                slot.active = false;
            }
            if !slot.active {
                if free_idx.is_none() {
                    free_idx = Some(i);
                }
                continue;
            }
            let dx = slot.pos_x_m - fused.pos_x_m;
            let dy = slot.pos_y_m - fused.pos_y_m;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < best_dist {
                best_dist = dist;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            let slot = &mut self.slots[idx];
            let a = self.alpha;
            slot.pos_x_m = a * fused.pos_x_m + (1.0 - a) * slot.pos_x_m;
            slot.pos_y_m = a * fused.pos_y_m + (1.0 - a) * slot.pos_y_m;
            slot.vel_x_mps = a * fused.vel_x_mps + (1.0 - a) * slot.vel_x_mps;
            slot.vel_y_mps = a * fused.vel_y_mps + (1.0 - a) * slot.vel_y_mps;
            slot.target_class = fused.target_class as u8;
            slot.last_seen_ns = now_ns;
            return (
                slot.track_id,
                slot.pos_x_m,
                slot.pos_y_m,
                slot.vel_x_mps,
                slot.vel_y_mps,
            );
        }

        let target_idx = free_idx.unwrap_or(0);
        let id = self.next_track_id;
        self.next_track_id = self.next_track_id.wrapping_add(1).max(1);
        self.slots[target_idx] = TrackSlot {
            active: true,
            track_id: id,
            target_class: fused.target_class as u8,
            pos_x_m: fused.pos_x_m,
            pos_y_m: fused.pos_y_m,
            vel_x_mps: fused.vel_x_mps,
            vel_y_mps: fused.vel_y_mps,
            last_seen_ns: now_ns,
        };
        (id, fused.pos_x_m, fused.pos_y_m, fused.vel_x_mps, fused.vel_y_mps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_newton_trilateration_recovers_exact_2d_pos_and_velocity() {
        let gnbs = default_urban_gnb_layout(4);
        let mut corr = MultiCellCorrelator::new(gnbs.clone(), 20_000_000, 4);

        // True target at (12.0, 7.0) moving at (9.0, -4.0) m/s.
        let true_x = 12.0f32;
        let true_y = 7.0f32;
        let true_vx = 9.0f32;
        let true_vy = -4.0f32;

        let mut fused = None;
        for (i, g) in gnbs.iter().enumerate() {
            let dx = true_x - g.x_m;
            let dy = true_y - g.y_m;
            let r = (dx * dx + dy * dy).sqrt();
            let v_rad = (dx * true_vx + dy * true_vy) / r;

            let det = RawDetection {
                cell_id: i as u16,
                frame_seq: 31, // CPI epoch 0
                target_class: TargetClass::Vehicle,
                confidence: 0.95,
                range_m: r,
                radial_velocity_mps: v_rad,
                snr_db: 28.0,
            };
            let ts = StageTimestamps {
                t_rf_ingress_ns: 1000 + i as u64 * 10,
                t_cleave_done_ns: 2000 + i as u64 * 10,
                ..Default::default()
            };
            fused = corr.push(det, ts);
        }

        let res = fused.expect("4-cell fusion should emit");
        assert_eq!(res.contributing_cells_mask, 0b1111);
        assert!(
            (res.pos_x_m - true_x).abs() < 0.05 && (res.pos_y_m - true_y).abs() < 0.05,
            "trilateration error too large: got ({}, {}), expected ({}, {})",
            res.pos_x_m,
            res.pos_y_m,
            true_x,
            true_y
        );
        assert!(
            (res.vel_x_mps - true_vx).abs() < 0.05 && (res.vel_y_mps - true_vy).abs() < 0.05,
            "2D velocity error too large: got ({}, {}), expected ({}, {})",
            res.vel_x_mps,
            res.vel_y_mps,
            true_vx,
            true_vy
        );
    }
}
