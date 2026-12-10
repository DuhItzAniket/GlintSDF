//! Multi-cell correlation windowing and lock-free spatial track state.
//!
//! Time-aligns per-cell [`RawDetection`]s across 2–4 gNB base stations, performs
//! geometric range-fusion into 2D `(x, y)` coordinates, and maintains a fixed-size
//! single-writer track table with alpha-beta kinematic smoothing (zero locks).

use crate::inference::RawDetection;
use glint_proto::{StageTimestamps, TargetClass};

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
    detection: RawDetection,
    timestamps: StageTimestamps,
}

impl Default for PendingObservation {
    fn default() -> Self {
        Self {
            valid: false,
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

/// Time-aligned multi-cell correlation window.
pub struct MultiCellCorrelator {
    gnbs: Vec<GnbGeometry>,
    window_ns: u64,
    min_cells_for_fusion: usize,
    pending: [PendingObservation; MAX_CELLS],
}

impl MultiCellCorrelator {
    pub fn new(gnbs: Vec<GnbGeometry>, window_ns: u64, min_cells_for_fusion: usize) -> Self {
        Self {
            gnbs,
            window_ns,
            min_cells_for_fusion: min_cells_for_fusion.max(1),
            pending: [PendingObservation::default(); MAX_CELLS],
        }
    }

    /// Inserts a single-cell detection and returns a fused multi-cell target
    /// estimate once `min_cells_for_fusion` time-aligned cells are present.
    pub fn push(
        &mut self,
        detection: RawDetection,
        timestamps: StageTimestamps,
    ) -> Option<FusedTarget> {
        let slot = (detection.cell_id as usize) % MAX_CELLS;
        self.pending[slot] = PendingObservation {
            valid: true,
            detection,
            timestamps,
        };

        let ref_ns = timestamps.t_cleave_done_ns;

        // Gather all observations within `window_ns` of the latest Cleave completion.
        let mut active_indices = [0usize; MAX_CELLS];
        let mut active_count = 0usize;

        for (i, obs) in self.pending.iter_mut().enumerate() {
            if !obs.valid {
                continue;
            }
            let age_ns = ref_ns.saturating_sub(obs.timestamps.t_cleave_done_ns);
            if age_ns > self.window_ns {
                obs.valid = false;
            } else {
                active_indices[active_count] = i;
                active_count += 1;
            }
        }

        if active_count < self.min_cells_for_fusion {
            return None;
        }

        // Fuse observations: SNR-weighted position & velocity estimation.
        let mut mask = 0u32;
        let mut weight_sum = 0.0f32;
        let mut weighted_x = 0.0f32;
        let mut weighted_y = 0.0f32;
        let mut weighted_v = 0.0f32;
        let mut weighted_conf = 0.0f32;
        let mut best_snr = f32::NEG_INFINITY;
        let mut best_class = TargetClass::Unknown;
        let mut min_range_m = f32::INFINITY;
        let mut fused_ts = timestamps;

        // Compute centroid of contributing gNBs as a geometric reference anchor.
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        for &idx in &active_indices[..active_count] {
            let obs = self.pending[idx];
            if let Some(g) = self.gnb_pos(obs.detection.cell_id) {
                cx += g.x_m;
                cy += g.y_m;
            }
        }
        cx /= active_count as f32;
        cy /= active_count as f32;

        for &idx in &active_indices[..active_count] {
            let obs = self.pending[idx];
            let det = obs.detection;
            if det.cell_id < 32 {
                mask |= 1u32 << det.cell_id;
            }

            let w = det.snr_db.max(1.0);
            weight_sum += w;
            weighted_v += det.radial_velocity_mps * w;
            weighted_conf += det.confidence * w;
            if det.range_m < min_range_m {
                min_range_m = det.range_m;
            }
            if det.snr_db > best_snr {
                best_snr = det.snr_db;
                best_class = det.target_class;
            }

            // Project each cell's measured range along the ray from the gNB toward
            // the cell-array centroid (simple closed-form trilateration initializer).
            if let Some(g) = self.gnb_pos(det.cell_id) {
                let dx = cx - g.x_m;
                let dy = cy - g.y_m;
                let norm = (dx * dx + dy * dy).sqrt();
                let (ux, uy) = if norm > 1e-3 {
                    (dx / norm, dy / norm)
                } else {
                    (1.0, 0.0)
                };
                weighted_x += (g.x_m + ux * det.range_m) * w;
                weighted_y += (g.y_m + uy * det.range_m) * w;
            }

            // Preserve the freshest RF ingress timestamp (lowest staleness).
            if obs.timestamps.t_rf_ingress_ns > fused_ts.t_rf_ingress_ns {
                fused_ts.t_rf_ingress_ns = obs.timestamps.t_rf_ingress_ns;
                fused_ts.t_cleave_done_ns = obs.timestamps.t_cleave_done_ns;
            }
        }

        let inv_w = 1.0 / weight_sum.max(1e-6);
        let pos_x_m = weighted_x * inv_w;
        let pos_y_m = weighted_y * inv_w;
        let speed_mps = (weighted_v * inv_w).abs();
        let vel_x_mps = weighted_v * inv_w;
        let vel_y_mps = 0.0;

        // Clear consumed window entries so next CPI starts cleanly.
        for &idx in &active_indices[..active_count] {
            self.pending[idx].valid = false;
        }

        Some(FusedTarget {
            target_class: best_class,
            confidence: (weighted_conf * inv_w).clamp(0.0, 1.0),
            contributing_cells_mask: mask,
            range_m: min_range_m,
            pos_x_m,
            pos_y_m,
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
            alpha: 0.65,
        }
    }

    /// Associates a fused detection with an existing track or allocates a new
    /// track ID, returning `(track_id, smoothed_x, smoothed_y, smoothed_vx, smoothed_vy)`.
    pub fn update(&mut self, fused: &FusedTarget, now_ns: u64) -> (u32, f32, f32, f32, f32) {
        // Evict stale tracks and find nearest active track within gate.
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
    fn correlator_fuses_two_cells_within_window() {
        let gnbs = default_urban_gnb_layout(2);
        let mut corr = MultiCellCorrelator::new(gnbs, 10_000_000, 2);

        let d0 = RawDetection {
            cell_id: 0,
            frame_seq: 1,
            target_class: TargetClass::Uav,
            confidence: 0.9,
            range_m: 10.0,
            radial_velocity_mps: 15.0,
            snr_db: 28.0,
        };
        let ts0 = StageTimestamps {
            t_rf_ingress_ns: 1000,
            t_cleave_done_ns: 2000,
            ..Default::default()
        };
        assert!(corr.push(d0, ts0).is_none());

        let d1 = RawDetection {
            cell_id: 1,
            frame_seq: 1,
            target_class: TargetClass::Uav,
            confidence: 0.92,
            range_m: 10.0,
            radial_velocity_mps: 15.0,
            snr_db: 30.0,
        };
        let ts1 = StageTimestamps {
            t_rf_ingress_ns: 1100,
            t_cleave_done_ns: 2500,
            ..Default::default()
        };
        let fused = corr.push(d1, ts1).expect("2-cell fusion should emit");
        assert_eq!(fused.contributing_cells_mask, 0b11);
        assert_eq!(fused.target_class, TargetClass::Uav);
        assert!((fused.pos_x_m - 10.0).abs() < 1e-3);
    }
}
