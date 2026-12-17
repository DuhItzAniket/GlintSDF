//! Real-time multi-target spatial AI inference backends for WeftSDF (`#![forbid(unsafe_code)]`).
//!
//! Defines [`SensingInferenceEngine`] with two concrete implementations:
//! 1. [`CaCfar2DEngine`] (aliased as `CfarHeuristicEngine`): True $O(1)$ Summed-Area-Table
//!    2D Sliding-Window Cell-Averaging CFAR (exact Neyman-Pearson threshold
//!    $\alpha = N_{\text{train}}(P_{\text{fa}}^{-1/N_{\text{train}}} - 1)$) + 2D NMS
//!    with micro-Doppler sideband suppression + 2D parabolic sub-bin peak interpolation.
//!    Detects up to [`MAX_TARGETS_PER_CPI`] simultaneous moving targets per CPI with
//!    zero heap allocations on the inference hot path.
//! 2. [`OrtInferenceEngine`]: ONNX Runtime (`ort`) backend executing an exported 2D
//!    micro-Doppler ConvNet on local `16x16` patches centered on each 2D CA-CFAR peak
//!    (supports CPU EP and optional TensorRT/CUDA EP on NVIDIA GPUs).

use glint_proto::{
    DelayDopplerMap, TargetClass, MAX_TARGETS_PER_CPI, MICRO_DOPPLER_PATCH_SIZE, NUM_DOPPLER_BINS,
    NUM_RANGE_BINS,
};
use std::path::Path;
use thiserror::Error;

/// Single-cell target detection produced by [`SensingInferenceEngine`].
#[derive(Debug, Clone, Copy)]
pub struct RawDetection {
    pub cell_id: u16,
    pub frame_seq: u32,
    pub target_class: TargetClass,
    pub confidence: f32,
    pub range_m: f32,
    pub radial_velocity_mps: f32,
    pub snr_db: f32,
    pub peak_d: u16,
    pub peak_r: u16,
    pub aoa_deg: f32,
}

impl Default for RawDetection {
    fn default() -> Self {
        Self {
            cell_id: 0,
            frame_seq: 0,
            target_class: TargetClass::Unknown,
            confidence: 0.0,
            range_m: 0.0,
            radial_velocity_mps: 0.0,
            snr_db: 0.0,
            peak_d: 0,
            peak_r: 0,
            aoa_deg: 0.0,
        }
    }
}

/// Errors raised when initializing or running an ONNX Runtime session.
#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("ONNX model file not found at {0}")]
    ModelNotFound(String),
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
}

/// Trait implemented by all WeftSDF Range-Doppler inference engines.
pub trait SensingInferenceEngine: Send {
    /// Runs multi-target inference on one 2D Range-Doppler heatmap, writing up to
    /// [`MAX_TARGETS_PER_CPI`] detections into `out` (zero heap allocations) and
    /// returning the count of valid detections written.
    fn infer_multi(
        &mut self,
        map: &DelayDopplerMap,
        out: &mut [RawDetection; MAX_TARGETS_PER_CPI],
    ) -> usize;

    /// Convenience single-target API returning the strongest detected target.
    fn infer(&mut self, map: &DelayDopplerMap) -> Option<RawDetection> {
        let mut buf = [RawDetection::default(); MAX_TARGETS_PER_CPI];
        let n = self.infer_multi(map, &mut buf);
        if n > 0 {
            Some(buf[0])
        } else {
            None
        }
    }

    /// Human-readable backend name for telemetry & evaluation tables.
    fn backend_name(&self) -> &'static str;
}

/// Configuration for 2D sliding-window Cell-Averaging CFAR.
#[derive(Debug, Clone, Copy)]
pub struct CaCfar2DConfig {
    /// Half-width of guard cells along Doppler (default: 1 -> 3 guard rows).
    pub guard_d: usize,
    /// Half-width of guard cells along Range (default: 1 -> 3 guard cols).
    pub guard_r: usize,
    /// Training band thickness along Doppler (default: 3).
    pub train_d: usize,
    /// Training band thickness along Range (default: 3).
    pub train_r: usize,
    /// Target false alarm probability $P_{\text{fa}}$ (default: $10^{-5}$).
    pub p_fa: f64,
    /// Minimum local SNR margin above local training mean in dB (default: 11.0 dB).
    pub min_snr_db: f32,
    /// Minimum absolute radial velocity (m/s) to reject residual static clutter.
    pub min_moving_speed_mps: f32,
    /// 2D NMS radius along Doppler and Range.
    pub nms_d: usize,
    pub nms_r: usize,
}

impl Default for CaCfar2DConfig {
    fn default() -> Self {
        Self {
            guard_d: 1,
            guard_r: 1,
            train_d: 3,
            train_r: 3,
            p_fa: 1e-5,
            min_snr_db: 11.0,
            min_moving_speed_mps: 0.35,
            nms_d: 2,
            nms_r: 2,
        }
    }
}

/// Maximum padding along Doppler for periodic Summed-Area-Table construction.
const MAX_PAD_D: usize = 8;
const SAT_ROWS: usize = NUM_DOPPLER_BINS + 2 * MAX_PAD_D + 1;
const SAT_COLS: usize = NUM_RANGE_BINS + 1;

/// True $O(1)$-per-cell Summed-Area-Table 2D Sliding-Window CA-CFAR detector with
/// 2D parabolic sub-bin interpolation and micro-Doppler heuristic classification.
#[derive(Debug, Clone)]
pub struct CaCfar2DEngine {
    pub config: CaCfar2DConfig,
    /// Pre-allocated linear power table (zero heap alloc per CPI).
    lin_power: [[f64; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
    /// Pre-allocated 2D Summed-Area Table with cyclic Doppler padding.
    sat: [[f64; SAT_COLS]; SAT_ROWS],
}

/// Backward-compatible alias for `CaCfar2DEngine`.
pub type CfarHeuristicEngine = CaCfar2DEngine;

impl Default for CaCfar2DEngine {
    fn default() -> Self {
        Self::new(CaCfar2DConfig::default())
    }
}

impl CaCfar2DEngine {
    pub fn new(config: CaCfar2DConfig) -> Self {
        Self {
            config,
            lin_power: [[0.0; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
            sat: [[0.0; SAT_COLS]; SAT_ROWS],
        }
    }

    #[inline]
    fn rect_sum(&self, r0: usize, c0: usize, r1: usize, c1: usize) -> f64 {
        // Exclusive upper bounds [r0..r1) x [c0..c1) in 1-indexed SAT coordinates.
        self.sat[r1][c1] - self.sat[r0][c1] - self.sat[r1][c0] + self.sat[r0][c0]
    }

    /// Runs 2D CA-CFAR + NMS + 2D parabolic sub-bin peak interpolation.
    pub fn detect_peaks(
        &mut self,
        map: &DelayDopplerMap,
        out: &mut [RawDetection; MAX_TARGETS_PER_CPI],
    ) -> usize {
        let half_d = NUM_DOPPLER_BINS / 2;
        let gd = self.config.guard_d.min(3);
        let gr = self.config.guard_r.min(3);
        let td = self.config.train_d.min(MAX_PAD_D - gd);
        let tr = self.config.train_r.min(MAX_PAD_D - gr);
        let half_od = gd + td;
        let half_or = gr + tr;

        // 1. Convert dB map to linear power, clamping the DC static-clutter ridge
        //    to the map median/floor so zero-Doppler leakage does not poison nearby training windows.
        let mut floor_sum = 0.0f64;
        let mut floor_cnt = 0usize;
        for (d, row) in map.power_db.iter().enumerate() {
            for (r, &db) in row.iter().enumerate() {
                let p = if db.is_finite() {
                    10.0f64.powf((db.clamp(-140.0, 60.0) as f64) * 0.1)
                } else {
                    1e-12
                };
                self.lin_power[d][r] = p;
                if d != half_d && r >= 2 {
                    floor_sum += p;
                    floor_cnt += 1;
                }
            }
        }
        let approx_floor = (floor_sum / floor_cnt.max(1) as f64).max(1e-13);

        // 2. Build 2D Summed-Area Table with cyclic Doppler padding [0..D + 2*half_od).
        let padded_rows = NUM_DOPPLER_BINS + 2 * half_od;
        self.sat[0][..=NUM_RANGE_BINS].fill(0.0);
        for pr in 0..padded_rows {
            let d = (pr + NUM_DOPPLER_BINS - half_od) % NUM_DOPPLER_BINS;
            let mut row_acc = 0.0f64;
            self.sat[pr + 1][0] = 0.0;
            for r in 0..NUM_RANGE_BINS {
                // Mask DC clutter ridge and r == 0 TX-RX direct coupling in reference windows.
                let val = if d == half_d || r == 0 {
                    approx_floor
                } else {
                    self.lin_power[d][r]
                };
                row_acc += val;
                self.sat[pr + 1][r + 1] = self.sat[pr][r + 1] + row_acc;
            }
        }

        // 3. Evaluate 2D CA-CFAR threshold at every moving cell (d != half_d, r >= 1)
        //    and collect local 3x3 maxima into a fixed stack candidate list.
        #[derive(Clone, Copy, Default)]
        struct Candidate {
            d: usize,
            r: usize,
            power_db: f32,
            snr_db: f32,
        }
        const MAX_CANDIDATES: usize = 64;
        let mut cands = [Candidate::default(); MAX_CANDIDATES];
        let mut n_cands = 0usize;

        for d in 0..NUM_DOPPLER_BINS {
            if d == half_d {
                continue;
            }
            let pd = d + half_od;
            let d_prev = (d + NUM_DOPPLER_BINS - 1) % NUM_DOPPLER_BINS;
            let d_next = (d + 1) % NUM_DOPPLER_BINS;

            for r in 1..NUM_RANGE_BINS {
                let cut_db = map.power_db[d][r];
                if !cut_db.is_finite() {
                    continue;
                }

                // Fast 3x3 local maximum pre-filter before CFAR threshold math.
                let r_lo = r.saturating_sub(1);
                let r_hi = (r + 1).min(NUM_RANGE_BINS - 1);
                let mut is_local_max = true;
                'nb: for &nd in &[d_prev, d, d_next] {
                    for (nr, &nb) in map.power_db[nd]
                        .iter()
                        .enumerate()
                        .take(r_hi + 1)
                        .skip(r_lo)
                    {
                        if nd == d && nr == r {
                            continue;
                        }
                        if nb > cut_db || (nb == cut_db && (nd < d || (nd == d && nr < r))) {
                            is_local_max = false;
                            break 'nb;
                        }
                    }
                }
                if !is_local_max {
                    continue;
                }

                // Outer window and inner guard window in SAT coordinates.
                let or0 = pd - half_od;
                let or1 = pd + half_od + 1;
                let oc0 = r.saturating_sub(half_or);
                let oc1 = (r + half_or + 1).min(NUM_RANGE_BINS);

                let gr0 = pd - gd;
                let gr1 = pd + gd + 1;
                let gc0 = r.saturating_sub(gr);
                let gc1 = (r + gr + 1).min(NUM_RANGE_BINS);

                let outer_sum = self.rect_sum(or0, oc0, or1, oc1);
                let guard_sum = self.rect_sum(gr0, gc0, gr1, gc1);
                let outer_cnt = (or1 - or0) * (oc1 - oc0);
                let guard_cnt = (gr1 - gr0) * (gc1 - gc0);
                let n_train = outer_cnt.saturating_sub(guard_cnt).max(1);

                let train_sum = (outer_sum - guard_sum).max(1e-15);
                let noise_mean = train_sum / (n_train as f64);

                // Exact Neyman-Pearson CA-CFAR scale factor: alpha = N * (P_fa^(-1/N) - 1).
                let alpha = (n_train as f64)
                    * (self.config.p_fa.clamp(1e-9, 0.1).powf(-1.0 / (n_train as f64)) - 1.0);
                let threshold_lin = alpha * noise_mean;
                let cut_lin = self.lin_power[d][r];

                if cut_lin <= threshold_lin {
                    continue;
                }

                let snr_db = (10.0 * (cut_lin / noise_mean.max(1e-15)).log10()) as f32;
                if snr_db < self.config.min_snr_db {
                    continue;
                }

                // Keep top MAX_CANDIDATES by peak power.
                let cand = Candidate {
                    d,
                    r,
                    power_db: cut_db,
                    snr_db,
                };
                if n_cands < MAX_CANDIDATES {
                    cands[n_cands] = cand;
                    n_cands += 1;
                } else {
                    let mut min_idx = 0usize;
                    for i in 1..MAX_CANDIDATES {
                        if cands[i].power_db < cands[min_idx].power_db {
                            min_idx = i;
                        }
                    }
                    if cand.power_db > cands[min_idx].power_db {
                        cands[min_idx] = cand;
                    }
                }
            }
        }

        // 4. Sort candidates by descending peak power (insertion sort on <= 64 elements).
        for i in 1..n_cands {
            let key = cands[i];
            let mut j = i;
            while j > 0 && cands[j - 1].power_db < key.power_db {
                cands[j] = cands[j - 1];
                j -= 1;
            }
            cands[j] = key;
        }

        // 5. Greedy 2D NMS + micro-Doppler sideband suppression + 2D parabolic sub-bin interpolation.
        let mut kept = [Candidate::default(); MAX_TARGETS_PER_CPI];
        let mut n_kept = 0usize;

        for cand in &cands[..n_cands] {
            if n_kept >= MAX_TARGETS_PER_CPI {
                break;
            }
            let mut suppressed = false;
            for prev in &kept[..n_kept] {
                let dr = cand.r.abs_diff(prev.r);
                let dd_raw = cand.d.abs_diff(prev.d);
                let dd = dd_raw.min(NUM_DOPPLER_BINS - dd_raw);
                // Core 2D NMS footprint.
                if dr <= self.config.nms_r && dd <= self.config.nms_d {
                    suppressed = true;
                    break;
                }
                // Suppress weaker micro-Doppler rotor/gait harmonics along same range column.
                if dr <= 1 && dd <= 6 && (prev.power_db - cand.power_db) >= 7.5 {
                    suppressed = true;
                    break;
                }
                // Suppress weaker range sidelobes along same Doppler row.
                if dd <= 1 && dr <= 3 && (prev.power_db - cand.power_db) >= 9.0 {
                    suppressed = true;
                    break;
                }
            }
            if suppressed {
                continue;
            }

            // 2D parabolic sub-bin peak interpolation in dB domain.
            let delta_r = parabolic_offset_r(map, cand.d, cand.r);
            let delta_d = parabolic_offset_d(map, cand.d, cand.r);

            let frac_r = (cand.r as f32 + delta_r).max(0.0);
            let frac_d = cand.d as f32 + delta_d;
            let range_m = frac_r * map.range_resolution_m;
            let radial_velocity_mps = (frac_d - half_d as f32) * map.velocity_resolution_mps;

            if radial_velocity_mps.abs() < self.config.min_moving_speed_mps {
                continue;
            }

            let target_class = classify_micro_doppler_heuristic(
                map,
                cand.d,
                cand.r,
                radial_velocity_mps.abs(),
            );
            if target_class == TargetClass::Clutter {
                continue;
            }

            let confidence = (0.58
                + ((cand.snr_db - self.config.min_snr_db) / 28.0).clamp(0.0, 0.41))
            .clamp(0.0, 0.99);

            kept[n_kept] = *cand;
            out[n_kept] = RawDetection {
                cell_id: map.cell_id,
                frame_seq: map.frame_seq,
                target_class,
                confidence,
                range_m,
                radial_velocity_mps,
                snr_db: cand.snr_db,
                peak_d: cand.d as u16,
                peak_r: cand.r as u16,
                aoa_deg: map.aoa_hint_deg,
            };
            n_kept += 1;
        }

        n_kept
    }
}

/// Parabolic 3-point sub-bin offset along Range ($\delta_r \in [-0.5, 0.5]$).
#[inline]
fn parabolic_offset_r(map: &DelayDopplerMap, d: usize, r: usize) -> f32 {
    if r == 0 || r + 1 >= NUM_RANGE_BINS {
        return 0.0;
    }
    let left = map.power_db[d][r - 1];
    let center = map.power_db[d][r];
    let right = map.power_db[d][r + 1];
    let denom = left - 2.0 * center + right;
    if denom.abs() < 1e-4 {
        0.0
    } else {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    }
}

/// Parabolic 3-point sub-bin offset along periodic Doppler ($\delta_d \in [-0.5, 0.5]$).
#[inline]
fn parabolic_offset_d(map: &DelayDopplerMap, d: usize, r: usize) -> f32 {
    let d_prev = (d + NUM_DOPPLER_BINS - 1) % NUM_DOPPLER_BINS;
    let d_next = (d + 1) % NUM_DOPPLER_BINS;
    let left = map.power_db[d_prev][r];
    let center = map.power_db[d][r];
    let right = map.power_db[d_next][r];
    let denom = left - 2.0 * center + right;
    if denom.abs() < 1e-4 {
        0.0
    } else {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    }
}

/// Physics-informed micro-Doppler & range-extent heuristic classifier (used when
/// ONNX Runtime is not enabled). Distinguishes UAV rotor sidebands (`|dd| = 3..=5`),
/// vehicle extended chassis range spread (`|dr| = 1..=2`), and pedestrian gait
/// (`|dd| = 1..=2` + low bulk speed) even when bulk velocities overlap.
fn classify_micro_doppler_heuristic(
    map: &DelayDopplerMap,
    peak_d: usize,
    peak_r: usize,
    abs_v: f32,
) -> TargetClass {
    let peak_db = map.power_db[peak_d][peak_r];

    // 1. Measure symmetric high-offset Doppler sidebands (UAV spinning propellers: |dd| in 3..=5).
    let mut uav_sideband_max = f32::NEG_INFINITY;
    for off in [3usize, 4, 5] {
        let dp = (peak_d + off) % NUM_DOPPLER_BINS;
        let dm = (peak_d + NUM_DOPPLER_BINS - off) % NUM_DOPPLER_BINS;
        uav_sideband_max = uav_sideband_max
            .max(map.power_db[dp][peak_r])
            .max(map.power_db[dm][peak_r]);
    }
    let rotor_margin_db = peak_db - uav_sideband_max;

    // 2. Measure extended range spread at same Doppler bin (Vehicle chassis: |dr| in 1..=2).
    let r_m1 = map.power_db[peak_d][peak_r.saturating_sub(1)];
    let r_p1 = map.power_db[peak_d][(peak_r + 1).min(NUM_RANGE_BINS - 1)];
    let r_m2 = map.power_db[peak_d][peak_r.saturating_sub(2)];
    let r_p2 = map.power_db[peak_d][(peak_r + 2).min(NUM_RANGE_BINS - 1)];
    let range_spread_1 = peak_db - r_m1.max(r_p1);
    let range_spread_2 = peak_db - r_m2.max(r_p2);

    // 3. Measure tight gait Doppler sidebands (Pedestrian limbs: |dd| == 1..=2).
    let dp2 = (peak_d + 2) % NUM_DOPPLER_BINS;
    let dm2 = (peak_d + NUM_DOPPLER_BINS - 2) % NUM_DOPPLER_BINS;
    let gait_margin_db = peak_db - map.power_db[dp2][peak_r].max(map.power_db[dm2][peak_r]);

    // Strong rotor harmonics -> UAV regardless of hovering/slow or fast speed.
    if rotor_margin_db < 18.0 && rotor_margin_db > 4.0 {
        return TargetClass::Uav;
    }
    // Extended metallic range body -> Vehicle even at slow urban speeds.
    if range_spread_1 < 9.5 && range_spread_2 < 16.0 {
        return TargetClass::Vehicle;
    }
    // Tight gait micro-Doppler + pedestrian speed envelope.
    if abs_v < 4.0 && gait_margin_db < 18.0 {
        return TargetClass::Pedestrian;
    }
    // Fallback kinematic prior when SNR is too low to resolve micro-Doppler sidebands.
    if abs_v < 3.6 {
        TargetClass::Pedestrian
    } else if abs_v < 13.0 {
        TargetClass::Vehicle
    } else {
        TargetClass::Uav
    }
}

impl SensingInferenceEngine for CaCfar2DEngine {
    fn backend_name(&self) -> &'static str {
        "ca-cfar-2d-sat-cpu"
    }

    fn infer_multi(
        &mut self,
        map: &DelayDopplerMap,
        out: &mut [RawDetection; MAX_TARGETS_PER_CPI],
    ) -> usize {
        self.detect_peaks(map, out)
    }
}

/// Extracts a range-invariant, SNR-normalized `16x16` local micro-Doppler patch
/// centered on `(peak_d, peak_r)` into `out` (zero heap allocations).
///
/// Doppler wraps periodically modulo [`NUM_DOPPLER_BINS`]; Range clamps to
/// `[0, NUM_RANGE_BINS - 1]`. Power is normalized relative to `[peak_db - 45, peak_db]`
/// so the 2D CNN learns true micro-Doppler and range-extent morphology independent
/// of $1/R^4$ path loss or absolute scene coordinates.
pub fn extract_micro_doppler_patch(
    map: &DelayDopplerMap,
    peak_d: usize,
    peak_r: usize,
    out: &mut [f32; MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE],
) {
    let half = (MICRO_DOPPLER_PATCH_SIZE / 2) as isize;
    let peak_db = map.power_db[peak_d % NUM_DOPPLER_BINS][peak_r.min(NUM_RANGE_BINS - 1)];
    let floor_db = peak_db - 45.0;

    for row in 0..MICRO_DOPPLER_PATCH_SIZE {
        let d_off = (row as isize) - half;
        let d_idx =
            ((peak_d as isize + d_off).rem_euclid(NUM_DOPPLER_BINS as isize)) as usize;
        let dst_row = row * MICRO_DOPPLER_PATCH_SIZE;
        for col in 0..MICRO_DOPPLER_PATCH_SIZE {
            let r_off = (col as isize) - half;
            let r_idx = (peak_r as isize + r_off).clamp(0, (NUM_RANGE_BINS - 1) as isize) as usize;
            let db = map.power_db[d_idx][r_idx];
            let norm = if db.is_finite() {
                ((db - floor_db) / 45.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            out[dst_row + col] = norm;
        }
    }
}

/// ONNX Runtime (`ort`) multi-target inference engine executing an exported 2D
/// micro-Doppler ConvNet on local `16x16` patches centered on each 2D CA-CFAR peak.
///
/// Expected ONNX contract (`v1.0.0`):
/// - Input `micro_doppler_patch`: `[N, 1, 16, 16]` (`f32`, peak-normalized `[0, 1]`)
/// - Output `logits`: `[N, 4]` (`[clutter, pedestrian, vehicle, uav]`)
pub struct OrtInferenceEngine {
    _env: ort::environment::Environment,
    session: ort::session::Session,
    batch_buf: [f32; MAX_TARGETS_PER_CPI * MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE],
    localizer: CaCfar2DEngine,
}

static ORT_ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
    std::sync::OnceLock::new();

fn shared_ort_env() -> Result<ort::environment::Environment, InferenceError> {
    let res = ORT_ENV.get_or_init(|| {
        let env_builder = if let Ok(dylib_path) = std::env::var("ORT_DYLIB_PATH") {
            ort::init_from(dylib_path).map_err(|e| e.to_string())?
        } else {
            ort::init()
        };
        env_builder
            .with_name("glint-weft-sdf")
            .build()
            .map_err(|e| e.to_string())
    });
    res.clone().map_err(InferenceError::Ort)
}

impl OrtInferenceEngine {
    /// Initializes ONNX Runtime dynamically and loads a `16x16` micro-Doppler ONNX model.
    pub fn try_from_model_path<P: AsRef<Path>>(model_path: P) -> Result<Self, InferenceError> {
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(InferenceError::ModelNotFound(path.display().to_string()));
        }

        let env = shared_ort_env()?;

        let session = ort::session::Session::builder(&env)
            .map_err(|e| InferenceError::Ort(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| InferenceError::Ort(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| InferenceError::Ort(e.to_string()))?;

        Ok(Self {
            _env: env,
            session,
            batch_buf: [0.0f32; MAX_TARGETS_PER_CPI * MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE],
            localizer: CaCfar2DEngine::default(),
        })
    }

    fn classify_batch(
        &mut self,
        n_peaks: usize,
        out_cls: &mut [(TargetClass, f32); MAX_TARGETS_PER_CPI],
    ) -> bool {
        let patch_elems = MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE;
        let shape = [
            n_peaks,
            1,
            MICRO_DOPPLER_PATCH_SIZE,
            MICRO_DOPPLER_PATCH_SIZE,
        ];
        let slice = &self.batch_buf[..(n_peaks * patch_elems)];
        let Ok(input_val) = ort::value::TensorRef::from_array_view((shape, slice)) else {
            return false;
        };
        let Ok(outputs) = self.session.run(ort::inputs![input_val]) else {
            return false;
        };
        let Ok((_shape, logits)) = outputs[0].try_extract_tensor::<f32>() else {
            return false;
        };
        if logits.len() < n_peaks * 4 {
            return false;
        }

        for p_idx in 0..n_peaks {
            let row = &logits[(p_idx * 4)..(p_idx * 4 + 4)];
            let max_logit = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = [0.0f32; 4];
            let mut sum = 0.0f32;
            for i in 0..4 {
                exps[i] = (row[i] - max_logit).exp();
                sum += exps[i];
            }
            let mut best_cls = 0usize;
            let mut best_prob = 0.0f32;
            for (i, &e) in exps.iter().enumerate() {
                let p = e / sum.max(1e-6);
                if p > best_prob {
                    best_prob = p;
                    best_cls = i;
                }
            }
            out_cls[p_idx] = (TargetClass::from_u8(best_cls as u8), best_prob);
        }
        true
    }
}

impl SensingInferenceEngine for OrtInferenceEngine {
    fn backend_name(&self) -> &'static str {
        "ort-microdoppler-cnn-16x16"
    }

    fn infer_multi(
        &mut self,
        map: &DelayDopplerMap,
        out: &mut [RawDetection; MAX_TARGETS_PER_CPI],
    ) -> usize {
        let mut peaks = [RawDetection::default(); MAX_TARGETS_PER_CPI];
        let n_peaks = self.localizer.detect_peaks(map, &mut peaks);
        if n_peaks == 0 {
            return 0;
        }

        let patch_elems = MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE;
        let mut patch = [0.0f32; MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE];
        for (i, det) in peaks[..n_peaks].iter().enumerate() {
            extract_micro_doppler_patch(
                map,
                det.peak_d as usize,
                det.peak_r as usize,
                &mut patch,
            );
            self.batch_buf[(i * patch_elems)..((i + 1) * patch_elems)].copy_from_slice(&patch);
        }

        let mut cls_out = [(TargetClass::Clutter, 0.0f32); MAX_TARGETS_PER_CPI];
        let mut n_out = 0usize;
        if self.classify_batch(n_peaks, &mut cls_out) {
            for i in 0..n_peaks {
                let (cls, prob) = cls_out[i];
                if cls == TargetClass::Clutter {
                    continue;
                }
                out[n_out] = RawDetection {
                    target_class: cls,
                    confidence: prob,
                    ..peaks[i]
                };
                n_out += 1;
            }
        } else {
            out[..n_peaks].copy_from_slice(&peaks[..n_peaks]);
            n_out = n_peaks;
        }
        n_out
    }
}

/// Convenience helper: tries ONNX Runtime if `model_path` is provided and
/// available, otherwise returns [`CaCfar2DEngine`].
pub fn build_inference_engine(model_path: Option<&Path>) -> Box<dyn SensingInferenceEngine> {
    if let Some(path) = model_path {
        match OrtInferenceEngine::try_from_model_path(path) {
            Ok(engine) => return Box::new(engine),
            Err(err) => {
                tracing::warn!("Falling back to CaCfar2DEngine: {err}");
            }
        }
    }
    Box::new(CaCfar2DEngine::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ca_cfar_2d_detects_three_simultaneous_targets_with_sub_bin_accuracy() {
        let mut map = DelayDopplerMap::default();
        for row in &mut map.power_db {
            row.fill(-85.0);
        }
        // Inject static DC clutter ridge at d == 16 to verify clutter-edge masking.
        let half_d = NUM_DOPPLER_BINS / 2;
        map.power_db[half_d].fill(-30.0);

        // Inject 3 simultaneous targets with fractional-bin Gaussian/sinc mainlobe profiles:
        // Target 1: r = 12.30 bins, d = half_d + 2.25 (Pedestrian)
        // Target 2: r = 28.70 bins, d = half_d - 6.30 (Vehicle with extended range spread)
        // Target 3: r = 45.20 bins, d = half_d + 10.15 (UAV with rotor sidebands at +/-4 bins)
        let targets = [
            (12.30f32, half_d as f32 + 2.25, -40.0f32),
            (28.70f32, half_d as f32 - 6.30, -36.0f32),
            (45.20f32, half_d as f32 + 10.15, -38.0f32),
        ];

        for &(tr, td, peak_db) in &targets {
            for (d, row) in map.power_db.iter_mut().enumerate() {
                if d == half_d {
                    continue;
                }
                let dd = (d as f32 - td).abs();
                let dd = dd.min(NUM_DOPPLER_BINS as f32 - dd);
                for (r, cell) in row.iter_mut().enumerate().skip(1) {
                    let dr = (r as f32 - tr).abs();
                    if dr <= 2.5 && dd <= 2.5 {
                        let lobe_db = peak_db - 12.0 * (dr * dr + dd * dd);
                        *cell = cell.max(lobe_db);
                    }
                }
            }
        }
        // Add UAV rotor micro-Doppler sidebands at +/-4 Doppler bins (must NOT spawn ghost targets).
        map.power_db[(half_d + 14) % NUM_DOPPLER_BINS][45] = -51.0;
        map.power_db[(half_d + 6) % NUM_DOPPLER_BINS][45] = -51.0;

        let mut engine = CaCfar2DEngine::default();
        let mut dets = [RawDetection::default(); MAX_TARGETS_PER_CPI];
        let count = engine.infer_multi(&map, &mut dets);

        assert_eq!(
            count, 3,
            "expected exactly 3 targets (rotor sidebands suppressed), got {count}: {:?}",
            &dets[..count]
        );

        // Verify sub-bin range accuracy (< 0.15 m RMSE) against all 3 ground-truth ranges.
        for &(tr, _td, _) in &targets {
            let expected_m = tr * map.range_resolution_m;
            let best_err = dets[..count]
                .iter()
                .map(|d| (d.range_m - expected_m).abs())
                .fold(f32::INFINITY, f32::min);
            assert!(
                best_err < 0.15,
                "sub-bin range error too large for r={tr}: best_err={best_err:.4} m"
            );
        }
    }

    #[test]
    fn micro_doppler_patch_wraps_doppler_and_is_peak_normalized() {
        let mut map = DelayDopplerMap::default();
        for row in &mut map.power_db {
            row.fill(-90.0);
        }
        map.power_db[0][10] = -30.0;
        map.power_db[NUM_DOPPLER_BINS - 1][10] = -45.0;

        let mut patch = [0.0f32; MICRO_DOPPLER_PATCH_SIZE * MICRO_DOPPLER_PATCH_SIZE];
        extract_micro_doppler_patch(&map, 0, 10, &mut patch);
        let center = (MICRO_DOPPLER_PATCH_SIZE / 2) * MICRO_DOPPLER_PATCH_SIZE
            + (MICRO_DOPPLER_PATCH_SIZE / 2);
        let wrapped_above = (MICRO_DOPPLER_PATCH_SIZE / 2 - 1) * MICRO_DOPPLER_PATCH_SIZE
            + (MICRO_DOPPLER_PATCH_SIZE / 2);
        assert!((patch[center] - 1.0).abs() < 1e-5);
        assert!((patch[wrapped_above] - (30.0 / 45.0)).abs() < 1e-4);
    }
}
