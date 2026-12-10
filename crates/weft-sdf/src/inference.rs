//! Real-time spatial AI inference backends for WeftSDF.
//!
//! Defines [`SensingInferenceEngine`] with two concrete implementations:
//! 1. [`CfarHeuristicEngine`]: Physics-informed 2D CA-CFAR + Doppler signature
//!    classifier for immediate zero-dependency CI testing and baseline evaluation.
//! 2. [`OrtInferenceEngine`]: ONNX Runtime (`ort`) backend executing exported
//!    PyTorch Range-Doppler CNNs (CPU EP or TensorRT EP on NVIDIA GPUs).

use glint_proto::{DelayDopplerMap, TargetClass, NUM_DOPPLER_BINS, NUM_RANGE_BINS};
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
    /// Runs inference on one 2D Range-Doppler heatmap, returning the primary
    /// detected moving target (if above detection threshold).
    fn infer(&mut self, map: &DelayDopplerMap) -> Option<RawDetection>;

    /// Human-readable backend name for telemetry & paper tables.
    fn backend_name(&self) -> &'static str;
}

/// Fast, deterministic 2D CA-CFAR + Doppler-signature classifier for CI and
/// CPU-only verification when `libonnxruntime` / GPU TensorRT is unavailable.
#[derive(Debug, Clone)]
pub struct CfarHeuristicEngine {
    /// Minimum SNR above local noise floor (dB) to declare a target detection.
    pub snr_threshold_db: f32,
    /// Minimum absolute radial velocity (m/s) to distinguish moving targets from static clutter.
    pub min_moving_speed_mps: f32,
}

impl Default for CfarHeuristicEngine {
    fn default() -> Self {
        Self {
            snr_threshold_db: 12.0,
            min_moving_speed_mps: 0.45,
        }
    }
}

impl SensingInferenceEngine for CfarHeuristicEngine {
    fn backend_name(&self) -> &'static str {
        "cfar-heuristic-cpu"
    }

    fn infer(&mut self, map: &DelayDopplerMap) -> Option<RawDetection> {
        let half_d = NUM_DOPPLER_BINS / 2;

        // Compute global noise floor (mean power excluding DC clutter bin) and locate peak.
        let mut sum_db = 0.0f64;
        let mut count = 0usize;
        let mut peak_db = f32::NEG_INFINITY;
        let mut peak_d = half_d;
        let mut peak_r = 0usize;

        for d in 0..NUM_DOPPLER_BINS {
            // Skip exact zero-Doppler static clutter ridge when searching for moving targets.
            if d == half_d {
                continue;
            }
            for r in 1..NUM_RANGE_BINS {
                let v = map.power_db[d][r];
                sum_db += v as f64;
                count += 1;
                if v > peak_db {
                    peak_db = v;
                    peak_d = d;
                    peak_r = r;
                }
            }
        }

        if count == 0 {
            return None;
        }

        let noise_floor_db = (sum_db / count as f64) as f32;
        let snr_db = peak_db - noise_floor_db;

        if snr_db < self.snr_threshold_db {
            return None;
        }

        let range_m = (peak_r as f32) * map.range_resolution_m;
        let doppler_offset = (peak_d as i32) - (half_d as i32);
        let radial_velocity_mps = (doppler_offset as f32) * map.velocity_resolution_mps;
        let abs_v = radial_velocity_mps.abs();

        let target_class = if abs_v < self.min_moving_speed_mps {
            TargetClass::Clutter
        } else if abs_v < 4.5 {
            TargetClass::Pedestrian
        } else if abs_v < 13.5 {
            TargetClass::Vehicle
        } else {
            TargetClass::Uav
        };

        if target_class == TargetClass::Clutter {
            return None;
        }

        // Map SNR margin smoothly into [0.55, 0.99] confidence.
        let confidence = (0.55 + ((snr_db - self.snr_threshold_db) / 30.0).clamp(0.0, 0.44))
            .clamp(0.0, 0.99);

        Some(RawDetection {
            cell_id: map.cell_id,
            frame_seq: map.frame_seq,
            target_class,
            confidence,
            range_m,
            radial_velocity_mps,
            snr_db,
        })
    }
}

/// ONNX Runtime (`ort`) inference engine executing exported Range-Doppler CNNs.
///
/// Expects an ONNX model with:
/// - Input tensor `range_doppler`: shape `[1, 1, NUM_DOPPLER_BINS, NUM_RANGE_BINS]` (`f32`, normalized dB)
/// - Output tensor `logits`: shape `[1, 4]` (`[clutter, pedestrian, vehicle, uav]`)
///
/// Combines ONNX class probabilities with CFAR peak localization so range and
/// velocity remain physically grounded even with compact classification CNNs.
pub struct OrtInferenceEngine {
    _env: ort::environment::Environment,
    session: ort::session::Session,
    input_buf: [f32; NUM_DOPPLER_BINS * NUM_RANGE_BINS],
    localizer: CfarHeuristicEngine,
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
    /// Attempts to initialize ONNX Runtime dynamically and load `model_path`.
    ///
    /// Returns [`InferenceError`] if `libonnxruntime` or the model file is not
    /// available so callers can gracefully fall back to [`CfarHeuristicEngine`].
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
            input_buf: [0.0f32; NUM_DOPPLER_BINS * NUM_RANGE_BINS],
            localizer: CfarHeuristicEngine::default(),
        })
    }
}

impl SensingInferenceEngine for OrtInferenceEngine {
    fn backend_name(&self) -> &'static str {
        "ort-onnx-runtime"
    }

    fn infer(&mut self, map: &DelayDopplerMap) -> Option<RawDetection> {
        // Normalize dB power map into [0, 1] inside pre-allocated flat buffer.
        for d in 0..NUM_DOPPLER_BINS {
            let row_offset = d * NUM_RANGE_BINS;
            for r in 0..NUM_RANGE_BINS {
                let norm = ((map.power_db[d][r] + 120.0) / 120.0).clamp(0.0, 1.0);
                self.input_buf[row_offset + r] = norm;
            }
        }

        let shape = [1usize, 1, NUM_DOPPLER_BINS, NUM_RANGE_BINS];
        let input_val =
            ort::value::TensorRef::from_array_view((shape, self.input_buf.as_slice())).ok()?;
        let outputs = self.session.run(ort::inputs![input_val]).ok()?;

        // Extract class logits from first output tensor.
        let (_shape, logits) = outputs[0].try_extract_tensor::<f32>().ok()?;
        if logits.len() < 4 {
            return self.localizer.infer(map);
        }

        // Softmax over [Clutter, Pedestrian, Vehicle, Uav].
        let max_logit = logits[..4]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; 4];
        let mut sum = 0.0f32;
        for i in 0..4 {
            exps[i] = (logits[i] - max_logit).exp();
            sum += exps[i];
        }
        let mut best_cls = 0usize;
        let mut best_prob = 0.0f32;
        for i in 0..4 {
            let p = exps[i] / sum.max(1e-6);
            if p > best_prob {
                best_prob = p;
                best_cls = i;
            }
        }

        let target_class = TargetClass::from_u8(best_cls as u8);
        if target_class == TargetClass::Clutter {
            return None;
        }

        let loc = self.localizer.infer(map)?;
        Some(RawDetection {
            target_class,
            confidence: best_prob,
            ..loc
        })
    }
}

/// Convenience helper: tries ONNX Runtime if `model_path` is provided and
/// available, otherwise returns [`CfarHeuristicEngine`].
pub fn build_inference_engine(model_path: Option<&Path>) -> Box<dyn SensingInferenceEngine> {
    if let Some(path) = model_path {
        match OrtInferenceEngine::try_from_model_path(path) {
            Ok(engine) => return Box::new(engine),
            Err(err) => {
                tracing::warn!("Falling back to CfarHeuristicEngine: {err}");
            }
        }
    }
    Box::new(CfarHeuristicEngine::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfar_detects_uav_peak_above_noise_floor() {
        let mut map = DelayDopplerMap::default();
        // Noise floor at -80 dB.
        for d in 0..NUM_DOPPLER_BINS {
            for r in 0..NUM_RANGE_BINS {
                map.power_db[d][r] = -80.0;
            }
        }
        // Inject strong target at range bin 20 (7.5 m) and Doppler offset +12 (~10 m/s -> Vehicle).
        let half_d = NUM_DOPPLER_BINS / 2;
        map.power_db[half_d + 12][20] = -35.0;

        let mut engine = CfarHeuristicEngine::default();
        let det = engine.infer(&map).expect("should detect moving target");
        assert_eq!(det.target_class, TargetClass::Vehicle);
        assert!((det.range_m - 20.0 * map.range_resolution_m).abs() < 1e-3);
        assert!(det.snr_db > 40.0);
    }
}
