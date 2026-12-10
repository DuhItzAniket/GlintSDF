//! Zero-allocation 2D Range-Doppler / Delay-Doppler FFT processor.
//!
//! All FFT plans, scratch buffers, Hann windows, clutter-subtraction state, and
//! CPI matrices are allocated once when constructing [`RangeDopplerProcessor`].
//! Calling [`RangeDopplerProcessor::ingest_echo`] and
//! [`RangeDopplerProcessor::process_cpi`] performs **zero heap allocations**.

use glint_proto::{
    now_ns, CirEcho, DelayDopplerMap, StageTimestamps, NUM_DOPPLER_BINS, NUM_RANGE_BINS,
};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

const SPEED_OF_LIGHT_MPS: f32 = 299_792_458.0;
const POWER_FLOOR_EPS: f32 = 1e-12;

/// Configuration for the baseband 2D Range-Doppler processor.
#[derive(Debug, Clone, Copy)]
pub struct DspConfig {
    /// Carrier frequency in GHz (e.g., 28.0 GHz mmWave / FR2).
    pub carrier_freq_ghz: f32,
    /// Sensing OFDM bandwidth in MHz (e.g., 400.0 MHz -> 0.375 m range resolution).
    pub bandwidth_mhz: f32,
    /// Slow-time symbol spacing (PRI) in microseconds (e.g., 100.0 us).
    pub symbol_duration_us: f32,
    /// Exponential moving average alpha for static urban clutter subtraction (0.0 disables).
    pub clutter_ema_alpha: f32,
    /// Whether `CirEcho::taps` are already in delay domain (`true`, standard CIR)
    /// or frequency-domain subcarriers requiring a range IFFT (`false`).
    pub input_is_delay_domain: bool,
}

impl Default for DspConfig {
    fn default() -> Self {
        Self {
            carrier_freq_ghz: 28.0,
            bandwidth_mhz: 400.0,
            symbol_duration_us: 100.0,
            clutter_ema_alpha: 0.05,
            input_is_delay_domain: true,
        }
    }
}

impl DspConfig {
    /// Range resolution ΔR = c / (2 * B) in meters.
    #[inline]
    pub fn range_resolution_m(&self) -> f32 {
        let bw_hz = self.bandwidth_mhz * 1e6;
        SPEED_OF_LIGHT_MPS / (2.0 * bw_hz)
    }

    /// Velocity resolution Δv = λ / (2 * N_doppler * T_sym) in m/s.
    #[inline]
    pub fn velocity_resolution_mps(&self) -> f32 {
        let lambda = SPEED_OF_LIGHT_MPS / (self.carrier_freq_ghz * 1e9);
        let cpi_s = (NUM_DOPPLER_BINS as f32) * (self.symbol_duration_us * 1e-6);
        lambda / (2.0 * cpi_s)
    }
}

/// Per-worker zero-allocation 2D Range-Doppler processor.
pub struct RangeDopplerProcessor {
    cell_id: u16,
    config: DspConfig,
    range_fft: Arc<dyn Fft<f32>>,
    doppler_fft: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    range_window: [f32; NUM_RANGE_BINS],
    doppler_window: [f32; NUM_DOPPLER_BINS],
    cpi_buffer: [[Complex<f32>; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
    work_matrix: [[Complex<f32>; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
    doppler_col: [Complex<f32>; NUM_DOPPLER_BINS],
    clutter_ema: [Complex<f32>; NUM_RANGE_BINS],
    clutter_initialized: bool,
    symbols_accumulated: usize,
    last_frame_seq: u32,
    latest_ingress_ns: u64,
}

impl RangeDopplerProcessor {
    /// Allocates all FFT plans and scratch buffers once for this worker thread.
    pub fn new(cell_id: u16, config: DspConfig) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let range_fft = planner.plan_fft_inverse(NUM_RANGE_BINS);
        let doppler_fft = planner.plan_fft_forward(NUM_DOPPLER_BINS);
        let scratch_len = range_fft
            .get_inplace_scratch_len()
            .max(doppler_fft.get_inplace_scratch_len());

        let mut range_window = [1.0f32; NUM_RANGE_BINS];
        for (i, w) in range_window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / (NUM_RANGE_BINS - 1) as f32).cos());
        }

        let mut doppler_window = [1.0f32; NUM_DOPPLER_BINS];
        for (i, w) in doppler_window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / (NUM_DOPPLER_BINS - 1) as f32).cos());
        }

        Self {
            cell_id,
            config,
            range_fft,
            doppler_fft,
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            range_window,
            doppler_window,
            cpi_buffer: [[Complex::new(0.0, 0.0); NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
            work_matrix: [[Complex::new(0.0, 0.0); NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
            doppler_col: [Complex::new(0.0, 0.0); NUM_DOPPLER_BINS],
            clutter_ema: [Complex::new(0.0, 0.0); NUM_RANGE_BINS],
            clutter_initialized: false,
            symbols_accumulated: 0,
            last_frame_seq: 0,
            latest_ingress_ns: 0,
        }
    }

    /// Ingests one CIR echo into the current CPI buffer with zero heap allocations.
    ///
    /// Returns `true` when a full CPI (`NUM_DOPPLER_BINS` slow-time symbols) has
    /// been accumulated and [`Self::process_cpi`] should be invoked.
    #[inline]
    pub fn ingest_echo(&mut self, echo: &CirEcho) -> bool {
        let row_idx = self.symbols_accumulated % NUM_DOPPLER_BINS;
        let row = &mut self.cpi_buffer[row_idx];

        for (r, tap) in echo.taps.iter().enumerate() {
            row[r] = Complex::new(tap.re, tap.im);
        }

        self.last_frame_seq = echo.frame_seq;
        self.latest_ingress_ns = echo.t_rf_ingress_ns;
        self.symbols_accumulated += 1;

        self.symbols_accumulated >= NUM_DOPPLER_BINS
    }

    /// Computes the 2D Range-Doppler power map directly into `out` with **zero
    /// heap allocations**, stamping `t_cleave_done_ns` upon completion.
    pub fn process_cpi(&mut self, out: &mut DelayDopplerMap) {
        // Step 1: Copy CPI buffer into scratch matrix & optionally run fast-time range IFFT.
        for d in 0..NUM_DOPPLER_BINS {
            for r in 0..NUM_RANGE_BINS {
                let sample = self.cpi_buffer[d][r];
                self.work_matrix[d][r] = if self.config.input_is_delay_domain {
                    sample
                } else {
                    sample * self.range_window[r]
                };
            }
            if !self.config.input_is_delay_domain {
                self.range_fft
                    .process_with_scratch(&mut self.work_matrix[d], &mut self.fft_scratch);
                let inv_n = 1.0 / (NUM_RANGE_BINS as f32);
                for r in 0..NUM_RANGE_BINS {
                    self.work_matrix[d][r] *= inv_n;
                }
            }
        }

        // Step 2: Static urban multipath clutter subtraction (per-range-bin DC / EMA removal).
        if self.config.clutter_ema_alpha > 0.0 {
            let alpha = self.config.clutter_ema_alpha;
            let one_minus_alpha = 1.0 - alpha;
            let inv_d = 1.0 / (NUM_DOPPLER_BINS as f32);

            for r in 0..NUM_RANGE_BINS {
                // Compute slow-time mean across this CPI for range bin `r`.
                let mut cpi_mean = Complex::new(0.0f32, 0.0f32);
                for d in 0..NUM_DOPPLER_BINS {
                    cpi_mean += self.work_matrix[d][r];
                }
                cpi_mean *= inv_d;

                if !self.clutter_initialized {
                    self.clutter_ema[r] = cpi_mean;
                } else {
                    self.clutter_ema[r] =
                        self.clutter_ema[r] * one_minus_alpha + cpi_mean * alpha;
                }

                // Subtract static clutter estimate (cancels 0-Doppler building reflections).
                let clutter = self.clutter_ema[r];
                for d in 0..NUM_DOPPLER_BINS {
                    self.work_matrix[d][r] -= clutter;
                }
            }
            self.clutter_initialized = true;
        }

        // Step 3: Slow-time Doppler FFT along each range bin + FFT shift (0 m/s centered).
        let half = NUM_DOPPLER_BINS / 2;
        let inv_doppler_scale = 1.0 / (NUM_DOPPLER_BINS as f32);

        for r in 0..NUM_RANGE_BINS {
            for d in 0..NUM_DOPPLER_BINS {
                self.doppler_col[d] = self.work_matrix[d][r] * self.doppler_window[d];
            }

            self.doppler_fft
                .process_with_scratch(&mut self.doppler_col, &mut self.fft_scratch);

            for d in 0..NUM_DOPPLER_BINS {
                let shifted_d = (d + half) % NUM_DOPPLER_BINS;
                let z = self.doppler_col[d] * inv_doppler_scale;
                let power = z.norm_sqr().max(POWER_FLOOR_EPS);
                out.power_db[shifted_d][r] = 10.0 * power.log10();
            }
        }

        // Reset symbol accumulator for the next non-overlapping CPI.
        self.symbols_accumulated = 0;

        // Populate metadata & nanosecond provenance timestamp.
        out.cell_id = self.cell_id;
        out.num_range_bins = NUM_RANGE_BINS as u16;
        out.num_doppler_bins = NUM_DOPPLER_BINS as u16;
        out.frame_seq = self.last_frame_seq;
        out.range_resolution_m = self.config.range_resolution_m();
        out.velocity_resolution_mps = self.config.velocity_resolution_mps();
        out.timestamps = StageTimestamps {
            t_rf_ingress_ns: self.latest_ingress_ns,
            t_cleave_done_ns: now_ns(),
            t_weft_infer_done_ns: 0,
            t_alert_emit_ns: 0,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glint_proto::Complex32;

    #[test]
    fn recovers_moving_target_range_and_doppler_bin() {
        let cfg = DspConfig {
            clutter_ema_alpha: 0.0, // disable EMA for exact analytical single-CPI test
            ..DspConfig::default()
        };
        let mut proc = RangeDopplerProcessor::new(0, cfg);

        let target_range_bin: usize = 22;
        // Positive Doppler bin offset +5 from DC (shifted index = 16 + 5 = 21).
        let doppler_offset: i32 = 5;

        for sym in 0..NUM_DOPPLER_BINS {
            let mut taps = [Complex32::default(); NUM_RANGE_BINS];
            // Moving target phase evolution across slow time: exp(-j 2pi * k * n / N)
            // Note: rustfft forward FFT uses exp(-j 2pi k n / N), so input exp(+j 2pi k n / N)
            // produces a sharp peak at bin +k.
            let phase = 2.0 * PI * (doppler_offset as f32) * (sym as f32) / (NUM_DOPPLER_BINS as f32);
            taps[target_range_bin] = Complex32::new(phase.cos(), phase.sin());

            let echo = CirEcho {
                cell_id: 0,
                symbol_idx: sym as u16,
                frame_seq: sym as u32,
                carrier_freq_ghz: cfg.carrier_freq_ghz,
                bandwidth_mhz: cfg.bandwidth_mhz,
                t_rf_ingress_ns: 1000 + sym as u64,
                taps,
            };
            let ready = proc.ingest_echo(&echo);
            assert_eq!(ready, sym == NUM_DOPPLER_BINS - 1);
        }

        let mut map = DelayDopplerMap::default();
        proc.process_cpi(&mut map);

        // Locate global peak in the Delay-Doppler map.
        let mut best_val = f32::NEG_INFINITY;
        let mut best_d = 0usize;
        let mut best_r = 0usize;
        for d in 0..NUM_DOPPLER_BINS {
            for r in 0..NUM_RANGE_BINS {
                if map.power_db[d][r] > best_val {
                    best_val = map.power_db[d][r];
                    best_d = d;
                    best_r = r;
                }
            }
        }

        assert_eq!(best_r, target_range_bin);
        assert_eq!(best_d, (NUM_DOPPLER_BINS / 2) + doppler_offset as usize);
        assert!(map.timestamps.t_cleave_done_ns > 0);
    }
}
