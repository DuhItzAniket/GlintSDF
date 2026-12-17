//! Zero-allocation 2D Range-Doppler / Delay-Doppler FFT & OFDM Reciprocal Pilot
//! Baseband Processor (`#![forbid(unsafe_code)]`).
//!
//! Supports both:
//! - Delay-domain CIR echoes (`echo.is_freq_domain == 0`)
//! - 3GPP NR OFDM frequency-domain sensing pilot grids (`echo.is_freq_domain == 1`):
//!   computes Tikhonov-regularized reciprocal channel estimates
//!   `H[k,n] = (Y[k,n] * conj(X[k,n])) / (|X[k,n]|^2 + eps)` followed by Hann-windowed
//!   fast-time Range IFFT, EMA static urban clutter cancellation, and slow-time Doppler FFT.
//!
//! All FFT plans, scratch buffers, windows, and CPI matrices are allocated once
//! at [`RangeDopplerProcessor::new`]; [`Self::ingest_echo`] and [`Self::process_cpi`]
//! perform strictly **zero heap allocations**.

use glint_proto::{
    now_ns, CirEcho, Complex32, DelayDopplerMap, StageTimestamps, NUM_DOPPLER_BINS, NUM_RANGE_BINS,
};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

const SPEED_OF_LIGHT_MPS: f32 = 299_792_458.0;
const POWER_FLOOR_EPS: f32 = 1e-12;
const RECIPROCAL_REG_EPS: f32 = 1e-6;

/// Zero-allocation 4-element half-wavelength ULA Bartlett Angle-of-Arrival (AoA)
/// beamformer returning estimated azimuth angle in degrees (`-60..=+60 deg`).
pub fn estimate_ula_aoa_deg(ant_samples: &[Complex32; 4]) -> f32 {
    let mut best_deg = 0.0f32;
    let mut best_power = f32::NEG_INFINITY;
    // Scan -60..=+60 deg in 2-degree steps (61 steering angles, zero heap alloc)
    for step in -30i32..=30i32 {
        let deg = (step * 2) as f32;
        let sin_theta = (deg * PI / 180.0).sin();
        let mut acc_re = 0.0f32;
        let mut acc_im = 0.0f32;
        for (m, s) in ant_samples.iter().enumerate() {
            // Half-wavelength spacing (d = lambda / 2): phase = -pi * m * sin(theta)
            let phase = -PI * (m as f32) * sin_theta;
            let (sin_p, cos_p) = phase.sin_cos();
            acc_re += s.re * cos_p - s.im * sin_p;
            acc_im += s.re * sin_p + s.im * cos_p;
        }
        let p = acc_re * acc_re + acc_im * acc_im;
        if p > best_power {
            best_power = p;
            best_deg = deg;
        }
    }
    best_deg
}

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
    /// Default domain when `echo.is_freq_domain == 0`. If `false`, runs fast-time Range IFFT.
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
    range_ifft: Arc<dyn Fft<f32>>,
    doppler_fft: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    range_window: [f32; NUM_RANGE_BINS],
    doppler_window: [f32; NUM_DOPPLER_BINS],
    cpi_buffer: [[Complex<f32>; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
    work_matrix: [[Complex<f32>; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
    doppler_col: [Complex<f32>; NUM_DOPPLER_BINS],
    clutter_ema: [Complex<f32>; NUM_RANGE_BINS],
    clutter_initialized: bool,
    cpi_is_freq_domain: bool,
    symbols_accumulated: usize,
    last_frame_seq: u32,
    latest_ingress_ns: u64,
    latest_aoa_deg: f32,
}

impl RangeDopplerProcessor {
    /// Allocates all FFT plans and scratch buffers once for this worker thread.
    pub fn new(cell_id: u16, config: DspConfig) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let range_ifft = planner.plan_fft_inverse(NUM_RANGE_BINS);
        let doppler_fft = planner.plan_fft_forward(NUM_DOPPLER_BINS);
        let scratch_len = range_ifft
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
            range_ifft,
            doppler_fft,
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            range_window,
            doppler_window,
            cpi_buffer: [[Complex::new(0.0, 0.0); NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
            work_matrix: [[Complex::new(0.0, 0.0); NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
            doppler_col: [Complex::new(0.0, 0.0); NUM_DOPPLER_BINS],
            clutter_ema: [Complex::new(0.0, 0.0); NUM_RANGE_BINS],
            clutter_initialized: false,
            cpi_is_freq_domain: !config.input_is_delay_domain,
            symbols_accumulated: 0,
            last_frame_seq: 0,
            latest_ingress_ns: 0,
            latest_aoa_deg: 0.0,
        }
    }

    /// Ingests one echo (delay-domain CIR or OFDM frequency-domain pilot symbol)
    /// into the current CPI buffer with zero heap allocations.
    ///
    /// When `echo.is_freq_domain == 1`, performs Tikhonov-regularized reciprocal
    /// OFDM channel estimation `H[k,n] = Y[k,n] * conj(X[k,n]) / (|X[k,n]|^2 + eps)`
    /// inline with zero allocations.
    #[inline]
    pub fn ingest_echo(&mut self, echo: &CirEcho) -> bool {
        let row_idx = self.symbols_accumulated % NUM_DOPPLER_BINS;
        let row = &mut self.cpi_buffer[row_idx];

        if echo.is_freq_domain != 0 {
            self.cpi_is_freq_domain = true;
            for (r, (rx, tx)) in echo.taps.iter().zip(echo.pilot_ref.iter()).enumerate() {
                let denom = tx.re * tx.re + tx.im * tx.im + RECIPROCAL_REG_EPS;
                let re = (rx.re * tx.re + rx.im * tx.im) / denom;
                let im = (rx.im * tx.re - rx.re * tx.im) / denom;
                row[r] = Complex::new(re, im);
            }
        } else {
            self.cpi_is_freq_domain = !self.config.input_is_delay_domain;
            for (r, tap) in echo.taps.iter().enumerate() {
                row[r] = Complex::new(tap.re, tap.im);
            }
        }

        self.last_frame_seq = echo.frame_seq;
        self.latest_ingress_ns = echo.t_rf_ingress_ns;
        self.latest_aoa_deg = echo.aoa_hint_deg;
        self.symbols_accumulated += 1;

        self.symbols_accumulated >= NUM_DOPPLER_BINS
    }

    /// Computes the 2D Range-Doppler power map directly into `out` with **zero
    /// heap allocations**, stamping `t_cleave_done_ns` upon completion.
    pub fn process_cpi(&mut self, out: &mut DelayDopplerMap) {
        let run_range_ifft = self.cpi_is_freq_domain;

        // Step 1: Copy CPI buffer into scratch matrix & optionally run fast-time range IFFT.
        for d in 0..NUM_DOPPLER_BINS {
            for r in 0..NUM_RANGE_BINS {
                let sample = self.cpi_buffer[d][r];
                self.work_matrix[d][r] = if run_range_ifft {
                    sample * self.range_window[r]
                } else {
                    sample
                };
            }
            if run_range_ifft {
                self.range_ifft
                    .process_with_scratch(&mut self.work_matrix[d], &mut self.fft_scratch);
                let inv_n = 1.0 / (NUM_RANGE_BINS as f32);
                for cell in &mut self.work_matrix[d] {
                    *cell *= inv_n;
                }
            }
        }

        // Step 2: Static urban multipath clutter subtraction (per-range-bin DC / EMA removal).
        if self.config.clutter_ema_alpha > 0.0 {
            let alpha = self.config.clutter_ema_alpha;
            let one_minus_alpha = 1.0 - alpha;
            let inv_d = 1.0 / (NUM_DOPPLER_BINS as f32);

            for r in 0..NUM_RANGE_BINS {
                let mut cpi_mean = Complex::new(0.0f32, 0.0f32);
                for row in &self.work_matrix {
                    cpi_mean += row[r];
                }
                cpi_mean *= inv_d;

                if !self.clutter_initialized {
                    self.clutter_ema[r] = cpi_mean;
                } else {
                    self.clutter_ema[r] =
                        self.clutter_ema[r] * one_minus_alpha + cpi_mean * alpha;
                }

                let clutter = self.clutter_ema[r];
                for row in &mut self.work_matrix {
                    row[r] -= clutter;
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

            for (d, &bin) in self.doppler_col.iter().enumerate() {
                let shifted_d = (d + half) % NUM_DOPPLER_BINS;
                let z = bin * inv_doppler_scale;
                let power = z.norm_sqr().max(POWER_FLOOR_EPS);
                out.power_db[shifted_d][r] = 10.0 * power.log10();
            }
        }

        self.symbols_accumulated = 0;

        out.cell_id = self.cell_id;
        out.num_range_bins = NUM_RANGE_BINS as u16;
        out.num_doppler_bins = NUM_DOPPLER_BINS as u16;
        out.frame_seq = self.last_frame_seq;
        out.range_resolution_m = self.config.range_resolution_m();
        out.velocity_resolution_mps = self.config.velocity_resolution_mps();
        out.aoa_hint_deg = self.latest_aoa_deg;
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

    #[test]
    fn recovers_moving_target_range_and_doppler_bin() {
        let cfg = DspConfig {
            clutter_ema_alpha: 0.0,
            ..DspConfig::default()
        };
        let mut proc = RangeDopplerProcessor::new(0, cfg);

        let target_range_bin: usize = 22;
        let doppler_offset: i32 = 5;

        for sym in 0..NUM_DOPPLER_BINS {
            let mut taps = [Complex32::default(); NUM_RANGE_BINS];
            let phase =
                2.0 * PI * (doppler_offset as f32) * (sym as f32) / (NUM_DOPPLER_BINS as f32);
            taps[target_range_bin] = Complex32::new(phase.cos(), phase.sin());

            let echo = CirEcho {
                cell_id: 0,
                symbol_idx: sym as u16,
                frame_seq: sym as u32,
                carrier_freq_ghz: cfg.carrier_freq_ghz,
                bandwidth_mhz: cfg.bandwidth_mhz,
                t_rf_ingress_ns: 1000 + sym as u64,
                taps,
                ..CirEcho::default()
            };
            let ready = proc.ingest_echo(&echo);
            assert_eq!(ready, sym == NUM_DOPPLER_BINS - 1);
        }

        let mut map = DelayDopplerMap::default();
        proc.process_cpi(&mut map);

        let mut best_val = f32::NEG_INFINITY;
        let mut best_d = 0usize;
        let mut best_r = 0usize;
        for (d, row) in map.power_db.iter().enumerate() {
            for (r, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_d = d;
                    best_r = r;
                }
            }
        }

        assert_eq!(best_r, target_range_bin);
        assert_eq!(best_d, (NUM_DOPPLER_BINS / 2) + doppler_offset as usize);
        assert!(map.timestamps.t_cleave_done_ns > 0);
    }

    #[test]
    fn ofdm_reciprocal_pilot_estimation_recovers_range_and_doppler() {
        let cfg = DspConfig {
            clutter_ema_alpha: 0.0,
            ..DspConfig::default()
        };
        let mut proc = RangeDopplerProcessor::new(0, cfg);

        let target_range_bin: usize = 17;
        let doppler_offset: i32 = -6;

        // Synthesize 3GPP OFDM frequency-domain received subcarriers Y[k,n] = X[k,n] * H[k,n]
        // where H[k,n] = exp(-j 2pi k r_bin / N_r) * exp(+j 2pi n d_off / N_d)
        for sym in 0..NUM_DOPPLER_BINS {
            let mut rx = [Complex32::default(); NUM_RANGE_BINS];
            let mut tx = [Complex32::default(); NUM_RANGE_BINS];
            let doppler_phase =
                2.0 * PI * (doppler_offset as f32) * (sym as f32) / (NUM_DOPPLER_BINS as f32);
            for k in 0..NUM_RANGE_BINS {
                // QPSK-like known pilot symbol X[k,n]
                let pilot_ang: f32 = if (k + sym) % 2 == 0 { 0.785 } else { -2.356 };
                let x_c = Complex::new(pilot_ang.cos(), pilot_ang.sin());
                tx[k] = Complex32::new(x_c.re, x_c.im);

                // Delay phase for inverse FFT (rustfft inverse FFT uses exp(+j 2pi k r / N),
                // so channel exp(-j 2pi k r_bin / N) produces peak at bin r_bin).
                let delay_phase =
                    -2.0 * PI * (k as f32) * (target_range_bin as f32) / (NUM_RANGE_BINS as f32);
                let h_c = Complex::new(
                    (delay_phase + doppler_phase).cos(),
                    (delay_phase + doppler_phase).sin(),
                );
                let y_c = x_c * h_c;
                rx[k] = Complex32::new(y_c.re, y_c.im);
            }

            let echo = CirEcho {
                cell_id: 0,
                symbol_idx: sym as u16,
                frame_seq: sym as u32,
                is_freq_domain: 1,
                taps: rx,
                pilot_ref: tx,
                ..CirEcho::default()
            };
            proc.ingest_echo(&echo);
        }

        let mut map = DelayDopplerMap::default();
        proc.process_cpi(&mut map);

        let mut best_val = f32::NEG_INFINITY;
        let mut best_d = 0usize;
        let mut best_r = 0usize;
        for (d, row) in map.power_db.iter().enumerate() {
            for (r, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_d = d;
                    best_r = r;
                }
            }
        }
        assert_eq!(best_r, target_range_bin);
        assert_eq!(best_d, ((NUM_DOPPLER_BINS as i32 / 2) + doppler_offset) as usize);
    }

    #[test]
    fn ula_bartlett_beamformer_recovers_azimuth() {
        let true_deg = 24.0f32;
        let sin_t = (true_deg * PI / 180.0).sin();
        let mut ant = [Complex32::default(); 4];
        for (m, a) in ant.iter_mut().enumerate() {
            let phase = PI * (m as f32) * sin_t;
            *a = Complex32::new(phase.cos(), phase.sin());
        }
        let est = estimate_ula_aoa_deg(&ant);
        assert!((est - true_deg).abs() <= 2.0, "est={est}, true={true_deg}");
    }
}
