//! **glint-bench** (`v1.0.0`, `#![forbid(unsafe_code)]`): Multi-cell load generator
//! and rigorous wireless/systems evaluation harness for GlintSDF.
//!
//! Measures:
//! 1. Sensing-to-Alert P50/P99/P99.9 latency + exact stage-by-stage breakdown
//!    (`t_rf_ingress_ns -> t_cleave_done_ns -> t_weft_infer_done_ns -> t_alert_emit_ns`)
//!    using spin-paced token-bucket arrival scheduling (zero OS `sleep` timer jitter).
//! 2. Multi-target tracking KPIs using exact Hungarian per-CPI assignment against
//!    `TRACE_VERSION = 2` (and `v1`) ground truth:
//!    - **OSPA** (Optimal Sub-Pattern Assignment, cutoff $c = 4.0\text{ m}$, $p = 1$)
//!    - **MOTA** (Multiple Object Tracking Accuracy), **MOTP** (m), **ID Switches**
//!    - **Hungarian Detection Precision / Recall / F1** & **Classification Accuracy**
//!    - **2D Position RMSE (m)**, **Range RMSE (m)**, **2D Velocity Vector RMSE (m/s)**
//! 3. Apples-to-apples multi-producer contention comparison against a shared
//!    `Arc<Mutex<VecDeque>>` baseline running the **exact same 2D CA-CFAR + multi-cell
//!    trilateration + MultiTargetEkf** workload.
//! 4. Communication-plane isolation sweep (`1x, 5x, 10x, 25x` sensing spikes) and
//!    sustained RSS / P99 stability stress test.

#![forbid(unsafe_code)]

use clap::Parser;
use cleave_sdf::{CleaveConfig, CleavePipeline, DspConfig, IngressSplitter};
use crossbeam_channel::bounded;
use glint_proto::{
    init_clock, now_ns, read_pod, CirEcho, Complex32, DelayDopplerMap, GroundTruthFrame,
    GroundTruthLabel, RadioFrame, SpatialAlert, StageTimestamps, TargetClass, TraceFileHeader,
    MAX_TARGETS_PER_CPI, NUM_DOPPLER_BINS, NUM_RANGE_BINS, TRACE_MAGIC, TRACE_VERSION,
};
use hdrhistogram::Histogram;
use num_complex::Complex;
use rustfft::FftPlanner;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufReader, Read};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use weft_sdf::{
    build_inference_engine, CaCfar2DEngine, ChannelAlertSink, FusedTarget, MultiCellCorrelator,
    MultiTargetEkf, RawDetection, SensingInferenceEngine, TrackEstimate, WeftConfig, WeftEngine,
    MAX_TRACKS,
};

#[derive(Parser, Debug)]
#[command(
    name = "glint-bench",
    about = "GlintSDF v1.0.0 — Multi-Cell 6G ISAC Sensing Data Function Evaluation Harness"
)]
struct Args {
    /// Comma-separated cell counts to sweep (e.g. "1,2,4,8").
    #[arg(long, default_value = "1,2,4")]
    cells: String,

    /// Number of CPIs per cell when running built-in synthetic mode.
    #[arg(long, default_value_t = 120)]
    cpis: usize,

    /// Communication frames interleaved per sensing echo.
    #[arg(long, default_value_t = 4)]
    comm_per_sensing: usize,

    /// Optional binary CIR trace file (`v1` or `v2`) from `sionna_rt_gen/generate_isac_scene.py`.
    #[arg(long)]
    trace: Option<PathBuf>,

    /// Optional 16x16 micro-Doppler ONNX model path for `OrtInferenceEngine`.
    #[arg(long)]
    onnx_model: Option<PathBuf>,

    /// Pin DSP and inference worker threads to physical CPU cores.
    #[arg(long, default_value_t = false)]
    pin_cores: bool,

    /// Run communication-plane isolation sweep under escalating sensing bursts (1x, 5x, 10x, 25x).
    #[arg(long, default_value_t = false)]
    comm_spike_sweep: bool,

    /// Token-bucket spin-pacing interval per slow-time OFDM symbol in microseconds (0 = max rate).
    #[arg(long, default_value_t = 35)]
    pace_us: u64,

    /// Run sustained multi-cell RSS & P99 stability stress test for N seconds (0 = disabled).
    #[arg(long, default_value_t = 0)]
    stress_secs: u64,

    /// Number of cells for the sustained stability stress test.
    #[arg(long, default_value_t = 4)]
    stress_cells: usize,

    /// Skip the MutexBaseline run (useful for fast SNR/model sweeps).
    #[arg(long, default_value_t = false)]
    skip_mutex: bool,

    /// Optional path to write JSON benchmark report for figure plotting.
    #[arg(long)]
    json_out: Option<PathBuf>,

    /// Optional path to write JSON communication-isolation sweep report.
    #[arg(long)]
    comm_json_out: Option<PathBuf>,

    /// Optional path to write JSON sustained stability time-series report.
    #[arg(long)]
    stress_json_out: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
struct StabilitySample {
    system: String,
    elapsed_s: u64,
    rss_mb: f64,
    alerts_in_window: u64,
    p50_us: f64,
    p99_us: f64,
}

fn current_rss_mb() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/statm") {
        if let Some(rss_pages) = s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()) {
            return (rss_pages as f64 * 4096.0) / (1024.0 * 1024.0);
        }
    }
    0.0
}

/// Cooperative high-precision pacer avoiding both OS `nanosleep` wake jitter and
/// 100%-CPU busy-spin starvation of DSP/inference worker threads on constrained vCPUs.
#[inline]
fn spin_wait_until(target_ns: u64) {
    loop {
        let now = now_ns();
        if now >= target_ns {
            break;
        }
        let rem = target_ns - now;
        if rem > 300_000 {
            thread::sleep(Duration::from_micros(100));
        } else if rem > 5_000 {
            thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct LatencyStatsUs {
    p50_us: f64,
    p99_us: f64,
    p999_us: f64,
    mean_us: f64,
}

impl LatencyStatsUs {
    fn from_hist(h: &Histogram<u64>) -> Self {
        if h.is_empty() {
            return Self {
                p50_us: 0.0,
                p99_us: 0.0,
                p999_us: 0.0,
                mean_us: 0.0,
            };
        }
        Self {
            p50_us: h.value_at_quantile(0.50) as f64 / 1_000.0,
            p99_us: h.value_at_quantile(0.99) as f64 / 1_000.0,
            p999_us: h.value_at_quantile(0.999) as f64 / 1_000.0,
            mean_us: h.mean() / 1_000.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
struct TrackingKpis {
    precision: f64,
    recall: f64,
    f1: f64,
    class_accuracy: f64,
    ospa_m: f64,
    mota: f64,
    motp_m: f64,
    id_switches: u64,
    pos_rmse_m: f64,
    range_rmse_m: f64,
    vel_rmse_mps: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BenchmarkResult {
    system: String,
    inference_backend: String,
    num_cells: usize,
    cpis_per_cell: usize,
    comm_frames_sent: u64,
    comm_frames_dropped: u64,
    sensing_echoes_sent: u64,
    sensing_dropped_oldest: u64,
    alerts_emitted: u64,
    e2e: LatencyStatsUs,
    stage_cleave: LatencyStatsUs,
    stage_weft: LatencyStatsUs,
    stage_emit: LatencyStatsUs,
    precision: f64,
    recall: f64,
    f1: f64,
    class_accuracy: f64,
    ospa_m: f64,
    mota: f64,
    motp_m: f64,
    id_switches: u64,
    pos_rmse_m: f64,
    range_rmse_m: f64,
    vel_rmse_mps: f64,
}

#[derive(Debug, Clone, Serialize)]
struct CommIsolationPoint {
    system: String,
    sensing_burst_ratio: usize,
    comm_frames: u64,
    comm_dropped: u64,
    sensing_dropped_oldest: u64,
    comm_latency: LatencyStatsUs,
}

struct TraceDataset {
    header: TraceFileHeader,
    /// `echoes[cpi_idx][cell_idx][sym_idx]`
    echoes: Vec<Vec<Vec<CirEcho>>>,
    /// Multi-target ground-truth frames (supports both v1 and v2 binary traces).
    frames: Vec<GroundTruthFrame>,
}

fn load_trace_file(path: &Path) -> std::io::Result<TraceDataset> {
    let f = File::open(path)?;
    let mut r = BufReader::new(f);

    let mut hdr_buf = [0u8; size_of::<TraceFileHeader>()];
    r.read_exact(&mut hdr_buf)?;
    let header: TraceFileHeader = read_pod(&hdr_buf)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad header"))?;
    if header.magic != TRACE_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid GLINTSDF trace magic",
        ));
    }

    let num_cpis = header.num_cpis as usize;
    let num_cells = header.num_cells as usize;
    let num_syms = header.num_doppler_bins as usize;

    let mut echoes = Vec::with_capacity(num_cpis);
    let mut frames = Vec::with_capacity(num_cpis);
    let mut tap_bytes = [0u8; size_of::<Complex32>() * NUM_RANGE_BINS];

    for cpi in 0..num_cpis {
        let gt_frame = if header.version >= TRACE_VERSION {
            let mut buf = [0u8; size_of::<GroundTruthFrame>()];
            r.read_exact(&mut buf)?;
            read_pod::<GroundTruthFrame>(&buf).unwrap()
        } else {
            let mut lbl_bytes = [0u8; size_of::<GroundTruthLabel>()];
            r.read_exact(&mut lbl_bytes)?;
            let mut lbl = read_pod::<GroundTruthLabel>(&lbl_bytes).unwrap();
            let mut f = GroundTruthFrame {
                cpi_idx: cpi as u32,
                num_targets: 0,
                targets: [GroundTruthLabel::default(); MAX_TARGETS_PER_CPI],
            };
            if TargetClass::from_u8(lbl.target_class) != TargetClass::Clutter {
                lbl.target_id = 1;
                f.num_targets = 1;
                f.targets[0] = lbl;
            }
            f
        };
        frames.push(gt_frame);

        let mut cpi_cells = Vec::with_capacity(num_cells);
        for cell in 0..num_cells {
            let mut syms = Vec::with_capacity(num_syms);
            for sym in 0..num_syms {
                r.read_exact(&mut tap_bytes)?;
                let mut taps = [Complex32::default(); NUM_RANGE_BINS];
                for (i, chunk) in tap_bytes
                    .as_chunks::<{ size_of::<Complex32>() }>()
                    .0
                    .iter()
                    .enumerate()
                {
                    taps[i] = read_pod::<Complex32>(chunk).unwrap();
                }
                syms.push(CirEcho {
                    cell_id: cell as u16,
                    symbol_idx: sym as u16,
                    frame_seq: (cpi * num_syms + sym) as u32,
                    carrier_freq_ghz: header.carrier_freq_ghz,
                    bandwidth_mhz: header.bandwidth_mhz,
                    t_rf_ingress_ns: 0,
                    is_freq_domain: 0,
                    _pad: [0; 3],
                    aoa_hint_deg: 0.0,
                    taps,
                    pilot_ref: [Complex32::new(1.0, 0.0); NUM_RANGE_BINS],
                });
            }
            cpi_cells.push(syms);
        }
        echoes.push(cpi_cells);
    }

    Ok(TraceDataset {
        header,
        echoes,
        frames,
    })
}

fn synthesize_dataset(num_cells: usize, num_cpis: usize) -> TraceDataset {
    let header = TraceFileHeader {
        version: TRACE_VERSION,
        num_cells: num_cells as u32,
        num_cpis: num_cpis as u32,
        ..TraceFileHeader::default()
    };

    let gnbs = weft_sdf::default_urban_gnb_layout(num_cells);
    let range_res = 299_792_458.0 / (2.0 * header.bandwidth_mhz * 1e6);
    let lam = 299_792_458.0 / (header.carrier_freq_ghz * 1e9);
    let t_sym = header.symbol_duration_us * 1e-6;

    let mut echoes = Vec::with_capacity(num_cpis);
    let mut frames = Vec::with_capacity(num_cpis);

    for cpi in 0..num_cpis {
        let mut gt = GroundTruthFrame {
            cpi_idx: cpi as u32,
            num_targets: 0,
            targets: [GroundTruthLabel::default(); MAX_TARGETS_PER_CPI],
        };
        if (cpi % 40) < 37 {
            let t = (cpi % 40) as f32 * 0.05;
            // 2 simultaneous targets: Pedestrian + Vehicle
            let t1_x = 5.0 + 1.8 * t;
            let t1_y = 6.5 + 1.1 * t;
            let t2_x = 16.0 - 4.2 * t;
            let t2_y = 13.5 - 1.5 * t;
            gt.num_targets = 2;
            gt.targets[0] = GroundTruthLabel {
                target_id: 1,
                target_class: TargetClass::Pedestrian as u8,
                _pad: [0; 3],
                pos_x_m: t1_x,
                pos_y_m: t1_y,
                vel_x_mps: 1.8,
                vel_y_mps: 1.1,
                range_from_origin_m: t1_x.hypot(t1_y),
                radial_velocity_mps: (t1_x * 1.8 + t1_y * 1.1) / t1_x.hypot(t1_y).max(1e-3),
            };
            gt.targets[1] = GroundTruthLabel {
                target_id: 2,
                target_class: TargetClass::Vehicle as u8,
                _pad: [0; 3],
                pos_x_m: t2_x,
                pos_y_m: t2_y,
                vel_x_mps: -4.2,
                vel_y_mps: -1.5,
                range_from_origin_m: t2_x.hypot(t2_y),
                radial_velocity_mps: (t2_x * -4.2 + t2_y * -1.5) / t2_x.hypot(t2_y).max(1e-3),
            };
        }
        frames.push(gt);

        let mut cpi_cells = Vec::with_capacity(num_cells);
        for (cell, &g) in gnbs.iter().enumerate().take(num_cells) {
            let mut syms = Vec::with_capacity(NUM_DOPPLER_BINS);
            for sym in 0..NUM_DOPPLER_BINS {
                let mut taps = [Complex32::default(); NUM_RANGE_BINS];
                taps[6] = Complex32::new(0.8, 0.2);
                taps[12] = Complex32::new(-0.5, 0.4);
                for (r, tap) in taps.iter_mut().enumerate() {
                    let seed =
                        ((cpi * 997 + cell * 131 + sym * 37 + r * 17) % 1000) as f32 / 1000.0;
                    tap.re += (seed - 0.5) * 0.03;
                    tap.im += (0.5 - seed) * 0.03;
                }
                for tgt in gt.active_targets() {
                    let dx = tgt.pos_x_m - g.x_m;
                    let dy = tgt.pos_y_m - g.y_m;
                    let r_m = dx.hypot(dy);
                    let r_bin = (r_m / range_res).round() as usize;
                    if (2..NUM_RANGE_BINS - 2).contains(&r_bin) {
                        let v_rad = (dx * tgt.vel_x_mps + dy * tgt.vel_y_mps) / r_m.max(1e-3);
                        let fd = 2.0 * v_rad / lam;
                        let phase = 2.0 * PI * fd * (sym as f32) * t_sym;
                        let amp = (10.0 / r_m.max(2.5)).powi(2) * 1.1;
                        taps[r_bin].re += amp * phase.cos();
                        taps[r_bin].im += amp * phase.sin();
                    }
                }
                syms.push(CirEcho {
                    cell_id: cell as u16,
                    symbol_idx: sym as u16,
                    frame_seq: (cpi * NUM_DOPPLER_BINS + sym) as u32,
                    carrier_freq_ghz: header.carrier_freq_ghz,
                    bandwidth_mhz: header.bandwidth_mhz,
                    t_rf_ingress_ns: 0,
                    is_freq_domain: 0,
                    _pad: [0; 3],
                    aoa_hint_deg: 0.0,
                    taps,
                    pilot_ref: [Complex32::new(1.0, 0.0); NUM_RANGE_BINS],
                });
            }
            cpi_cells.push(syms);
        }
        echoes.push(cpi_cells);
    }

    TraceDataset {
        header,
        echoes,
        frames,
    }
}

/// Optimal minimum-cost bipartite matching (exact Hungarian algorithm) on small
/// per-CPI target vs alert distance matrices.
fn hungarian_min_match(cost: &[Vec<f64>], gate: f64) -> Vec<(usize, usize, f64)> {
    let n_rows = cost.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = cost[0].len();
    if n_cols == 0 {
        return Vec::new();
    }

    // Pad to square matrix of size N = max(n_rows, n_cols) with dummy cost = gate.
    let n = n_rows.max(n_cols);
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let c_ij = if i0 <= n_rows && j <= n_cols {
                        cost[i0 - 1][j - 1].min(gate + 1e3)
                    } else {
                        gate + 1e3
                    };
                    let cur = c_ij - u[i0] - v[j];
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
            for j in 0..=n {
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

    let mut matches = Vec::new();
    for (j, &pj) in p.iter().enumerate().take(n_cols + 1).skip(1) {
        if pj >= 1 && pj <= n_rows {
            let r = pj - 1;
            let c = j - 1;
            if cost[r][c] <= gate {
                matches.push((r, c, cost[r][c]));
            }
        }
    }
    matches
}

/// Evaluates rigorous multi-target tracking KPIs: OSPA (c=4.0m, p=1), MOTA, MOTP,
/// ID switches, Hungarian Precision/Recall/F1, Classification Accuracy, and 2D Pos/Range/Vel RMSE.
fn evaluate_multi_target_kpis(
    alerts: &[SpatialAlert],
    frames: &[GroundTruthFrame],
    cpi_end_ns: &[u64],
) -> TrackingKpis {
    const OSPA_CUTOFF_M: f64 = 4.0;
    let num_cpis = frames.len();
    if num_cpis == 0 {
        return TrackingKpis::default();
    }

    // Map each alert back to its exact CPI epoch via its immutable `t_rf_ingress_ns`.
    let mut alerts_by_cpi: Vec<Vec<&SpatialAlert>> = vec![Vec::new(); num_cpis];
    for a in alerts {
        let t_in = a.timestamps.t_rf_ingress_ns;
        let idx = cpi_end_ns.partition_point(|&end_t| end_t < t_in);
        let cpi_idx = idx.min(num_cpis - 1);
        alerts_by_cpi[cpi_idx].push(a);
    }

    let mut total_tp = 0u64;
    let mut total_fp = 0u64;
    let mut total_fn = 0u64;
    let mut total_gt = 0u64;
    let mut total_cls_correct = 0u64;
    let mut id_switches = 0u64;
    let mut last_tid_for_gt: HashMap<u32, u32> = HashMap::new();

    let mut ospa_sum = 0.0f64;
    let mut motp_dist_sum = 0.0f64;
    let mut pos_sq_err = 0.0f64;
    let mut range_sq_err = 0.0f64;
    let mut vel_sq_err = 0.0f64;

    for cpi in 0..num_cpis {
        let gts = frames[cpi].active_targets();
        let preds = &alerts_by_cpi[cpi];
        let m = gts.len();
        let n = preds.len();
        total_gt += m as u64;

        if m == 0 && n == 0 {
            continue;
        }
        if m == 0 {
            total_fp += n as u64;
            ospa_sum += OSPA_CUTOFF_M;
            continue;
        }
        if n == 0 {
            total_fn += m as u64;
            ospa_sum += OSPA_CUTOFF_M;
            continue;
        }

        let mut cost = vec![vec![0.0f64; n]; m];
        for (i, g) in gts.iter().enumerate() {
            for (j, p) in preds.iter().enumerate() {
                cost[i][j] = ((p.pos_x_m - g.pos_x_m) as f64).hypot((p.pos_y_m - g.pos_y_m) as f64);
            }
        }

        let matches = hungarian_min_match(&cost, OSPA_CUTOFF_M);
        let matched = matches.len();
        total_tp += matched as u64;
        total_fp += (n - matched) as u64;
        total_fn += (m - matched) as u64;

        let mut matched_dist_sum = 0.0f64;
        for &(gi, pj, dist) in &matches {
            let g = &gts[gi];
            let p = preds[pj];
            matched_dist_sum += dist.min(OSPA_CUTOFF_M);
            motp_dist_sum += dist;
            pos_sq_err += dist * dist;

            let dr = (p.range_m - g.range_from_origin_m) as f64;
            range_sq_err += dr * dr;

            let dvx = (p.vel_x_mps - g.vel_x_mps) as f64;
            let dvy = (p.vel_y_mps - g.vel_y_mps) as f64;
            vel_sq_err += dvx * dvx + dvy * dvy;

            if p.target_class == g.target_class {
                total_cls_correct += 1;
            }
            if let Some(&prev_tid) = last_tid_for_gt.get(&g.target_id) {
                if prev_tid != p.track_id {
                    id_switches += 1;
                }
            }
            last_tid_for_gt.insert(g.target_id, p.track_id);
        }

        // Exact OSPA (p=1, cutoff=c): unmatched cardinality & out-of-gate pairs penalized by c.
        let card_max = m.max(n) as f64;
        let unmatched_pen = ((m.max(n) - matched) as f64) * OSPA_CUTOFF_M;
        ospa_sum += (matched_dist_sum + unmatched_pen) / card_max;
    }

    let precision = total_tp as f64 / (total_tp + total_fp).max(1) as f64;
    let recall = total_tp as f64 / (total_tp + total_fn).max(1) as f64;
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let class_accuracy = total_cls_correct as f64 / total_tp.max(1) as f64;
    let mota = 1.0 - (total_fn + total_fp + id_switches) as f64 / total_gt.max(1) as f64;
    let tp_f = total_tp.max(1) as f64;

    TrackingKpis {
        precision,
        recall,
        f1,
        class_accuracy,
        ospa_m: ospa_sum / num_cpis as f64,
        mota,
        motp_m: if total_tp > 0 { motp_dist_sum / tp_f } else { 0.0 },
        id_switches,
        pos_rmse_m: if total_tp > 0 { (pos_sq_err / tp_f).sqrt() } else { 0.0 },
        range_rmse_m: if total_tp > 0 { (range_sq_err / tp_f).sqrt() } else { 0.0 },
        vel_rmse_mps: if total_tp > 0 { (vel_sq_err / tp_f).sqrt() } else { 0.0 },
    }
}

fn run_glintsdf_bench(
    dataset: &TraceDataset,
    num_cells: usize,
    comm_per_sensing: usize,
    pace_us: u64,
    onnx_model: Option<&Path>,
    pin_cores: bool,
) -> BenchmarkResult {
    let dsp_cfg = DspConfig {
        carrier_freq_ghz: dataset.header.carrier_freq_ghz,
        bandwidth_mhz: dataset.header.bandwidth_mhz,
        symbol_duration_us: dataset.header.symbol_duration_us,
        clutter_ema_alpha: 0.25,
        input_is_delay_domain: true,
    };

    let cleave_cfg = CleaveConfig {
        num_cells,
        comm_ring_capacity: 2048,
        sensing_queue_capacity: 512,
        output_map_capacity: 256,
        dsp: dsp_cfg,
        pin_cores,
    };

    let (cleave, mut cell_handles) = CleavePipeline::spawn(cleave_cfg);
    let (alert_tx, alert_rx) = bounded::<SpatialAlert>(8192);

    let mut weft_cfg = WeftConfig::for_cells(num_cells);
    if pin_cores {
        weft_cfg.pin_core_idx = Some(num_cells);
    }

    let infer_engine = build_inference_engine(onnx_model);
    let backend_name = infer_engine.backend_name().to_string();
    let weft = WeftEngine::spawn(
        weft_cfg,
        cleave.map_rx.clone(),
        infer_engine,
        Box::new(ChannelAlertSink::new(alert_tx)),
    );

    let stop_comm = Arc::new(AtomicBool::new(false));
    let mut comm_drainers = Vec::with_capacity(num_cells);
    let mut cell_metrics = Vec::with_capacity(num_cells);
    let mut splitters = Vec::with_capacity(num_cells);

    for h in cell_handles.drain(..) {
        let mut comm_rx = h.comm_rx;
        let stop = Arc::clone(&stop_comm);
        comm_drainers.push(thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let mut drained = false;
                while comm_rx.pop().is_ok() {
                    drained = true;
                }
                if !drained {
                    thread::sleep(Duration::from_micros(100));
                }
            }
            while comm_rx.pop().is_ok() {}
        }));
        splitters.push(h.splitter);
        cell_metrics.push(h.metrics);
    }

    // PTP-synchronized per-symbol ingress dispatcher (models O-RAN Fronthaul symbol clock)
    // feeding all `num_cells` per-cell lock-free rtrb splitters without vCPU starvation.
    let num_cpis = dataset.echoes.len();
    let mut cpi_end_ns = vec![0u64; num_cpis];
    let payload = [0xABu8; 64];
    let mut comm_sent = 0u64;
    let mut sensing_sent = 0u64;
    let pace_ns = pace_us * 1_000;
    let start_t0 = now_ns();
    let mut step = 0u64;

    for (cpi, cpi_echoes) in dataset.echoes.iter().enumerate() {
        for sym in 0..NUM_DOPPLER_BINS {
            if pace_ns > 0 {
                step += 1;
                spin_wait_until(start_t0 + step * pace_ns);
            }
            for (cell, splitter) in splitters.iter_mut().enumerate() {
                let src_cell = cell % cpi_echoes.len();
                let echo = &cpi_echoes[src_cell][sym];
                for k in 0..comm_per_sensing {
                    splitter.ingest(RadioFrame::new_comm(
                        cell as u16,
                        (cpi * NUM_DOPPLER_BINS + sym + k) as u32,
                        now_ns(),
                        &payload,
                    ));
                    comm_sent += 1;
                }
                let t_in = now_ns();
                splitter.ingest(RadioFrame::new_sensing(
                    cell as u16,
                    echo.frame_seq,
                    echo.symbol_idx,
                    t_in,
                    echo.carrier_freq_ghz,
                    echo.bandwidth_mhz,
                    echo.taps,
                ));
                sensing_sent += 1;
                if sym + 1 == NUM_DOPPLER_BINS && t_in > cpi_end_ns[cpi] {
                    cpi_end_ns[cpi] = t_in;
                }
            }
        }
    }

    thread::sleep(Duration::from_millis(80));

    let mut alerts = Vec::new();
    while let Ok(a) = alert_rx.try_recv() {
        alerts.push(a);
    }

    stop_comm.store(true, Ordering::Relaxed);
    for d in comm_drainers {
        let _ = d.join();
    }

    let mut comm_dropped = 0u64;
    let mut sensing_dropped_oldest = 0u64;
    for m in &cell_metrics {
        let s = m.snapshot();
        comm_dropped += s.comm_dropped;
        sensing_dropped_oldest += s.sensing_dropped_oldest;
    }

    cleave.shutdown();
    weft.shutdown();

    let mut h_e2e = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut h_cleave = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut h_weft = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut h_emit = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();

    for a in &alerts {
        let _ = h_e2e.record(a.timestamps.e2e_latency_ns().max(1));
        let _ = h_cleave.record(a.timestamps.cleave_latency_ns().max(1));
        let _ = h_weft.record(a.timestamps.weft_latency_ns().max(1));
        let _ = h_emit.record(a.timestamps.emit_latency_ns().max(1));
    }

    let kpis = evaluate_multi_target_kpis(&alerts, &dataset.frames, &cpi_end_ns);

    let sys_label = if backend_name.contains("ort") {
        "GlintSDF (lock-free+ORT)".to_string()
    } else {
        "GlintSDF (lock-free+CFAR)".to_string()
    };

    BenchmarkResult {
        system: sys_label,
        inference_backend: backend_name,
        num_cells,
        cpis_per_cell: num_cpis,
        comm_frames_sent: comm_sent,
        comm_frames_dropped: comm_dropped,
        sensing_echoes_sent: sensing_sent,
        sensing_dropped_oldest,
        alerts_emitted: alerts.len() as u64,
        e2e: LatencyStatsUs::from_hist(&h_e2e),
        stage_cleave: LatencyStatsUs::from_hist(&h_cleave),
        stage_weft: LatencyStatsUs::from_hist(&h_weft),
        stage_emit: LatencyStatsUs::from_hist(&h_emit),
        precision: kpis.precision,
        recall: kpis.recall,
        f1: kpis.f1,
        class_accuracy: kpis.class_accuracy,
        ospa_m: kpis.ospa_m,
        mota: kpis.mota,
        motp_m: kpis.motp_m,
        id_switches: kpis.id_switches,
        pos_rmse_m: kpis.pos_rmse_m,
        range_rmse_m: kpis.range_rmse_m,
        vel_rmse_mps: kpis.vel_rmse_mps,
    }
}

/// Apples-to-apples `Arc<Mutex<VecDeque>>` baseline running the exact same
/// 2D CA-CFAR + MultiCellCorrelator + MultiTargetEkf workload with shared locking
/// and per-CPI heap allocations.
fn run_mutex_baseline(
    dataset: &TraceDataset,
    num_cells: usize,
    comm_per_sensing: usize,
    pace_us: u64,
) -> BenchmarkResult {
    let queue: Arc<Mutex<VecDeque<RadioFrame>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(2048)));
    let done = Arc::new(AtomicBool::new(false));
    let alerts_out: Arc<Mutex<Vec<SpatialAlert>>> = Arc::new(Mutex::new(Vec::new()));

    let q_worker = Arc::clone(&queue);
    let done_worker = Arc::clone(&done);
    let alerts_worker = Arc::clone(&alerts_out);

    let fc_ghz = dataset.header.carrier_freq_ghz;
    let bw_mhz = dataset.header.bandwidth_mhz;
    let t_sym_us = dataset.header.symbol_duration_us;
    let range_res = 299_792_458.0 / (2.0 * bw_mhz * 1e6);
    let vel_res = (299_792_458.0 / (fc_ghz * 1e9))
        / (2.0 * NUM_DOPPLER_BINS as f32 * t_sym_us * 1e-6);

    let worker = thread::spawn(move || {
        let mut per_cell_cpi: Vec<Vec<[Complex32; NUM_RANGE_BINS]>> =
            vec![Vec::with_capacity(NUM_DOPPLER_BINS); num_cells];
        let mut engine = CaCfar2DEngine::default();
        let mut correlator = MultiCellCorrelator::new(
            weft_sdf::default_urban_gnb_layout(num_cells),
            200_000_000,
            num_cells.clamp(1, 4),
        );
        let mut tracker = MultiTargetEkf::with_config(Default::default());
        let mut det_buf = [RawDetection::default(); MAX_TARGETS_PER_CPI];
        let mut fused_buf = [FusedTarget::default(); MAX_TARGETS_PER_CPI];
        let mut track_buf = [TrackEstimate::default(); MAX_TRACKS];
        let mut alert_id = 1u64;

        let hann: Vec<f32> = (0..NUM_DOPPLER_BINS)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / (NUM_DOPPLER_BINS - 1) as f32).cos()))
            .collect();

        loop {
            let maybe_frame = {
                let mut guard = q_worker.lock().unwrap();
                guard.pop_front()
            };
            match maybe_frame {
                Some(frame) => {
                    if frame.frame_kind() == Some(glint_proto::FrameKind::SensingEcho) {
                        let cid = (frame.cell_id as usize) % num_cells;
                        per_cell_cpi[cid].push(frame.cir_taps);
                        if per_cell_cpi[cid].len() == NUM_DOPPLER_BINS {
                            let mut planner = FftPlanner::<f32>::new();
                            let fft = planner.plan_fft_forward(NUM_DOPPLER_BINS);
                            let mut map = DelayDopplerMap {
                                cell_id: cid as u16,
                                frame_seq: frame.frame_seq,
                                range_resolution_m: range_res,
                                velocity_resolution_mps: vel_res,
                                ..DelayDopplerMap::default()
                            };
                            let half = NUM_DOPPLER_BINS / 2;

                            for r in 0..NUM_RANGE_BINS {
                                let mean_re = per_cell_cpi[cid].iter().map(|row| row[r].re).sum::<f32>()
                                    / NUM_DOPPLER_BINS as f32;
                                let mean_im = per_cell_cpi[cid].iter().map(|row| row[r].im).sum::<f32>()
                                    / NUM_DOPPLER_BINS as f32;
                                let mut col: Vec<Complex<f32>> = per_cell_cpi[cid]
                                    .iter()
                                    .enumerate()
                                    .map(|(d, row)| {
                                        Complex::new(
                                            (row[r].re - mean_re) * hann[d],
                                            (row[r].im - mean_im) * hann[d],
                                        )
                                    })
                                    .collect();
                                fft.process(&mut col);
                                for d in 0..NUM_DOPPLER_BINS {
                                    let p = (col[d] / NUM_DOPPLER_BINS as f32)
                                        .norm_sqr()
                                        .max(1e-12);
                                    map.power_db[(d + half) % NUM_DOPPLER_BINS][r] =
                                        10.0 * p.log10();
                                }
                            }
                            let t_cleave = now_ns();
                            map.timestamps = StageTimestamps {
                                t_rf_ingress_ns: frame.t_rf_ingress_ns,
                                t_cleave_done_ns: t_cleave,
                                ..Default::default()
                            };
                            per_cell_cpi[cid].clear();

                            let n_det = engine.infer_multi(&map, &mut det_buf);
                            let cpi_epoch = map.frame_seq / (NUM_DOPPLER_BINS as u32);
                            if let Some(n_fused) = correlator.push_multi(
                                cid as u16,
                                cpi_epoch,
                                &det_buf[..n_det],
                                map.timestamps,
                                &mut fused_buf,
                            ) {
                                let t_infer = now_ns();
                                let n_tracks = tracker.update_epoch(
                                    cpi_epoch,
                                    &fused_buf[..n_fused],
                                    t_infer,
                                    &mut track_buf,
                                );
                                let mut out_guard = alerts_worker.lock().unwrap();
                                for est in &track_buf[..n_tracks] {
                                    if est.track_confirmed == 0 {
                                        continue;
                                    }
                                    let mut ts = est.timestamps;
                                    if ts.t_rf_ingress_ns == 0 {
                                        ts = map.timestamps;
                                    }
                                    ts.t_weft_infer_done_ns = t_infer;
                                    ts.t_alert_emit_ns = now_ns();
                                    out_guard.push(SpatialAlert {
                                        alert_id,
                                        track_id: est.track_id,
                                        contributing_cells_mask: est.contributing_cells_mask,
                                        target_class: est.target_class as u8,
                                        track_confirmed: est.track_confirmed,
                                        _pad: [0; 2],
                                        confidence: est.confidence,
                                        range_m: est.range_m,
                                        pos_x_m: est.pos_x_m,
                                        pos_y_m: est.pos_y_m,
                                        vel_x_mps: est.vel_x_mps,
                                        vel_y_mps: est.vel_y_mps,
                                        speed_mps: est.speed_mps,
                                        aoa_deg: est.aoa_deg,
                                        pos_std_m: est.pos_std_m,
                                        timestamps: ts,
                                    });
                                    alert_id += 1;
                                }
                            }
                        }
                    }
                }
                None => {
                    if done_worker.load(Ordering::Acquire) {
                        break;
                    }
                    thread::yield_now();
                }
            }
        }
    });

    let num_cpis = dataset.echoes.len();
    let mut cpi_end_ns = vec![0u64; num_cpis];
    let payload = [0xABu8; 64];
    let mut comm_sent = 0u64;
    let mut sensing_sent = 0u64;
    let pace_ns = pace_us * 1_000;
    let start_t0 = now_ns();
    let mut step = 0u64;

    for (cpi, cpi_echoes) in dataset.echoes.iter().enumerate() {
        for sym in 0..NUM_DOPPLER_BINS {
            if pace_ns > 0 {
                step += 1;
                spin_wait_until(start_t0 + step * pace_ns);
            }
            for cell in 0..num_cells {
                let src_cell = cell % cpi_echoes.len();
                let echo = &cpi_echoes[src_cell][sym];
                let t_in = {
                    let mut guard = queue.lock().unwrap();
                    for k in 0..comm_per_sensing {
                        guard.push_back(RadioFrame::new_comm(
                            cell as u16,
                            (cpi * NUM_DOPPLER_BINS + sym + k) as u32,
                            now_ns(),
                            &payload,
                        ));
                        comm_sent += 1;
                    }
                    let t_now = now_ns();
                    guard.push_back(RadioFrame::new_sensing(
                        cell as u16,
                        echo.frame_seq,
                        echo.symbol_idx,
                        t_now,
                        echo.carrier_freq_ghz,
                        echo.bandwidth_mhz,
                        echo.taps,
                    ));
                    sensing_sent += 1;
                    t_now
                };
                if sym + 1 == NUM_DOPPLER_BINS && t_in > cpi_end_ns[cpi] {
                    cpi_end_ns[cpi] = t_in;
                }
            }
        }
    }

    done.store(true, Ordering::Release);
    let _ = worker.join();

    let alerts = alerts_out.lock().unwrap().clone();
    let mut h_e2e = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut h_cleave = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut h_weft = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut h_emit = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();

    for a in &alerts {
        let _ = h_e2e.record(a.timestamps.e2e_latency_ns().max(1));
        let _ = h_cleave.record(a.timestamps.cleave_latency_ns().max(1));
        let _ = h_weft.record(a.timestamps.weft_latency_ns().max(1));
        let _ = h_emit.record(a.timestamps.emit_latency_ns().max(1));
    }

    let kpis = evaluate_multi_target_kpis(&alerts, &dataset.frames, &cpi_end_ns);

    BenchmarkResult {
        system: "MutexBaseline (locked+alloc)".to_string(),
        inference_backend: "ca-cfar-2d-sat-cpu".to_string(),
        num_cells,
        cpis_per_cell: num_cpis,
        comm_frames_sent: comm_sent,
        comm_frames_dropped: 0,
        sensing_echoes_sent: sensing_sent,
        sensing_dropped_oldest: 0,
        alerts_emitted: alerts.len() as u64,
        e2e: LatencyStatsUs::from_hist(&h_e2e),
        stage_cleave: LatencyStatsUs::from_hist(&h_cleave),
        stage_weft: LatencyStatsUs::from_hist(&h_weft),
        stage_emit: LatencyStatsUs::from_hist(&h_emit),
        precision: kpis.precision,
        recall: kpis.recall,
        f1: kpis.f1,
        class_accuracy: kpis.class_accuracy,
        ospa_m: kpis.ospa_m,
        mota: kpis.mota,
        motp_m: kpis.motp_m,
        id_switches: kpis.id_switches,
        pos_rmse_m: kpis.pos_rmse_m,
        range_rmse_m: kpis.range_rmse_m,
        vel_rmse_mps: kpis.vel_rmse_mps,
    }
}

/// Sweeps sensing burst ratios (`1x, 5x, 10x, 25x`) per comm frame with spin-paced arrivals.
fn run_comm_isolation_sweep() -> Vec<CommIsolationPoint> {
    let ratios = [1usize, 5, 10, 25];
    let comm_count = 1_500usize;
    let dummy_taps = [Complex32::new(0.25, -0.15); NUM_RANGE_BINS];
    let mut results = Vec::new();

    for &ratio in &ratios {
        // 1. GlintSDF (lock-free rtrb comm fast-path + drop-oldest sensing path)
        let (mut splitter, mut outputs) = IngressSplitter::new(2048, 32);
        let comm_consumer = thread::spawn(move || {
            let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
            let mut rx_count = 0usize;
            while rx_count < comm_count {
                if let Ok(frame) = outputs.comm_rx.pop() {
                    let lat = now_ns().saturating_sub(frame.t_rf_ingress_ns).max(1);
                    let _ = hist.record(lat);
                    rx_count += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
            hist
        });

        let t0 = now_ns();
        for seq in 0..comm_count as u32 {
            spin_wait_until(t0 + (seq as u64) * 20_000);
            for b in 0..ratio as u32 {
                splitter.ingest(RadioFrame::new_sensing(
                    0,
                    seq * ratio as u32 + b,
                    b as u16,
                    now_ns(),
                    28.0,
                    400.0,
                    dummy_taps,
                ));
            }
            splitter.ingest(RadioFrame::new_comm(0, seq, now_ns(), b"6g-urllc-pdu"));
        }

        let hist = comm_consumer.join().unwrap();
        let snap = splitter.metrics().snapshot();
        results.push(CommIsolationPoint {
            system: "GlintSDF (rtrb+drop-oldest)".to_string(),
            sensing_burst_ratio: ratio,
            comm_frames: snap.comm_forwarded,
            comm_dropped: snap.comm_dropped,
            sensing_dropped_oldest: snap.sensing_dropped_oldest,
            comm_latency: LatencyStatsUs::from_hist(&hist),
        });

        // 2. Shared Mutex Queue (head-of-line blocking under sensing bursts)
        let q: Arc<Mutex<VecDeque<RadioFrame>>> =
            Arc::new(Mutex::new(VecDeque::with_capacity(2048)));
        let q_c = Arc::clone(&q);
        let done = Arc::new(AtomicBool::new(false));
        let done_c = Arc::clone(&done);

        let mutex_consumer = thread::spawn(move || {
            let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
            let mut rx_count = 0usize;
            while rx_count < comm_count {
                let frame = { q_c.lock().unwrap().pop_front() };
                match frame {
                    Some(f) if f.frame_kind() == Some(glint_proto::FrameKind::Communication) => {
                        let lat = now_ns().saturating_sub(f.t_rf_ingress_ns).max(1);
                        let _ = hist.record(lat);
                        rx_count += 1;
                    }
                    Some(_) => {
                        let mut acc = 0.0f32;
                        for t in &dummy_taps {
                            acc += t.re * t.re + t.im * t.im;
                        }
                        std::hint::black_box(acc);
                    }
                    None => {
                        if done_c.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }
            }
            hist
        });

        let t1 = now_ns();
        for seq in 0..comm_count as u32 {
            spin_wait_until(t1 + (seq as u64) * 20_000);
            let mut guard = q.lock().unwrap();
            for b in 0..ratio as u32 {
                guard.push_back(RadioFrame::new_sensing(
                    0,
                    seq * ratio as u32 + b,
                    b as u16,
                    now_ns(),
                    28.0,
                    400.0,
                    dummy_taps,
                ));
            }
            guard.push_back(RadioFrame::new_comm(0, seq, now_ns(), b"6g-urllc-pdu"));
        }
        done.store(true, Ordering::Release);
        let m_hist = mutex_consumer.join().unwrap();

        results.push(CommIsolationPoint {
            system: "MutexQueue (shared FIFO)".to_string(),
            sensing_burst_ratio: ratio,
            comm_frames: comm_count as u64,
            comm_dropped: 0,
            sensing_dropped_oldest: 0,
            comm_latency: LatencyStatsUs::from_hist(&m_hist),
        });
    }

    results
}

fn run_stability_stress_test(
    dataset: &TraceDataset,
    num_cells: usize,
    duration_secs: u64,
    comm_per_sensing: usize,
    pace_us: u64,
    onnx_model: Option<&Path>,
    pin_cores: bool,
) -> Vec<StabilitySample> {
    let dsp_cfg = DspConfig {
        carrier_freq_ghz: dataset.header.carrier_freq_ghz,
        bandwidth_mhz: dataset.header.bandwidth_mhz,
        symbol_duration_us: dataset.header.symbol_duration_us,
        clutter_ema_alpha: 0.25,
        input_is_delay_domain: true,
    };
    let cleave_cfg = CleaveConfig {
        num_cells,
        comm_ring_capacity: 2048,
        sensing_queue_capacity: 512,
        output_map_capacity: 256,
        dsp: dsp_cfg,
        pin_cores,
    };
    let (cleave, mut cell_handles) = CleavePipeline::spawn(cleave_cfg);
    let (alert_tx, alert_rx) = bounded::<SpatialAlert>(8192);

    let mut weft_cfg = WeftConfig::for_cells(num_cells);
    if pin_cores {
        weft_cfg.pin_core_idx = Some(num_cells);
    }
    let infer_engine = build_inference_engine(onnx_model);
    let sys_name = if infer_engine.backend_name().contains("ort") {
        "GlintSDF (Rust+ORT)".to_string()
    } else {
        "GlintSDF (Rust+CFAR)".to_string()
    };
    let weft = WeftEngine::spawn(
        weft_cfg,
        cleave.map_rx.clone(),
        infer_engine,
        Box::new(ChannelAlertSink::new(alert_tx)),
    );

    let stop_comm = Arc::new(AtomicBool::new(false));
    let mut comm_drainers = Vec::with_capacity(num_cells);
    let mut splitters = Vec::with_capacity(num_cells);

    for h in cell_handles.drain(..) {
        let mut comm_rx = h.comm_rx;
        let stop = Arc::clone(&stop_comm);
        comm_drainers.push(thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let mut drained = false;
                while comm_rx.pop().is_ok() {
                    drained = true;
                }
                if !drained {
                    thread::sleep(Duration::from_micros(100));
                }
            }
            while comm_rx.pop().is_ok() {}
        }));
        splitters.push(h.splitter);
    }

    let start = std::time::Instant::now();
    let mut next_sample_sec = 1u64;
    let mut window_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut samples = Vec::new();
    let payload = [0xABu8; 64];
    let mut cpi_counter = 0usize;
    let num_src_cpis = dataset.echoes.len();
    let pace_ns = pace_us * 1_000;
    let mut next_step_ns = now_ns();

    while start.elapsed().as_secs() < duration_secs {
        let src_cpi = cpi_counter % num_src_cpis;
        for sym in 0..NUM_DOPPLER_BINS {
            if pace_ns > 0 {
                next_step_ns += pace_ns;
                spin_wait_until(next_step_ns);
            }
            for (cell, splitter) in splitters.iter_mut().enumerate() {
                let src_cell = cell % dataset.echoes[src_cpi].len();
                let echo = &dataset.echoes[src_cpi][src_cell][sym];
                let seq = (cpi_counter * NUM_DOPPLER_BINS + sym) as u32;
                for k in 0..comm_per_sensing {
                    splitter.ingest(RadioFrame::new_comm(
                        cell as u16,
                        seq.wrapping_add(k as u32),
                        now_ns(),
                        &payload,
                    ));
                }
                splitter.ingest(RadioFrame::new_sensing(
                    cell as u16,
                    seq,
                    sym as u16,
                    now_ns(),
                    echo.carrier_freq_ghz,
                    echo.bandwidth_mhz,
                    echo.taps,
                ));
            }
            while let Ok(a) = alert_rx.try_recv() {
                let _ = window_hist.record(a.timestamps.e2e_latency_ns().max(1));
            }
            let elapsed = start.elapsed().as_secs();
            if elapsed >= next_sample_sec {
                let st = LatencyStatsUs::from_hist(&window_hist);
                samples.push(StabilitySample {
                    system: sys_name.clone(),
                    elapsed_s: next_sample_sec,
                    rss_mb: (current_rss_mb() * 100.0).round() / 100.0,
                    alerts_in_window: window_hist.len(),
                    p50_us: st.p50_us,
                    p99_us: st.p99_us,
                });
                window_hist.reset();
                next_sample_sec += 1;
            }
        }
        cpi_counter += 1;
    }

    stop_comm.store(true, Ordering::Relaxed);
    for d in comm_drainers {
        let _ = d.join();
    }
    cleave.shutdown();
    weft.shutdown();

    samples
}

fn print_results_table(results: &[BenchmarkResult]) {
    println!("\n=========================================================================================================================================");
    println!(
        "{:<26} | {:>5} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5}",
        "System",
        "Cells",
        "P50(us)",
        "P99(us)",
        "P99.9",
        "F1",
        "ClsAcc",
        "OSPA",
        "MOTA",
        "PosRM",
        "IDSW"
    );
    println!("-----------------------------------------------------------------------------------------------------------------------------------------");
    for r in results {
        println!(
            "{:<26} | {:>5} | {:>7.1} | {:>7.1} | {:>7.1} | {:>6.3} | {:>6.3} | {:>6.2} | {:>6.3} | {:>6.2} | {:>5}",
            r.system,
            r.num_cells,
            r.e2e.p50_us,
            r.e2e.p99_us,
            r.e2e.p999_us,
            r.f1,
            r.class_accuracy,
            r.ospa_m,
            r.mota,
            r.pos_rmse_m,
            r.id_switches
        );
    }
    println!("=========================================================================================================================================\n");
}

fn main() {
    init_clock();
    let args = Args::parse();

    let cell_counts: Vec<usize> = args
        .cells
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .collect();

    let loaded_trace = args.trace.as_ref().map(|p| {
        load_trace_file(p).unwrap_or_else(|e| panic!("failed to load trace {}: {e}", p.display()))
    });

    let mut all_results = Vec::new();
    for &cells in &cell_counts {
        let synthetic;
        let dataset = if let Some(ref tr) = loaded_trace {
            tr
        } else {
            synthetic = synthesize_dataset(cells, args.cpis);
            &synthetic
        };

        let glint_res = run_glintsdf_bench(
            dataset,
            cells,
            args.comm_per_sensing,
            args.pace_us,
            args.onnx_model.as_deref(),
            args.pin_cores,
        );
        all_results.push(glint_res);

        if !args.skip_mutex {
            let mutex_res =
                run_mutex_baseline(dataset, cells, args.comm_per_sensing, args.pace_us);
            all_results.push(mutex_res);
        }
    }

    print_results_table(&all_results);

    if let Some(out_path) = args.json_out {
        if let Some(parent) = out_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(&all_results).expect("serialize JSON");
        std::fs::write(&out_path, json).expect("write benchmark JSON");
        println!("[glint-bench] Wrote JSON report -> {}", out_path.display());
    }

    if args.comm_spike_sweep {
        let iso = run_comm_isolation_sweep();
        println!("=== Communication-Plane Isolation Sweep (Live Comm Latency under Sensing Spikes) ===");
        println!(
            "{:<28} | {:>6} | {:>8} | {:>8} | {:>8} | {:>11}",
            "System", "Spike", "P50(us)", "P99(us)", "P99.9", "SensDropOld"
        );
        for pt in &iso {
            println!(
                "{:<28} | {:>5}x | {:>8.2} | {:>8.2} | {:>8.2} | {:>11}",
                pt.system,
                pt.sensing_burst_ratio,
                pt.comm_latency.p50_us,
                pt.comm_latency.p99_us,
                pt.comm_latency.p999_us,
                pt.sensing_dropped_oldest
            );
        }
        if let Some(out_path) = args.comm_json_out {
            if let Some(parent) = out_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let json = serde_json::to_string_pretty(&iso).expect("serialize comm JSON");
            std::fs::write(&out_path, json).expect("write comm isolation JSON");
            println!(
                "[glint-bench] Wrote comm isolation JSON -> {}",
                out_path.display()
            );
        }
    }

    if args.stress_secs > 0 {
        let synthetic;
        let dataset = if let Some(ref tr) = loaded_trace {
            tr
        } else {
            synthetic = synthesize_dataset(args.stress_cells, 120);
            &synthetic
        };
        let samples = run_stability_stress_test(
            dataset,
            args.stress_cells,
            args.stress_secs,
            args.comm_per_sensing,
            args.pace_us,
            args.onnx_model.as_deref(),
            args.pin_cores,
        );
        if let (Some(first), Some(last)) = (samples.first(), samples.last()) {
            let max_p99 = samples.iter().map(|s| s.p99_us).fold(0.0f64, f64::max);
            println!(
                "[glint-bench] Stability ({}s, {} cells): RSS {:.2} -> {:.2} MiB (delta {:+.2} MiB) | Max windowed P99: {:.1} us",
                args.stress_secs,
                args.stress_cells,
                first.rss_mb,
                last.rss_mb,
                last.rss_mb - first.rss_mb,
                max_p99
            );
        }
        if let Some(out_path) = args.stress_json_out {
            if let Some(parent) = out_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let json = serde_json::to_string_pretty(&samples).expect("serialize stress JSON");
            std::fs::write(&out_path, json).expect("write stress JSON");
            println!(
                "[glint-bench] Wrote stability JSON -> {}",
                out_path.display()
            );
        }
    }
}
