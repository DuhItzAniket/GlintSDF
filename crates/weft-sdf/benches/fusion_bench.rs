use criterion::{black_box, criterion_group, criterion_main, Criterion};
use glint_proto::{
    DelayDopplerMap, StageTimestamps, TargetClass, MAX_TARGETS_PER_CPI, NUM_DOPPLER_BINS,
};
use weft_sdf::{
    default_urban_gnb_layout, CaCfar2DEngine, FusedTarget, MultiCellCorrelator, MultiTargetEkf,
    RawDetection, SensingInferenceEngine, TrackEstimate, MAX_TRACKS,
};

fn build_multi_target_map() -> DelayDopplerMap {
    let mut map = DelayDopplerMap::default();
    for row in &mut map.power_db {
        row.fill(-85.0);
    }
    let half_d = NUM_DOPPLER_BINS / 2;
    map.power_db[half_d].fill(-32.0);
    for &(tr, td, peak) in &[
        (14.2f32, half_d as f32 + 3.1, -38.0),
        (38.6, half_d as f32 - 7.4, -35.0),
    ] {
        for (d, row) in map.power_db.iter_mut().enumerate() {
            if d == half_d {
                continue;
            }
            let dd = (d as f32 - td)
                .abs()
                .min(NUM_DOPPLER_BINS as f32 - (d as f32 - td).abs());
            for (r, cell) in row.iter_mut().enumerate().skip(1) {
                let dr = (r as f32 - tr).abs();
                if dr <= 2.5 && dd <= 2.5 {
                    *cell = cell.max(peak - 12.0 * (dr * dr + dd * dd));
                }
            }
        }
    }
    map
}

fn bench_weft_hot_path(c: &mut Criterion) {
    let map = build_multi_target_map();
    let mut cfar = CaCfar2DEngine::default();
    let mut dets = [RawDetection::default(); MAX_TARGETS_PER_CPI];

    c.bench_function("weft_2d_ca_cfar_sat_32x64", |b| {
        b.iter(|| black_box(cfar.infer_multi(black_box(&map), &mut dets)))
    });

    let gnbs = default_urban_gnb_layout(4);
    let mut corr = MultiCellCorrelator::new(gnbs.clone(), 100_000_000, 4);
    let mut ekf = MultiTargetEkf::with_config(Default::default());
    let mut fused = [FusedTarget::default(); MAX_TARGETS_PER_CPI];
    let mut tracks = [TrackEstimate::default(); MAX_TRACKS];
    let mut epoch = 0u32;

    c.bench_function("weft_4cell_fusion_and_ekf_2targets", |b| {
        b.iter(|| {
            epoch = epoch.wrapping_add(1);
            for (cid, g) in gnbs.iter().enumerate() {
                let mut cell_dets = [RawDetection::default(); MAX_TARGETS_PER_CPI];
                for (k, &(tx, ty, vx, vy, cls)) in [
                    (7.0f32, 8.5f32, 2.2f32, 0.4f32, TargetClass::Pedestrian),
                    (14.5f32, 13.0f32, -8.5f32, 3.0f32, TargetClass::Vehicle),
                ]
                .iter()
                .enumerate()
                {
                    let dx = tx - g.x_m;
                    let dy = ty - g.y_m;
                    let r = dx.hypot(dy);
                    cell_dets[k] = RawDetection {
                        cell_id: cid as u16,
                        frame_seq: epoch * 32,
                        target_class: cls,
                        confidence: 0.92,
                        range_m: r,
                        radial_velocity_mps: (dx * vx + dy * vy) / r,
                        snr_db: 25.0,
                        peak_d: 18,
                        peak_r: 20,
                        aoa_deg: 0.0,
                    };
                }
                if let Some(n_f) = corr.push_multi(
                    cid as u16,
                    epoch,
                    &cell_dets[..2],
                    StageTimestamps::default(),
                    &mut fused,
                ) {
                    let n_t = ekf.update_epoch(epoch, &fused[..n_f], epoch as u64 * 50_000_000, &mut tracks);
                    black_box(n_t);
                }
            }
        })
    });
}

criterion_group!(benches, bench_weft_hot_path);
criterion_main!(benches);
