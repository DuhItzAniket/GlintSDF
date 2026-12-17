use cleave_sdf::{DspConfig, RangeDopplerProcessor};
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use glint_proto::{CirEcho, Complex32, DelayDopplerMap, NUM_DOPPLER_BINS, NUM_RANGE_BINS};

fn bench_range_doppler(c: &mut Criterion) {
    let mut proc = RangeDopplerProcessor::new(0, DspConfig::default());
    let mut map = DelayDopplerMap::default();
    let cir = CirEcho {
        taps: [Complex32::new(0.3, -0.2); NUM_RANGE_BINS],
        ..CirEcho::default()
    };
    let ofdm = CirEcho {
        is_freq_domain: 1,
        taps: [Complex32::new(0.3, -0.2); NUM_RANGE_BINS],
        pilot_ref: [Complex32::new(0.707, 0.707); NUM_RANGE_BINS],
        ..CirEcho::default()
    };

    c.bench_function("cleave_cpi_cir_32x64", |b| {
        b.iter(|| {
            for _ in 0..NUM_DOPPLER_BINS {
                proc.ingest_echo(black_box(&cir));
            }
            proc.process_cpi(black_box(&mut map));
        })
    });

    c.bench_function("cleave_cpi_ofdm_reciprocal_32x64", |b| {
        b.iter(|| {
            for _ in 0..NUM_DOPPLER_BINS {
                proc.ingest_echo(black_box(&ofdm));
            }
            proc.process_cpi(black_box(&mut map));
        })
    });
}

criterion_group!(benches, bench_range_doppler);
criterion_main!(benches);
