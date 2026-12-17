//! Integration test proving ZERO heap allocations inside CleaveSDF's
//! `RangeDopplerProcessor::ingest_echo` + `process_cpi` hot loop in BOTH
//! delay-domain CIR mode and 3GPP NR OFDM frequency-domain reciprocal pilot mode.

use cleave_sdf::{DspConfig, RangeDopplerProcessor};
use glint_proto::{CirEcho, Complex32, DelayDopplerMap, NUM_DOPPLER_BINS, NUM_RANGE_BINS};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to System allocator with unmodified layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded directly to System allocator with matching ptr/layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn range_doppler_hot_loop_performs_zero_heap_allocations() {
    let mut proc = RangeDopplerProcessor::new(0, DspConfig::default());
    let mut map = DelayDopplerMap::default();
    let cir_echo = CirEcho {
        cell_id: 0,
        symbol_idx: 0,
        frame_seq: 1,
        t_rf_ingress_ns: 12345,
        is_freq_domain: 0,
        taps: [Complex32::new(0.1, -0.2); NUM_RANGE_BINS],
        ..CirEcho::default()
    };
    let ofdm_echo = CirEcho {
        cell_id: 0,
        symbol_idx: 0,
        frame_seq: 2,
        t_rf_ingress_ns: 12345,
        is_freq_domain: 1,
        taps: [Complex32::new(0.4, 0.3); NUM_RANGE_BINS],
        pilot_ref: [Complex32::new(0.707, -0.707); NUM_RANGE_BINS],
        ..CirEcho::default()
    };

    glint_proto::init_clock();
    for _ in 0..NUM_DOPPLER_BINS {
        proc.ingest_echo(&cir_echo);
    }
    proc.process_cpi(&mut map);

    // Measure 50 consecutive CPIs (25 CIR + 25 OFDM frequency-domain) with allocation tracking active.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for cpi in 0..50 {
        let echo = if cpi % 2 == 0 { &cir_echo } else { &ofdm_echo };
        for _sym in 0..NUM_DOPPLER_BINS {
            if proc.ingest_echo(echo) {
                proc.process_cpi(&mut map);
            }
        }
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "RangeDopplerProcessor hot loop performed {allocs} heap allocations!"
    );
}
