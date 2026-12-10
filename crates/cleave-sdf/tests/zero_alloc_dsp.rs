//! Integration test proving ZERO heap allocations inside CleaveSDF's
//! `RangeDopplerProcessor::ingest_echo` + `process_cpi` hot loop.

use cleave_sdf::{DspConfig, RangeDopplerProcessor};
use glint_proto::{CirEcho, Complex32, DelayDopplerMap, NUM_DOPPLER_BINS, NUM_RANGE_BINS};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn range_doppler_hot_loop_performs_zero_heap_allocations() {
    let mut proc = RangeDopplerProcessor::new(0, DspConfig::default());
    let mut map = DelayDopplerMap::default();
    let echo = CirEcho {
        cell_id: 0,
        symbol_idx: 0,
        frame_seq: 1,
        carrier_freq_ghz: 28.0,
        bandwidth_mhz: 400.0,
        t_rf_ingress_ns: 12345,
        taps: [Complex32::new(0.1, -0.2); NUM_RANGE_BINS],
    };

    // Warm up once (e.g., quanta clock initialization).
    glint_proto::init_clock();
    for _ in 0..NUM_DOPPLER_BINS {
        proc.ingest_echo(&echo);
    }
    proc.process_cpi(&mut map);

    // Measure 50 consecutive CPIs with allocation tracking active.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for _cpi in 0..50 {
        for _sym in 0..NUM_DOPPLER_BINS {
            let ready = proc.ingest_echo(&echo);
            if ready {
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
