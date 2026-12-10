//! High-resolution monotonic nanosecond clock backed by `quanta`.
//!
//! All four provenance timestamps carried on [`crate::StageTimestamps`] are
//! expressed as nanoseconds elapsed since a single process-wide monotonic
//! epoch so stage-to-stage deltas are exact, immune to wall-clock adjustments,
//! and inexpensive to capture on the RF ingress hot path.

use quanta::Clock;
use std::sync::OnceLock;

struct GlobalClock {
    clock: Clock,
    epoch_raw: u64,
}

static GLOBAL_CLOCK: OnceLock<GlobalClock> = OnceLock::new();

#[inline]
fn global_clock() -> &'static GlobalClock {
    GLOBAL_CLOCK.get_or_init(|| {
        let clock = Clock::new();
        let epoch_raw = clock.raw();
        GlobalClock { clock, epoch_raw }
    })
}

/// Returns monotonic nanoseconds elapsed since process clock initialization.
#[inline]
pub fn now_ns() -> u64 {
    let gc = global_clock();
    gc.clock.delta_as_nanos(gc.epoch_raw, gc.clock.raw())
}

/// Explicitly warms up the `quanta` calibration before benchmark loops start.
pub fn init_clock() {
    let _ = now_ns();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_clock_is_non_decreasing() {
        init_clock();
        let t0 = now_ns();
        let t1 = now_ns();
        assert!(t1 >= t0);
    }
}
