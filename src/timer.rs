//! ARM generic timer: the system counter and each core's EL1 physical timer.
//!
//! The kernel drives everything time-related from `CNTPCT_EL0` and
//! `CNTP_CTL_EL0`/`CNTP_CVAL_EL0` (`0x800ceea0`), and assumes the console's
//! 19.2 MHz counter without ever reading `CNTFRQ_EL0`. The host counter runs
//! at another rate, so the counter is synthesized from guest time
//! ([`GuestClock`]) instead of exposing the host's, and every read of it
//! traps. Hypervisor.framework offers no way around that: the guest may
//! read only the virtual counter untrapped, as the host's 24 MHz count
//! (Apple silicon) minus an offset, and no counter can be scaled. With EL2
//! enabled a guest hypervisor could program `CNTHCTL_EL2` and `CNTVOFF_EL2`,
//! still at the host's rate, and the framework shows its guests no FEAT_ECV
//! (`ID_AA64MMFR0_EL1.ECV` is 0), so not even a physical counter offset.
//!
//! # The counter's frequency
//!
//! Programs do read `CNTFRQ_EL0`: libnx's `armGetSystemTickFreq` is that
//! instruction, and SDL divides the counter by it. They get the host's
//! value, 24 000 000 (measured at EL0 and at EL1 on an M4 Pro under macOS
//! 27.2; `tests/vcpu_state.rs`), because the register can be neither set
//! nor trapped. `hv_vcpu_set_sys_reg` refuses it (`HV_BAD_ARGUMENT`), and
//! only the highest exception level may write it: measured, a guest's write
//! is undefined at EL1, and at EL2 too in a VM that has one. The
//! architecture has one trap, for EL0 while `CNTKCTL_EL1` keeps both
//! counters from it, and that goes to the guest's own EL1, whose kernel has
//! to leave the counter open to programs anyway.
//!
//! So the instruction is replaced in the programs the emulator itself puts
//! on a card, those of `--homebrew` and `--homebrew-app`
//! ([`crate::homebrew::counter_frequency`]). What is loaded another way
//! still sees the host's frequency, and measures time wrongly by it (at
//! 24 MHz, 0.8 of the time that passed): programs on a card image of the
//! user's (`--sd`, also one `format-sd` made), sent over the network or
//! written by the guest, the ExeFS of `--hbl` and `--replace-program`,
//! installed titles, and code a program generates. Not affected are
//! programs that take 19.2 MHz as given, as libnx's own clocks do, and the
//! firmware: neither its kernel nor any of its modules searched for the
//! instruction (23.5.0's filesystem process and loader among them) has it.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::{
    boot::CORE_COUNT,
    clock::GuestClock,
    snapshot::{Snapshot, SnapshotError, decode, encode},
};

/// System counter frequency of the console.
pub const COUNTER_HZ: u64 = 19_200_000;

/// Interrupt ID of the non-secure EL1 physical timer (PPI 14), as the kernel
/// binds it (`0x800ceed4`).
pub const PHYSICAL_TIMER_INTID: u32 = 30;

const CONTROL_ENABLE: u64 = 1 << 0;
const CONTROL_IMASK: u64 = 1 << 1;
const CONTROL_ISTATUS: u64 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimerRegister {
    /// `CNTPCT_EL0`.
    Count,
    /// `CNTP_CTL_EL0`.
    Control,
    /// `CNTP_CVAL_EL0`.
    CompareValue,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct PhysicalTimer {
    /// ENABLE and IMASK only; ISTATUS is derived.
    control: u64,
    compare_value: u64,
    /// Level last driven onto the interrupt line.
    output: bool,
}

impl PhysicalTimer {
    fn condition_met(self, count: u64) -> bool {
        self.control & CONTROL_ENABLE != 0 && count >= self.compare_value
    }

    /// Level of the timer's interrupt output.
    fn line(self, count: u64) -> bool {
        self.condition_met(count) && self.control & CONTROL_IMASK == 0
    }
}

/// Called with `(core, level)` to drive the timer interrupt line of a core.
pub type TimerLine = Box<dyn Fn(usize, bool) + Send + Sync>;

pub struct Timers {
    clock: Arc<GuestClock>,
    line: TimerLine,
    /// Held across every `line` call so that the levels reach the interrupt
    /// controller in the order they were computed.
    timers: Mutex<[PhysicalTimer; CORE_COUNT]>,
    changed: Condvar,
    /// The count at which [`Timers::run`] looks again unless woken,
    /// [`u64::MAX`] for never; written and read with `timers` held.
    waiting_for: AtomicU64,
}

impl Timers {
    /// The counter counts guest time ([`GuestClock`]): zero when the machine
    /// is built.
    pub fn new(clock: Arc<GuestClock>, line: TimerLine) -> Self {
        Self {
            clock,
            line,
            timers: Mutex::new([PhysicalTimer::default(); CORE_COUNT]),
            changed: Condvar::new(),
            waiting_for: AtomicU64::new(u64::MAX),
        }
    }

    pub fn count(&self) -> u64 {
        ticks(self.clock.now())
    }

    /// Reads a register as `core` sees it.
    pub fn read(&self, core: usize, register: TimerRegister) -> u64 {
        let count = self.count();
        // The counter is the kernel's time source, read far more often than
        // the timers: it does not need their lock.
        if register == TimerRegister::Count {
            return count;
        }
        let timer = self.timers.lock().unwrap()[core];
        match register {
            TimerRegister::Count => count,
            TimerRegister::Control if timer.condition_met(count) => timer.control | CONTROL_ISTATUS,
            TimerRegister::Control => timer.control,
            TimerRegister::CompareValue => timer.compare_value,
        }
    }

    /// Writes a register of `core`'s timer; the counter itself is read-only.
    pub fn write(&self, core: usize, register: TimerRegister, value: u64) -> Option<()> {
        let mut timers = self.timers.lock().unwrap();
        match register {
            TimerRegister::Count => return None,
            TimerRegister::Control => {
                timers[core].control = value & (CONTROL_ENABLE | CONTROL_IMASK)
            }
            TimerRegister::CompareValue => timers[core].compare_value = value,
        }
        let count = self.count();
        let timer = &mut timers[core];
        self.drive(timer, core, count);
        // The timer thread looks again by when it waits for anyway; it
        // needs waking only for a deadline before that.
        if timer.control == CONTROL_ENABLE
            && timer.compare_value > count
            && timer.compare_value < self.waiting_for.load(Ordering::Relaxed)
        {
            self.changed.notify_all();
        }
        Some(())
    }

    /// Brings `timer`'s interrupt line to its level at `count`.
    fn drive(&self, timer: &mut PhysicalTimer, core: usize, count: u64) {
        let level = timer.line(count);
        if level != timer.output {
            timer.output = level;
            (self.line)(core, level);
        }
    }

    /// Raises timer interrupts as their deadlines pass, until `stop` is set
    /// and [`Timers::wake`] is called. Run on a dedicated thread.
    pub fn run(&self, stop: &AtomicBool) {
        let mut timers = self.timers.lock().unwrap();
        while !stop.load(Ordering::SeqCst) {
            let count = self.count();
            for (core, timer) in timers.iter_mut().enumerate() {
                self.drive(timer, core, count);
            }
            let next_deadline = timers
                .iter()
                .filter(|timer| timer.control == CONTROL_ENABLE && timer.compare_value > count)
                .map(|timer| timer.compare_value)
                .min();
            self.waiting_for
                .store(next_deadline.unwrap_or(u64::MAX), Ordering::Relaxed);
            timers = match next_deadline {
                Some(compare_value) => {
                    let wait = self.clock.until(duration(compare_value));
                    self.changed.wait_timeout(timers, wait).unwrap().0
                }
                None => self.changed.wait(timers).unwrap(),
            };
        }
    }

    /// Makes [`Timers::run`] re-evaluate, including its stop flag.
    pub fn wake(&self) {
        // Taking the lock orders this after `run`'s check of the flag, so the
        // notification cannot fall between that check and the wait.
        let _timers = self.timers.lock().unwrap();
        self.changed.notify_all();
    }
}

impl Snapshot for Timers {
    /// Raises what is due by the paused guest time, which the timer thread
    /// might otherwise do in the middle of the save.
    fn quiesce(&self) -> Result<(), SnapshotError> {
        let count = self.count();
        let mut timers = self.timers.lock().unwrap();
        for (core, timer) in timers.iter_mut().enumerate() {
            self.drive(timer, core, count);
        }
        Ok(())
    }

    fn save(&self) -> Result<Vec<u8>, SnapshotError> {
        encode(&*self.timers.lock().unwrap())
    }

    fn restore(&self, state: &[u8]) -> Result<(), SnapshotError> {
        *self.timers.lock().unwrap() = decode("CNTP timers", state)?;
        self.changed.notify_all();
        Ok(())
    }
}

/// Counter ticks in `elapsed`, rounded down, modulo 2^64: whole seconds
/// and the rest apart, which needs no 128-bit division (it runs for every
/// trapped counter read) and gives what dividing the whole by a second does,
/// since the seconds' ticks are whole.
fn ticks(elapsed: Duration) -> u64 {
    let subsecond = u64::from(elapsed.subsec_nanos()) * COUNTER_HZ / 1_000_000_000;
    elapsed
        .as_secs()
        .wrapping_mul(COUNTER_HZ)
        .wrapping_add(subsecond)
}

/// Shortest duration that spans at least `ticks` counter ticks.
fn duration(ticks: u64) -> Duration {
    let nanos = (u128::from(ticks) * 1_000_000_000).div_ceil(u128::from(COUNTER_HZ));
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_requires_enable_unmasked_and_elapsed_compare_value() {
        let timer = |control, compare_value| PhysicalTimer {
            control,
            compare_value,
            output: false,
        };
        assert!(timer(CONTROL_ENABLE, 100).line(100));
        assert!(!timer(CONTROL_ENABLE, 100).line(99));
        assert!(!timer(CONTROL_ENABLE | CONTROL_IMASK, 100).line(200));
        assert!(!timer(0, 0).line(200));
        // Masked timers still report the condition through ISTATUS.
        assert!(timer(CONTROL_ENABLE | CONTROL_IMASK, 100).condition_met(200));
    }

    #[test]
    fn tick_conversions_round_so_a_sleep_never_ends_early() {
        assert_eq!(ticks(Duration::from_secs(10)), 192_000_000);
        for wanted in [1, 2, 7, 19_199_999, 19_200_001] {
            assert!(ticks(duration(wanted)) >= wanted, "{wanted}");
        }
        // The kernel parks idle timers at the maximum compare value.
        assert!(duration(u64::MAX) > Duration::from_secs(1 << 30));
    }

    /// The counter reads what the 128-bit conversion of guest time gave,
    /// in every second and at its edges, up to the largest guest time.
    #[test]
    fn ticks_are_those_of_the_whole_nanosecond_count() {
        let reference = |elapsed: Duration| {
            (elapsed.as_nanos() * u128::from(COUNTER_HZ) / 1_000_000_000) as u64
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let subseconds = [0, 1, 51, 52, 53, 999_999_947, 999_999_999];
        let seconds = [
            0,
            1,
            7,
            3_600,
            1 << 32,
            1 << 40,
            u64::MAX / COUNTER_HZ,
            u64::MAX,
        ];
        for secs in seconds {
            for nanos in subseconds {
                let elapsed = Duration::new(secs, nanos);
                assert_eq!(ticks(elapsed), reference(elapsed), "{elapsed:?}");
            }
        }
        for _ in 0..1_000_000 {
            let elapsed = Duration::from_nanos(random() >> 1);
            assert_eq!(ticks(elapsed), reference(elapsed), "{elapsed:?}");
        }
    }

    /// The timer thread is woken only for a deadline before the one it
    /// waits for; lines still rise when their deadlines pass, whether the
    /// write woke it or not.
    #[test]
    fn lines_rise_at_their_deadlines_however_the_thread_was_woken() {
        use std::time::Instant;
        let clock = Arc::new(GuestClock::new());
        let raised = Arc::new(Mutex::new(Vec::new()));
        let timers = {
            let (clock, raised) = (Arc::clone(&clock), Arc::clone(&raised));
            Timers::new(
                Arc::clone(&clock),
                Box::new(move |core, level| {
                    raised
                        .lock()
                        .unwrap()
                        .push((core, level, ticks(clock.now())))
                }),
            )
        };
        let stop = AtomicBool::new(false);
        let ms = COUNTER_HZ / 1000;
        std::thread::scope(|scope| {
            scope.spawn(|| timers.run(&stop));
            let arm = |core: usize, after: u64| {
                let at = timers.count() + after * ms;
                timers.write(core, TimerRegister::CompareValue, at).unwrap();
                timers
                    .write(core, TimerRegister::Control, CONTROL_ENABLE)
                    .unwrap();
                at
            };
            // The thread waits for core 0's deadline; core 1's comes first
            // and wakes it. Core 2's comes later, and core 0's moved to
            // after core 1's, so neither wakes it.
            arm(0, 400);
            std::thread::sleep(Duration::from_millis(20));
            let first = arm(1, 60);
            let last = arm(2, 600);
            let moved = arm(0, 300);
            let start = Instant::now();
            while raised.lock().unwrap().len() < 3 && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
            }
            stop.store(true, Ordering::SeqCst);
            timers.wake();
            let raised = raised.lock().unwrap().clone();
            let cores: Vec<_> = raised
                .iter()
                .map(|&(core, level, _)| (core, level))
                .collect();
            assert_eq!(cores, [(1, true), (0, true), (2, true)]);
            for (&(_, _, at), deadline) in raised.iter().zip([first, moved, last]) {
                assert!(at >= deadline, "{at} before {deadline}");
                assert!(at < deadline + 150 * ms, "{at} long after {deadline}");
            }
        });
    }
}
