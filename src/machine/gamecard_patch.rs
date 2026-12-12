//! `--gamecard-research`: the trust anchors of FS's game card path replaced
//! with those of the research chain ([`crate::soc::gamecard::research`]),
//! in guest memory.
//!
//! FS keeps three RSA moduli for the game card path in its read-only data
//! and checks against them: the chip CA's (the chip's certificate, FS
//! `FUN_00191da0`), the card certificate CA's and the card header CA's
//! (Atmosphère's `gc_embedded_data_holder.cpp` lists all three, and FS reads
//! them through pointers it set at start, `FUN_00190170`). Once FS is in
//! DRAM, each is replaced there by the research chain's modulus of the same
//! role, so that FS takes the research chip, certificates and headers as
//! Nintendo's. Nothing else of FS changes, and the eMMC image is untouched:
//! the patch lives as long as that DRAM, like `--accept-forged-tickets`'s.
//!
//! The moduli are found by content, Nintendo's from the key file
//! (`lotus_ca_pubk`, `xci_cert_pubk`, `xci_header_pubk`), at 8-byte aligned
//! offsets of DRAM: a KIP's segments are page-aligned and its pages keep
//! their offsets, and the three are 8-byte aligned in FS's image (0x1f3de8,
//! 0x1f3ee8, 0x1fbeb0 in the FS this was written against) \[inference: in
//! other versions too\]. DRAM is looked through every [`POLL`] until each
//! modulus has been replaced at least once, or the run ends.

use std::{fmt, sync::atomic::Ordering, thread, time::Duration, time::Instant};

use super::{Machine, Session, TraceEvent};

/// How often DRAM is looked through until FS is found.
const POLL: Duration = Duration::from_millis(500);
const MODULUS: usize = 0x100;

/// One anchor: what it is, Nintendo's modulus, and what replaces it.
#[derive(Clone, Copy)]
pub struct Anchor {
    pub name: &'static str,
    pub nintendo: [u8; MODULUS],
    pub research: [u8; MODULUS],
}

/// What the patch did, reported once per run.
#[derive(Debug, Clone, Copy)]
pub struct AnchorsReplaced {
    /// Places replaced, by anchor.
    pub replaced: [(&'static str, usize); 3],
    pub after: Duration,
}

impl fmt::Display for AnchorsReplaced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gamecard-research: FS's ")?;
        for (index, (name, count)) in self.replaced.iter().enumerate() {
            let separator = if index == 0 { "" } else { ", " };
            write!(f, "{separator}{name} ({count} in DRAM)")?;
        }
        write!(
            f,
            " replaced by the research chain's, {:.1} s into the run",
            self.after.as_secs_f64()
        )
    }
}

impl Session<'_> {
    /// Looks through DRAM every [`POLL`] until every anchor is replaced, and
    /// reports that. Runs on a thread of its own for
    /// [`super::RunOptions::game_card_anchors`].
    pub(super) fn replace_game_card_anchors(&self, anchors: &[Anchor; 3]) {
        let started = Instant::now();
        let mut replaced = anchors.map(|anchor| (anchor.name, 0));
        while !self.stop.load(Ordering::SeqCst) {
            for (anchor, (_, count)) in anchors.iter().zip(&mut replaced) {
                *count += self
                    .machine
                    .replace_in_dram(&anchor.nintendo, &anchor.research);
            }
            if replaced.iter().all(|&(_, count)| count > 0) {
                (self.options.trace)(TraceEvent::GameCardAnchors(AnchorsReplaced {
                    replaced,
                    after: started.elapsed(),
                }));
                return;
            }
            thread::sleep(POLL);
        }
    }
}

impl Machine {
    /// Replaces every 8-byte aligned copy of `old` in DRAM with `new`;
    /// returns how many there were.
    fn replace_in_dram(&self, old: &[u8; MODULUS], new: &[u8; MODULUS]) -> usize {
        let first = u64::from_ne_bytes(old[..8].try_into().expect("8 bytes"));
        let mut found = Vec::new();
        {
            // SAFETY: the mapping is `size` bytes long and lives as long as
            // the machine; the guest may write it meanwhile, which can only
            // make a match be missed or seen stale, and every match is
            // checked again through `read` before it is replaced.
            let words = unsafe {
                std::slice::from_raw_parts(self.ram.host_ptr().cast::<u64>(), self.ram.size() / 8)
            };
            for (index, &word) in words.iter().enumerate() {
                if word == first {
                    found.push(self.ram.base() + index as u64 * 8);
                }
            }
        }
        let mut replaced = 0;
        for address in found {
            let mut candidate = [0; MODULUS];
            if self.ram.read(address, &mut candidate).is_some()
                && &candidate == old
                && self.ram.write(address, new).is_some()
            {
                replaced += 1;
            }
        }
        replaced
    }
}
