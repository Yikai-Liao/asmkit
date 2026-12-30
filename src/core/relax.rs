//! Branch relaxation for x86-64 and AArch64.
#![cfg_attr(not(any(feature = "x86", feature = "aarch64")), allow(dead_code))]

use alloc::vec::Vec;

use super::buffer::{CodeOffset, LabelUse};
use super::operand::Label;

/// AArch64 `nop` instruction (`0xD503_201F`, little-endian).
#[cfg(feature = "aarch64")]
pub(crate) const A64_NOP_BYTES: [u8; 4] = 0xD503_201Fu32.to_le_bytes();

/// Architecture-specific encoding details for a [`RelaxableJump`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum RelaxableJumpKind {
    /// x86-64 `jmp` (`None`) or `jcc` (`Some(cc)`): 2-byte rel8 or 5/6-byte rel32.
    #[cfg(feature = "x86")]
    X86 { cc: Option<u8> },
    /// AArch64 conditional branch (`tbz`/`tbnz` 14-bit or `cbz`/`cbnz`/`b.cond` 19-bit).
    ///
    /// `opcode` is the 32-bit base word with its displacement bits zeroed. When out of
    /// short range, it widens to an 8-byte `inverted_cond +8; b target` (±128 MiB), or
    /// 4-byte `b target` for unconditional `b.al`/`b.nv`.
    #[cfg(feature = "aarch64")]
    A64 { opcode: u32, short_kind: LabelUse },
}

/// A branch whose encoded size relaxation may change.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RelaxableJump {
    /// Offset of the first opcode byte at emission time.
    pub start: CodeOffset,
    /// Bytes emitted initially (x86: 2 or 5/6; AArch64: 4).
    pub len: u8,
    pub label: Label,
    pub kind: RelaxableJumpKind,
}

impl RelaxableJump {
    #[cfg(feature = "x86")]
    pub(crate) const fn x86(start: CodeOffset, len: u8, label: Label, cc: Option<u8>) -> Self {
        Self {
            start,
            len,
            label,
            kind: RelaxableJumpKind::X86 { cc },
        }
    }

    #[cfg(feature = "aarch64")]
    pub(crate) fn a64(start: CodeOffset, label: Label, opcode: u32, short_kind: LabelUse) -> Self {
        debug_assert!(match short_kind {
            LabelUse::A64Branch14 => (opcode & 0x7e00_0000) == 0x3600_0000,
            LabelUse::A64Branch19 => {
                (opcode & 0x7e00_0000) == 0x3400_0000 || (opcode & 0xff00_0000) == 0x5400_0000
            }
            _ => false,
        });
        Self {
            start,
            len: 4,
            label,
            kind: RelaxableJumpKind::A64 { opcode, short_kind },
        }
    }

    pub const fn short_len(&self) -> u32 {
        match self.kind {
            #[cfg(feature = "x86")]
            RelaxableJumpKind::X86 { .. } => 2,
            #[cfg(feature = "aarch64")]
            RelaxableJumpKind::A64 { .. } => 4,
        }
    }

    pub const fn long_len(&self) -> u32 {
        match self.kind {
            #[cfg(feature = "x86")]
            RelaxableJumpKind::X86 { cc } => {
                if cc.is_some() {
                    6
                } else {
                    5
                }
            }
            #[cfg(feature = "aarch64")]
            RelaxableJumpKind::A64 { opcode, .. } => {
                if a64_is_always(opcode) {
                    4
                } else {
                    8
                }
            }
        }
    }

    pub const fn is_emitted_short(&self) -> bool {
        self.len as u32 == self.short_len()
    }

    /// Whether the short form at `[new_start, new_end)` can reach `target`.
    pub fn short_fits(
        &self,
        new_start: CodeOffset,
        new_end: CodeOffset,
        target: CodeOffset,
    ) -> bool {
        #[cfg(not(any(feature = "x86", feature = "aarch64")))]
        let _ = (new_start, new_end, target);
        match self.kind {
            #[cfg(feature = "x86")]
            RelaxableJumpKind::X86 { .. } => {
                debug_assert_eq!(new_end - new_start, 2);
                let delta = i64::from(target) - i64::from(new_end);
                i8::try_from(delta).is_ok()
            }
            #[cfg(feature = "aarch64")]
            RelaxableJumpKind::A64 { short_kind, .. } => {
                debug_assert_eq!(new_end - new_start, 4);
                short_kind.can_reach(new_start, target)
            }
        }
    }

    /// Opcode bytes of the x86-64 rel8 form.
    #[cfg(feature = "x86")]
    pub fn x86_short_opcode(cc: Option<u8>) -> [u8; 1] {
        match cc {
            Some(cc) => [0x70 | cc],
            None => [0xEB],
        }
    }

    /// Opcode bytes of the x86-64 rel32 form.
    #[cfg(feature = "x86")]
    pub fn x86_long_opcode(cc: Option<u8>) -> &'static [u8] {
        const JCC: [[u8; 2]; 16] = {
            let mut t = [[0x0F, 0x80]; 16];
            let mut cc = 0;
            while cc < 16 {
                t[cc][1] = 0x80 | cc as u8;
                cc += 1;
            }
            t
        };
        match cc {
            Some(cc) => &JCC[cc as usize],
            None => &[0xE9],
        }
    }
}

/// Returns `true` for AArch64 `b.al`/`b.nv` (`bc.al`/`bc.nv`), which are always taken
/// and cannot be inverted into a skip branch.
#[cfg(feature = "aarch64")]
pub(crate) const fn a64_is_always(opcode: u32) -> bool {
    (opcode & 0xff00_0000) == 0x5400_0000 && (opcode & 0xf) >= 14
}

/// Encodes the inverted AArch64 conditional branch targeting `+8` (skipping the
/// immediately following 4-byte `b target`).
#[cfg(feature = "aarch64")]
pub(crate) fn a64_inverted_skip_word(opcode: u32, short_kind: LabelUse) -> u32 {
    debug_assert!(!a64_is_always(opcode));
    match short_kind {
        LabelUse::A64Branch14 => {
            debug_assert_eq!(opcode & 0x7e00_0000, 0x3600_0000);
            ((opcode & !0x0007_ffe0) ^ (1 << 24)) | (2 << 5)
        }
        LabelUse::A64Branch19 => {
            if (opcode & 0x7e00_0000) == 0x3400_0000 {
                // cbz <-> cbnz
                ((opcode & !0x00ff_ffe0) ^ (1 << 24)) | (2 << 5)
            } else {
                // b.cond / bc.cond: ARM64 conditions 0..=13 pair as cond ^ 1.
                debug_assert_eq!(opcode & 0xff00_0000, 0x5400_0000);
                ((opcode & !0x00ff_ffe0) ^ 1) | (2 << 5)
            }
        }
        _ => unreachable!("unexpected AArch64 relaxable branch kind: {short_kind:?}"),
    }
}

/// Padding byte fill for an alignment event.
#[cfg(any(feature = "x86", feature = "aarch64"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AlignFill {
    Nop,
    #[cfg(feature = "aarch64")]
    Zero,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LayoutEvent {
    Jump(RelaxableJump),
    /// Alignment padding emitted at `start`.
    #[cfg(any(feature = "x86", feature = "aarch64"))]
    Align {
        start: CodeOffset,
        len: CodeOffset,
        align: CodeOffset,
        fill: AlignFill,
    },
}

impl LayoutEvent {
    pub fn start(&self) -> CodeOffset {
        match self {
            Self::Jump(j) => j.start,
            #[cfg(any(feature = "x86", feature = "aarch64"))]
            Self::Align { start, .. } => *start,
        }
    }

    pub fn len(&self) -> CodeOffset {
        match self {
            Self::Jump(j) => CodeOffset::from(j.len),
            #[cfg(any(feature = "x86", feature = "aarch64"))]
            Self::Align { len, .. } => *len,
        }
    }
}

/// A label-relative field outside a [`RelaxableJump`]: re-encoded after
/// relaxation moves the code.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LabelRef {
    pub offset: CodeOffset,
    pub label: Label,
    pub kind: LabelUse,
    /// Encoded value is `label + addend - offset` (plus arch-specific field bias).
    pub addend: i32,
}

/// Where one [`LayoutEvent`] was emitted and where it ended up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    pub old_start: CodeOffset,
    pub old_end: CodeOffset,
    pub new_start: CodeOffset,
    pub new_end: CodeOffset,
}

/// Maps offsets from emission time to the relaxed layout. Empty when
/// nothing moved.
#[derive(Clone, Default, Debug)]
pub(crate) struct OffsetMap {
    segments: Vec<Segment>,
}

impl OffsetMap {
    /// Lays out `events` (in emission order) with jump `events[i]` using its
    /// long form when `long[i]` holds and its short form otherwise. `long` has
    /// one entry per event; entries for padding are ignored.
    pub fn layout(events: &[LayoutEvent], long: &[bool]) -> Self {
        let mut segments = Vec::with_capacity(events.len());
        let mut shift: i64 = 0;
        for (event, &long) in events.iter().zip(long) {
            let old_start = event.start();
            let old_end = old_start + event.len();
            let new_start = (i64::from(old_start) + shift) as CodeOffset;
            let new_len = match event {
                LayoutEvent::Jump(j) if long => j.long_len(),
                LayoutEvent::Jump(j) => j.short_len(),
                #[cfg(any(feature = "x86", feature = "aarch64"))]
                LayoutEvent::Align { align, .. } => new_start.wrapping_neg() & (align - 1),
            };
            shift += i64::from(new_len) - i64::from(event.len());
            segments.push(Segment {
                old_start,
                old_end,
                new_start,
                new_end: new_start + new_len,
            });
        }
        Self { segments }
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Moves an emission-time offset into the relaxed layout.
    pub fn map(&self, offset: CodeOffset) -> CodeOffset {
        if offset == u32::MAX {
            return offset;
        }
        let i = self.segments.partition_point(|s| s.old_start <= offset);
        let Some(s) = i.checked_sub(1).map(|i| &self.segments[i]) else {
            return offset;
        };
        if offset >= s.old_end {
            offset - s.old_end + s.new_end
        } else {
            offset - s.old_start + s.new_start
        }
    }

    /// Moves a label bound when `event_index` layout events had been emitted.
    ///
    /// Preserves the distinction between a label bound immediately before a
    /// zero-length alignment event (`event_index` precedes the align -> maps to
    /// `new_start`) and one bound after it (`event_index` follows -> `new_end`).
    pub fn map_at_event(&self, offset: CodeOffset, event_index: usize) -> CodeOffset {
        if offset == u32::MAX || self.segments.is_empty() {
            return offset;
        }
        let Some(s) = event_index
            .min(self.segments.len())
            .checked_sub(1)
            .map(|i| &self.segments[i])
        else {
            return offset;
        };
        debug_assert!(offset >= s.old_end);
        offset - s.old_end + s.new_end
    }
}
