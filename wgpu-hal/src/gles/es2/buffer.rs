use alloc::{sync::Arc, vec, vec::Vec};
use core::ops::Range;

use parking_lot::{Mutex, MutexGuard};

/// Keeps its bytes on the CPU, where uniforms and the attributes of instances are read. GL gets
/// them with the first draw that needs them there, and after a write with the next one.
#[derive(Clone, Debug)]
pub struct Buffer(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    bytes: Mutex<Vec<u8>>,
    /// One for each [`GlCopy`].
    copies: Mutex<[Option<Copied>; 3]>,
}

#[derive(Debug)]
pub(super) struct Copied {
    pub raw: glow::Buffer,
    /// The bytes that were written since the last draw.
    pub outdated: Range<usize>,
}

/// What GL has a copy of a buffer for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum GlCopy {
    Vertices,
    Indices,
    /// 32-bit indices as 16-bit ones, because ES 2.0 drivers need not support more.
    NarrowedIndices,
}

impl GlCopy {
    pub fn indices(format: wgt::IndexFormat) -> Self {
        match format {
            wgt::IndexFormat::Uint16 => Self::Indices,
            wgt::IndexFormat::Uint32 => Self::NarrowedIndices,
        }
    }

    /// Calls `write` with the bytes that GL gets for a range of the buffer, and where they start.
    pub fn convert(self, bytes: &[u8], range: Range<usize>, write: impl FnOnce(usize, &[u8])) {
        if self != Self::NarrowedIndices {
            return write(range.start, &bytes[range]);
        }
        let range = range.start / 4 * 4..range.end.next_multiple_of(4).min(bytes.len());
        let mut narrowed = Vec::with_capacity(range.len() / 2);
        let mut highest = 0;
        for index in bytes[range.clone()].chunks_exact(4) {
            let index = u32::from_le_bytes(index.try_into().unwrap());
            highest = highest.max(index);
            narrowed.extend_from_slice(&(index as u16).to_le_bytes());
        }
        if highest > u32::from(u16::MAX) {
            log::error!("OpenGL ES 2.0 cannot reach vertex {highest}, so draws with it are wrong");
        }
        write(range.start / 2, &narrowed);
    }
}

impl Buffer {
    pub(super) fn new(size: usize) -> Self {
        Self(Arc::new(Inner {
            bytes: Mutex::new(vec![0; size]),
            copies: Mutex::default(),
        }))
    }

    pub(super) fn bytes(&self) -> MutexGuard<'_, Vec<u8>> {
        self.0.bytes.lock()
    }

    pub(super) fn copies(&self) -> MutexGuard<'_, [Option<Copied>; 3]> {
        self.0.copies.lock()
    }

    pub(super) fn mark_written(&self, range: &Range<usize>) {
        for Copied { outdated, .. } in self.copies().iter_mut().flatten() {
            *outdated = if Range::is_empty(outdated) {
                range.clone()
            } else {
                outdated.start.min(range.start)..outdated.end.max(range.end)
            };
        }
    }

    pub(super) fn address(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }
}

/// A part of a buffer.
#[derive(Clone, Debug)]
pub(super) struct Binding {
    pub buffer: Buffer,
    pub offset: usize,
    pub size: usize,
}

impl Binding {
    pub fn new(binding: &crate::BufferBinding<'_, Buffer>) -> Self {
        let offset = binding.offset as usize;
        Self {
            buffer: binding.buffer.clone(),
            offset,
            size: match binding.size {
                Some(size) => size.get() as usize,
                None => binding.buffer.bytes().len() - offset,
            },
        }
    }
}

#[cfg(test)]
#[test]
fn narrowed_indices_follow_partial_writes() {
    let indices = [1u32, 2, 65535, 4];
    let bytes: Vec<u8> = indices
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    let mut copy = vec![0; 8];
    for range in [0..16, 4..12] {
        GlCopy::NarrowedIndices.convert(&bytes, range, |start, narrowed| {
            copy[start..start + narrowed.len()].copy_from_slice(narrowed);
        });
        let expected: Vec<u8> = [1u16, 2, 65535, 4]
            .iter()
            .flat_map(|index| index.to_le_bytes())
            .collect();
        assert_eq!(copy, expected);
        copy[2..6].fill(0);
    }
}
