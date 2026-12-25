//! Draws several instances with one call, because ES 2.0 has no instancing.
//!
//! Each vertex of such a draw gets a copy of what its instance has, and the numbers of both. All
//! these vertices of a submission share one GL buffer, which is filled before the first of the
//! draws, because drivers copy a buffer that changes between two draws.

use alloc::vec::Vec;
use core::ops::Range;

use super::{buffer::Binding, pipeline::Attribute};

/// What a vertex holds: an element of each vertex buffer, then the numbers that the program reads.
#[derive(Debug)]
pub(super) struct Layout {
    elements: Vec<Element>,
    /// The attributes for the number of the vertex and the instance, and where they are.
    pub numbers: [Option<(u32, usize)>; 2],
    pub stride: usize,
}

#[derive(Debug)]
struct Element {
    buffer: usize,
    stride: usize,
    is_instanced: bool,
    offset: usize,
}

impl Layout {
    /// `numbers` are the locations for the number of the vertex and the instance.
    pub fn new(attributes: &[Attribute], numbers: [Option<u32>; 2]) -> Self {
        let mut elements: Vec<Element> = Vec::new();
        let mut stride = 0;
        for attribute in attributes {
            if elements.iter().all(|e| e.buffer != attribute.buffer) {
                elements.push(Element {
                    buffer: attribute.buffer,
                    stride: attribute.stride as usize,
                    is_instanced: attribute.is_instanced,
                    offset: stride,
                });
                stride += attribute.stride as usize;
            }
        }
        let numbers = numbers.map(|location| {
            let number = (location?, stride);
            stride += 4;
            Some(number)
        });
        Self {
            elements,
            numbers,
            stride,
        }
    }

    /// Where a vertex has an attribute.
    pub fn offset(&self, attribute: &Attribute) -> u32 {
        let mut elements = self.elements.iter();
        let element = elements.find(|element| element.buffer == attribute.buffer);
        element.expect("all buffers are in the layout").offset as u32 + attribute.offset
    }

    /// Appends a draw to the stream and returns the number of its first vertex there. `None` if a
    /// buffer ends before the draw does, because wgpu does not check indices.
    pub fn expand(
        &self,
        stream: &mut Vec<u8>,
        buffers: &[Option<&Binding>],
        vertices: &[u32],
        instances: Range<u32>,
    ) -> Option<usize> {
        let first = stream.len().div_ceil(self.stride);
        let start = first * self.stride;
        let count = vertices.len() * instances.len();
        stream.resize(start + count * self.stride, 0);
        let stream = &mut stream[start..];
        let numbers =
            instances.flat_map(|instance| vertices.iter().map(move |vertex| [*vertex, instance]));
        for element in &self.elements {
            let binding = buffers[element.buffer].expect("a vertex buffer is set");
            let bytes = binding.buffer.bytes();
            for (out, number) in stream.chunks_exact_mut(self.stride).zip(numbers.clone()) {
                let number = number[usize::from(element.is_instanced)] as usize;
                let start = number
                    .checked_mul(element.stride)?
                    .checked_add(binding.offset)?;
                // The buffer may end before the stride of its last element does.
                let bytes = bytes.get(start..).filter(|bytes| !bytes.is_empty())?;
                let bytes = &bytes[..bytes.len().min(element.stride)];
                out[element.offset..][..bytes.len()].copy_from_slice(bytes);
            }
        }
        for (out, number) in stream.chunks_exact_mut(self.stride).zip(numbers) {
            for (place, number) in self.numbers.iter().zip(number) {
                if let Some((_, offset)) = *place {
                    out[offset..][..4].copy_from_slice(&(number as f32).to_le_bytes());
                }
            }
        }
        Some(first)
    }
}

#[cfg(test)]
#[test]
fn vertices_carry_their_instance() {
    let buffer = |values: &[u32]| {
        let buffer = super::Buffer::new(4 * values.len());
        for (out, value) in buffer.bytes().chunks_exact_mut(4).zip(values) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        Binding {
            buffer,
            offset: 0,
            size: 4 * values.len(),
        }
    };
    let attribute = |buffer, stride, is_instanced| Attribute {
        location: 0,
        buffer,
        stride,
        is_instanced,
        offset: 0,
        count: 1,
        format: glow::FLOAT,
        normalized: false,
    };
    let corners = buffer(&[10, 11, 12]);
    // The last instance misses the end of its stride.
    let instances = buffer(&[20, 21, 22, 23, 24]);
    let attributes = [attribute(0, 4, false), attribute(1, 12, true)];
    let layout = Layout::new(&attributes, [None, Some(3)]);
    assert_eq!((layout.stride, layout.numbers[1]), (20, Some((3, 16))));

    let mut stream = alloc::vec![1; 3];
    let buffers = [Some(&corners), Some(&instances)];
    assert_eq!(layout.expand(&mut stream, &buffers, &[2, 1], 0..2), Some(1));
    let words = stream[20..].chunks_exact(4);
    let words: Vec<_> = words
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let [zero, one] = [0.0f32, 1.0].map(f32::to_bits);
    let expected = [
        [12, 20, 21, 22, zero],
        [11, 20, 21, 22, zero],
        [12, 23, 24, 0, one],
        [11, 23, 24, 0, one],
    ];
    assert_eq!(words, expected.concat());

    for (vertices, instances) in [([3, 1], 0..2), ([2, 1], 1..3), ([u32::MAX, 0], 0..1)] {
        let first = layout.expand(&mut stream, &buffers, &vertices, instances);
        assert_eq!(first, None);
    }
}
