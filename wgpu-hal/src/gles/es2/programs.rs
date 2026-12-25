//! Linked programs for the application's next run, as linking takes seconds on ES 2.0 devices.

use alloc::{collections::BTreeMap, string::String, vec::Vec};

use glow::HasContext as _;
use parking_lot::Mutex;

/// The driver's format and bytes of each program, by all that it is linked from. Sorted, so that the
/// same programs give the same data.
#[derive(Debug)]
pub struct ProgramCache(Mutex<BTreeMap<Vec<u8>, Vec<u8>>>);

impl ProgramCache {
    pub fn new(mut data: &[u8]) -> Self {
        let mut programs = BTreeMap::new();
        while !data.is_empty() {
            let (Some(source), Some(program)) = (read(&mut data), read(&mut data)) else {
                // After one wrong length, no other program can be trusted either.
                log::warn!("The saved GPU programs are damaged, compiling all of them again");
                return Self(Mutex::default());
            };
            programs.insert(source, program);
        }
        Self(Mutex::new(programs))
    }

    pub fn data(&self) -> Vec<u8> {
        let mut data = Vec::new();
        for bytes in self.0.lock().iter().flat_map(<[_; 2]>::from) {
            data.extend((bytes.len() as u32).to_le_bytes());
            data.extend_from_slice(bytes);
        }
        data
    }

    /// Returns the program that was saved for `source`, or saves what `link` returns.
    pub unsafe fn get_or_link(
        &self,
        gl: &glow::Context,
        source: Vec<u8>,
        link: impl FnOnce() -> Result<glow::Program, String>,
    ) -> Result<glow::Program, String> {
        let mut programs = self.0.lock();
        if let Some((format, bytes)) = programs.get(&source).and_then(|p| p.split_first_chunk()) {
            let program = unsafe { gl.create_program() }?;
            let binary = glow::ProgramBinary {
                buffer: bytes.to_vec(),
                format: u32::from_le_bytes(*format),
            };
            unsafe { gl.program_binary(program, &binary) };
            if unsafe { gl.get_program_link_status(program) } {
                return Ok(program);
            }
            let error = unsafe { gl.get_error() };
            log::warn!("The driver rejected a saved program (error {error:#x}), compiling it");
            unsafe { gl.delete_program(program) };
        }
        let program = link()?;
        if let Some(binary) = unsafe { gl.get_program_binary(program) } {
            let format = binary.format.to_le_bytes();
            programs.insert(source, [&format[..], &binary.buffer].concat());
        } else {
            log::warn!("The driver did not return a linked program, not saving it");
        }
        Ok(program)
    }
}

/// Splits bytes with their length in front off `data`.
fn read(data: &mut &[u8]) -> Option<Vec<u8>> {
    let (length, rest) = data.split_first_chunk()?;
    *data = rest;
    let bytes = data.split_off(..u32::from_le_bytes(*length) as usize)?;
    Some(bytes.to_vec())
}

#[cfg(test)]
#[test]
fn saved_programs_are_read_back() {
    let programs = [("vertex\0fragment", "format bytes"), ("other", "")];
    let programs = BTreeMap::from(programs.map(|(key, value)| (key.into(), value.into())));
    let data = ProgramCache(Mutex::new(programs.clone())).data();
    assert_eq!(*ProgramCache::new(&data).0.lock(), programs);
    assert!(ProgramCache::new(&data[..data.len() - 1]).data().is_empty());
}
