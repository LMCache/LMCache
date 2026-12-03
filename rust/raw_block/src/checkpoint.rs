// SPDX-License-Identifier: Apache-2.0

//! RawBlock's mirrored v1 checkpoint format.
//!
//! The caller supplies aligned reads so the same recovery logic can be used
//! with the existing POSIX and io_uring transports.

use std::io;

const HEADER_LEN: usize = 32;
const COPY_COUNT: u64 = 2;

#[derive(Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub sequence: u64,
    pub payload: Vec<u8>,
}

pub struct CheckpointLayout {
    alignment: usize,
    copy_bytes: u64,
    magic: [u8; 8],
    version: u32,
}

impl CheckpointLayout {
    pub fn new(
        metadata_bytes: u64,
        alignment: usize,
        magic: [u8; 8],
        version: u32,
    ) -> io::Result<Self> {
        if alignment < HEADER_LEN || !alignment.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid checkpoint alignment",
            ));
        }
        // Match the Python layout: round each half down independently.
        let align = alignment as u64;
        let copy_bytes = metadata_bytes / COPY_COUNT / align * align;
        if copy_bytes <= align {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint copy has no payload space",
            ));
        }
        Ok(Self {
            alignment,
            copy_bytes,
            magic,
            version,
        })
    }

    /// Return the newest readable copy with a matching format and valid payload CRC.
    /// Log device read errors and skip unreadable copies.
    pub fn read_latest(
        &self,
        mut read: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<Option<Checkpoint>> {
        let mut latest: Option<Checkpoint> = None;
        let mut block = vec![0; self.alignment];
        for index in 0..COPY_COUNT {
            let offset = self.copy_bytes * index;
            // An unreadable copy should not prevent recovery from its mirror.
            if let Err(error) = read(offset, &mut block) {
                eprintln!("RawBlock checkpoint header read at offset {offset} failed: {error}");
                continue;
            }
            let Some(header) = self.decode_header(&block) else {
                continue;
            };
            if latest
                .as_ref()
                .is_some_and(|c| c.sequence >= header.sequence)
            {
                continue;
            }
            let physical_len = header.payload_len.next_multiple_of(self.alignment);
            let mut payload = Vec::new();
            payload
                .try_reserve_exact(physical_len)
                .map_err(io::Error::other)?;
            payload.resize(physical_len, 0);
            let payload_offset = offset + self.alignment as u64;
            if let Err(error) = read(payload_offset, &mut payload) {
                eprintln!(
                    "RawBlock checkpoint payload read at offset {payload_offset} failed: {error}"
                );
                continue;
            }
            payload.truncate(header.payload_len);
            if crc32fast::hash(&payload) == header.crc {
                latest = Some(Checkpoint {
                    sequence: header.sequence,
                    payload,
                });
            }
        }
        Ok(latest)
    }

    /// Write a checkpoint payload before publishing the header for that copy.
    pub fn write(
        &self,
        sequence: u64,
        payload: &[u8],
        mut write: impl FnMut(u64, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        if sequence == 0
            || payload.is_empty()
            || payload.len() as u64 > self.copy_bytes - self.alignment as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid checkpoint sequence or payload size",
            ));
        }
        let physical_len = payload
            .len()
            .checked_next_multiple_of(self.alignment)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let mut aligned = Vec::new();
        aligned
            .try_reserve_exact(physical_len)
            .map_err(io::Error::other)?;
        aligned.extend_from_slice(payload);
        aligned.resize(physical_len, 0);
        let offset = ((sequence - 1) % COPY_COUNT) * self.copy_bytes;
        write(offset + self.alignment as u64, &aligned)?;
        let mut header = vec![0; self.alignment];
        header[..8].copy_from_slice(&self.magic);
        header[8..12].copy_from_slice(&self.version.to_le_bytes());
        header[12..20].copy_from_slice(&sequence.to_le_bytes());
        header[20..28].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        header[28..32].copy_from_slice(&crc32fast::hash(payload).to_le_bytes());
        write(offset, &header)
    }

    fn decode_header(&self, block: &[u8]) -> Option<Header> {
        let block = block.first_chunk::<HEADER_LEN>()?;
        if block[..8] != self.magic
            || u32::from_le_bytes(block[8..12].try_into().ok()?) != self.version
        {
            return None;
        }
        let sequence = u64::from_le_bytes(block[12..20].try_into().ok()?);
        let payload_len = u64::from_le_bytes(block[20..28].try_into().ok()?);
        let crc = u32::from_le_bytes(block[28..32].try_into().ok()?);
        if payload_len == 0 || payload_len > self.copy_bytes - self.alignment as u64 {
            return None;
        }
        let payload_len = usize::try_from(payload_len).ok()?;
        payload_len.checked_next_multiple_of(self.alignment)?;
        Some(Header {
            sequence,
            payload_len,
            crc,
        })
    }
}

struct Header {
    sequence: u64,
    payload_len: usize,
    crc: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALIGN: usize = 512;
    const MAGIC: [u8; 8] = *b"LMCIDX01";

    #[test]
    fn unreadable_copy_with_empty_mirror_starts_with_no_checkpoint() {
        let layout = CheckpointLayout::new(4 * ALIGN as u64, ALIGN, MAGIC, 1).unwrap();
        let checkpoint = layout
            .read_latest(|offset, output| {
                if offset == 0 {
                    return Err(io::Error::other("checkpoint header read failed"));
                }
                output.fill(0);
                Ok(())
            })
            .unwrap();
        assert!(checkpoint.is_none());
    }

    #[test]
    fn reads_newest_valid_copy_and_falls_back_on_corruption() {
        let copy_bytes = 2 * ALIGN;
        let mut image = vec![0; copy_bytes * 2];
        let layout = CheckpointLayout::new(image.len() as u64, ALIGN, MAGIC, 1).unwrap();
        for (sequence, payload) in [(3, b"older"), (4, b"newer")] {
            let mut offsets = Vec::new();
            layout
                .write(sequence, payload, |offset, data| {
                    offsets.push(offset);
                    image[offset as usize..offset as usize + data.len()].copy_from_slice(data);
                    Ok(())
                })
                .unwrap();
            let base = (sequence - 3) * copy_bytes as u64;
            assert_eq!(offsets, [base + ALIGN as u64, base]);
        }
        let recover = |image: &[u8]| {
            layout
                .read_latest(|offset, out| {
                    assert_eq!(offset % ALIGN as u64, 0);
                    assert_eq!(out.len() % ALIGN, 0);
                    out.copy_from_slice(&image[offset as usize..offset as usize + out.len()]);
                    Ok(())
                })
                .unwrap()
                .unwrap()
        };
        assert_eq!(recover(&image).sequence, 4);
        image[copy_bytes + ALIGN] ^= 1;
        assert_eq!(recover(&image).payload, b"older");
    }
}
