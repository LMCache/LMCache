// SPDX-License-Identifier: Apache-2.0

//! RawBlock object index and the native connector that owns it.

use super::key_codec::{decode_key, encode_key};
use super::{pread_into, AlignedBuf, RawBlockDevice};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const SLOT_MAGIC: &[u8; 8] = b"LMCBLK01";
const SLOT_HEADER_LEN: usize = 24;
const POSIX_RECOVERY_READERS: usize = 8;

fn read_headers_with_retry(
    count: usize,
    mut read: impl FnMut(Range<usize>) -> Vec<bool>,
) -> Vec<bool> {
    let mut results = read(0..count);
    for (index, ok) in results.iter_mut().enumerate() {
        if !*ok {
            *ok = read(index..index + 1)[0];
        }
    }
    results
}

fn nvme_transfer_limit(path: &str, align: usize) -> PyResult<usize> {
    let namespace = Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("ng"))
        .filter(|name| {
            name.split_once('n').is_some_and(|(ctrl, ns)| {
                !ctrl.is_empty()
                    && !ns.is_empty()
                    && ctrl
                        .bytes()
                        .chain(ns.bytes())
                        .all(|byte| byte.is_ascii_digit())
            })
        })
        .ok_or_else(|| {
            PyValueError::new_err("expected an NVMe generic namespace (ng<ctrl>n<ns>)")
        })?;
    let queue = Path::new("/sys/block").join(format!("nvme{namespace}/queue"));
    let limit = |name| -> Option<usize> {
        std::fs::read_to_string(queue.join(name))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    let kb = limit("max_hw_sectors_kb")
        .filter(|size| *size > 0)
        .ok_or_else(|| {
            PyRuntimeError::new_err(format!("cannot resolve max_hw_sectors_kb for {path}"))
        })?;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let segment_bytes = limit("max_segments")
        .filter(|n| *n > 0 && page > 0)
        .map_or(usize::MAX, |n| n.saturating_mul(page as usize));
    Ok((kb.saturating_mul(1024).min(segment_bytes) / align * align).max(align))
}

fn slot_header(key: &str, size: usize) -> [u8; SLOT_HEADER_LEN] {
    let identity = blake2b_simd::Params::new()
        .hash_length(8)
        .hash(key.as_bytes());
    let mut header = [0; SLOT_HEADER_LEN];
    header[..8].copy_from_slice(SLOT_MAGIC);
    header[8..16].copy_from_slice(identity.as_bytes());
    header[16..].copy_from_slice(&(size as u64).to_le_bytes());
    header
}

#[derive(Clone, Deserialize, Serialize)]
struct Entry {
    offset: u64,
    size: usize,
    #[serde(default)]
    shape: Value,
    #[serde(default)]
    dtype: Value,
    #[serde(default)]
    fmt: Value,
    #[serde(default)]
    cached_positions: Value,
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    version: u32,
    device_path: String,
    capacity_bytes: u64,
    block_align: usize,
    header_bytes: usize,
    slot_bytes: usize,
    meta_total_bytes: u64,
    meta_magic: String,
    meta_version: u32,
    data_base_offset: u64,
    next_slot: u64,
    entries: BTreeMap<String, Entry>,
}

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    device_path: String,
    capacity_bytes: u64,
    block_align: usize,
    header_bytes: usize,
    slot_bytes: usize,
    meta_total_bytes: u64,
    meta_magic: String,
    meta_version: u32,
    use_odirect: bool,
    use_uring_cmd: bool,
    #[serde(deserialize_with = "optional_string")]
    io_engine: String,
    use_iouring: Option<bool>,
    use_uring: Option<bool>,
    iouring_queue_depth: usize,
    max_data_transfer_size: i64,
    enable_zero_copy: bool,
    meta_checkpoint_interval_sec: u64,
    meta_idle_quiet_ms: u64,
    meta_enable_periodic: bool,
    load_checkpoint_on_init: bool,
    meta_verify_on_load: bool,
    fdp_enabled: bool,
    fdp_placement_ids: Option<Vec<i32>>,
    #[serde(deserialize_with = "optional_string")]
    fdp_data_placement_policy: String,
    #[serde(deserialize_with = "optional_string")]
    fdp_slot_reuse_policy: String,
    meta_checkpoint_placement_id: Option<i32>,
    num_store_workers: usize,
    num_lookup_workers: usize,
    num_load_workers: usize,
}

fn optional_string<'de, D: Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    Ok(Option::<String>::deserialize(input)?.unwrap_or_default())
}

impl Default for Config {
    fn default() -> Self {
        Self {
            device_path: String::new(),
            capacity_bytes: 0,
            block_align: 4096,
            header_bytes: 4096,
            slot_bytes: 0,
            meta_total_bytes: 256 * 1024 * 1024,
            meta_magic: "LMCIDX01".to_owned(),
            meta_version: 1,
            use_odirect: true,
            use_uring_cmd: false,
            io_engine: String::new(),
            use_iouring: None,
            use_uring: None,
            iouring_queue_depth: 256,
            max_data_transfer_size: 0,
            enable_zero_copy: true,
            meta_checkpoint_interval_sec: 60,
            meta_idle_quiet_ms: 100,
            meta_enable_periodic: true,
            load_checkpoint_on_init: true,
            meta_verify_on_load: true,
            fdp_enabled: false,
            fdp_placement_ids: None,
            fdp_data_placement_policy: String::new(),
            fdp_slot_reuse_policy: String::new(),
            meta_checkpoint_placement_id: None,
            num_store_workers: 2,
            num_lookup_workers: 1,
            num_load_workers: 4,
        }
    }
}

impl Config {
    fn parse(input: &str) -> PyResult<Self> {
        let setup: Value = serde_json::from_str(input)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if setup.get("per_tp_device_paths").is_some() {
            return Err(PyValueError::new_err(
                "per_tp_device_paths is not supported in MP raw_block mode",
            ));
        }
        let mut cfg: Self = serde_json::from_value(setup)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if cfg.device_path.is_empty() {
            return Err(PyValueError::new_err(
                "device_path must be a non-empty string",
            ));
        }
        let align = cfg.block_align;
        if !align.is_power_of_two() || align < 32 {
            return Err(PyValueError::new_err(
                "block_align must be a power of two >= 32",
            ));
        }
        if cfg.slot_bytes <= cfg.header_bytes || !cfg.slot_bytes.is_multiple_of(align) {
            return Err(PyValueError::new_err(
                "slot_bytes must exceed header_bytes and be a multiple of block_align",
            ));
        }
        if cfg.header_bytes < SLOT_HEADER_LEN || !cfg.header_bytes.is_multiple_of(align) {
            return Err(PyValueError::new_err(
                "invalid header_bytes for block_align",
            ));
        }
        if !cfg.meta_total_bytes.is_multiple_of(align as u64) {
            return Err(PyValueError::new_err(
                "meta_total_bytes must be a multiple of block_align",
            ));
        }
        if cfg.capacity_bytes > 0 && cfg.capacity_bytes <= cfg.meta_total_bytes {
            return Err(PyValueError::new_err(
                "capacity_bytes must leave space for at least one slot",
            ));
        }
        if cfg.iouring_queue_depth == 0 {
            return Err(PyValueError::new_err("iouring_queue_depth must be > 0"));
        }

        if cfg.io_engine.is_empty() {
            cfg.io_engine = if cfg.use_iouring == Some(true) || cfg.use_uring == Some(true) {
                "io_uring"
            } else {
                "posix"
            }
            .to_owned();
        }
        cfg.io_engine.make_ascii_lowercase();
        match cfg.io_engine.as_str() {
            "io_uring" => {}
            "posix" if !cfg.use_uring_cmd => {}
            "posix" => {
                return Err(PyValueError::new_err(
                    "use_uring_cmd requires io_uring io_engine",
                ))
            }
            _ => return Err(PyValueError::new_err("io_engine must be posix or io_uring")),
        }

        cfg.validate_placement()?;
        Ok(cfg)
    }

    fn validate_placement(&mut self) -> PyResult<()> {
        if self.fdp_enabled && !self.use_uring_cmd {
            return Err(PyValueError::new_err(
                "fdp_enabled requires use_uring_cmd=true",
            ));
        }
        if let Some(id) = self.meta_checkpoint_placement_id {
            if !self.use_uring_cmd {
                return Err(PyValueError::new_err(
                    "meta_checkpoint_placement_id requires use_uring_cmd=true",
                ));
            }
            if !(1..=u16::MAX as i32).contains(&id) {
                return Err(PyValueError::new_err(
                    "meta_checkpoint_placement_id must be a non-zero 16-bit identifier",
                ));
            }
        }
        if self.fdp_enabled {
            if let Some(ids) = &self.fdp_placement_ids {
                let unique: HashSet<_> = ids.iter().copied().collect();
                if ids.is_empty() || ids.iter().any(|id| !(1..=u16::MAX as i32).contains(id)) {
                    return Err(PyValueError::new_err(
                        "fdp_placement_ids must contain non-zero 16-bit identifiers",
                    ));
                }
                if unique.len() != ids.len() {
                    return Err(PyValueError::new_err(
                        "fdp_placement_ids must not contain duplicates",
                    ));
                }
                if self
                    .meta_checkpoint_placement_id
                    .is_some_and(|id| unique.contains(&id))
                {
                    return Err(PyValueError::new_err(
                        "meta_checkpoint_placement_id must not overlap with fdp_placement_ids",
                    ));
                }
            }
        } else {
            self.fdp_placement_ids = None;
        }

        for (value, field, default, allowed) in [
            (
                &mut self.fdp_data_placement_policy,
                "fdp_data_placement_policy",
                "cache_salt_prefix",
                &["none", "cache_salt_prefix", "cache_salt_rank"][..],
            ),
            (
                &mut self.fdp_slot_reuse_policy,
                "fdp_slot_reuse_policy",
                "pid_affinity",
                &["none", "pid_affinity"][..],
            ),
        ] {
            if value.is_empty() {
                *value = if self.fdp_enabled { default } else { "none" }.to_owned();
            }
            value.make_ascii_lowercase();
            if !allowed.contains(&value.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "{field} must be one of: {}",
                    allowed.join(", ")
                )));
            }
            if value != "none" && !self.fdp_enabled {
                return Err(PyValueError::new_err(format!(
                    "{field} requires fdp_enabled=true"
                )));
            }
        }
        Ok(())
    }

    fn worker_counts(
        &self,
        num_workers: Option<usize>,
        per_op_workers: &HashMap<String, usize>,
    ) -> PyResult<[usize; 4]> {
        let mut lanes = [
            self.num_store_workers,
            self.num_lookup_workers,
            self.num_load_workers,
            1,
        ];
        let names = ["store", "lookup", "retrieve", "delete"];
        if let Some(unknown) = per_op_workers
            .keys()
            .find(|key| !names.contains(&key.as_str()))
        {
            return Err(PyValueError::new_err(format!(
                "unknown per_op_workers lane: {unknown}"
            )));
        }
        for (count, lane) in lanes.iter_mut().zip(names) {
            *count = per_op_workers
                .get(lane)
                .copied()
                .or(num_workers)
                .unwrap_or(*count);
            if *count == 0 {
                return Err(PyValueError::new_err(format!(
                    "{lane} worker count must be > 0"
                )));
            }
        }
        Ok(lanes)
    }
}

enum Record {
    Change(bool, Vec<String>, Option<u64>),
    Done(u64, Outcome),
}

enum Outcome {
    Store(bool, u64),
    Bitmap(Vec<bool>),
    Delete,
}

struct Index {
    entries: BTreeMap<String, Entry>,
    pins: HashMap<String, usize>,
    pending: HashMap<String, bool>, // true when deletion cancelled the write
    readers: HashMap<u64, usize>,
    retired: HashSet<u64>,
    quarantined: HashSet<u64>,
    last_payload_uecc: Option<String>,
    free: BTreeMap<u64, (u64, Option<i32>)>,
    free_by_placement: HashMap<i32, BTreeSet<u64>>,
    release_count: u64,
    affinity_hits: u64,
    affinity_fallbacks: u64,
    placements: HashMap<u64, i32>,
    next_slot: u64,
    max_slots: u64,
    sequence: u64,
    generation: u64,
    persisted: u64,
    dirty_since: Option<Instant>,
    activity: Instant,
    records: VecDeque<Record>,
}

impl Index {
    fn new(max_slots: u64) -> Self {
        Self {
            entries: BTreeMap::new(),
            pins: HashMap::new(),
            pending: HashMap::new(),
            readers: HashMap::new(),
            retired: HashSet::new(),
            quarantined: HashSet::new(),
            last_payload_uecc: None,
            free: BTreeMap::new(),
            free_by_placement: HashMap::new(),
            release_count: 0,
            affinity_hits: 0,
            affinity_fallbacks: 0,
            placements: HashMap::new(),
            next_slot: 0,
            max_slots,
            sequence: 0,
            generation: 0,
            persisted: 0,
            dirty_since: None,
            activity: Instant::now(),
            records: VecDeque::new(),
        }
    }

    fn mark_dirty(&mut self) {
        self.generation += 1;
        self.dirty_since.get_or_insert_with(Instant::now);
    }

    fn take_slot(&mut self, placement: Option<i32>, affinity: bool) -> Option<u64> {
        let preferred = placement
            .filter(|_| affinity)
            .and_then(|id| self.free_by_placement.get(&id))
            .and_then(|slots| slots.last().copied());
        let slot =
            if let Some(released) = preferred.or_else(|| self.free.keys().next_back().copied()) {
                let (slot, prior) = self.free.remove(&released).unwrap();
                if let Some(id) = prior {
                    let releases = self.free_by_placement.get_mut(&id).unwrap();
                    releases.remove(&released);
                    if releases.is_empty() {
                        self.free_by_placement.remove(&id);
                    }
                }
                if affinity && placement.is_some() {
                    if preferred.is_some() {
                        self.affinity_hits += 1;
                    } else {
                        self.affinity_fallbacks += 1;
                    }
                }
                slot
            } else if self.next_slot < self.max_slots {
                let slot = self.next_slot;
                self.next_slot += 1;
                slot
            } else {
                return None;
            };
        if let Some(id) = placement {
            self.placements.insert(slot, id);
        } else {
            self.placements.remove(&slot);
        }
        Some(slot)
    }

    fn recycle(&mut self, slot: u64) {
        if self.quarantined.contains(&slot) {
            return;
        }
        if self.readers.contains_key(&slot) {
            self.retired.insert(slot);
        } else {
            let placement = self.placements.get(&slot).copied();
            let order = self.release_count;
            self.release_count += 1;
            self.free.insert(order, (slot, placement));
            if let Some(id) = placement {
                self.free_by_placement.entry(id).or_default().insert(order);
            }
        }
    }

    fn finish_read(&mut self, slot: u64) {
        if let Some(count) = self.readers.get_mut(&slot) {
            *count -= 1;
            if *count == 0 {
                self.readers.remove(&slot);
                if self.retired.remove(&slot) {
                    self.recycle(slot);
                }
            }
        }
    }

    fn lookup(&mut self, keys: &[String]) -> Vec<bool> {
        keys.iter()
            .map(|key| {
                let hit = self.entries.contains_key(key);
                if hit {
                    *self.pins.entry(key.clone()).or_default() += 1;
                }
                hit
            })
            .collect()
    }

    fn unlock(&mut self, keys: &[String]) {
        for key in keys {
            if let Some(count) = self.pins.get_mut(key) {
                *count -= 1;
                if *count == 0 {
                    self.pins.remove(key);
                }
            }
        }
    }
}

struct Work {
    id: u64,
    keys: Vec<String>,
    kind: Kind,
}

enum Kind {
    Store(Vec<Py<PyAny>>, Vec<Option<i32>>),
    Lookup,
    Load(Vec<Py<PyAny>>),
    Delete,
}

impl Kind {
    fn failed(&self, len: usize) -> Outcome {
        match self {
            Kind::Store(..) => Outcome::Store(false, 0),
            Kind::Lookup | Kind::Load(..) => Outcome::Bitmap(vec![false; len]),
            Kind::Delete => Outcome::Delete,
        }
    }
}

fn fdp_rank_quota(py: Python<'_>, policy: &str) -> usize {
    if policy != "cache_salt_rank" {
        return 0;
    }
    // Use the device runtime selected by LMCache and its process visibility.
    let detected = (|| -> PyResult<usize> {
        let runtime = py.import("lmcache")?.getattr("torch_dev")?;
        if !runtime.call_method0("is_available")?.is_truthy()? {
            return Ok(0);
        }
        let count: isize = runtime.call_method0("device_count")?.extract()?;
        Ok(count.max(0) as usize)
    })();
    detected.unwrap_or_else(|error| {
        eprintln!("RawBlock could not detect the local GPU count: {error}");
        0
    })
}

struct Placement {
    discovered: Vec<(u16, u16)>,
    ids: Vec<i32>,
    assignments: HashMap<String, HashMap<i64, i32>>,
    rank_quota: usize,
    fallback_count: u64,
    fallback_samples: BTreeSet<String>,
}

impl Placement {
    fn assign(&mut self, bucket: &str, rank: i64, per_rank: bool) -> Option<i32> {
        let assigned = self.try_assign(bucket, rank, per_rank);
        if assigned.is_none() {
            if self.fallback_count == 0 {
                eprintln!("RawBlock: no FDP placement for cache salt bucket {bucket:?}; using default placement");
            }
            self.fallback_count += 1;
            if self.fallback_samples.len() < 64 {
                self.fallback_samples.insert(bucket.to_owned());
            }
        }
        assigned
    }

    fn try_assign(&mut self, bucket: &str, rank: i64, per_rank: bool) -> Option<i32> {
        if let Some(current) = self.assignments.get(bucket) {
            if let Some(&id) = current.get(&rank) {
                return Some(id);
            }
            if per_rank && current.len() >= self.rank_quota {
                return None;
            }
        } else if per_rank && self.rank_quota == 0 {
            return None;
        }
        let used: usize = self.assignments.values().map(HashMap::len).sum();
        let id = *self.ids.get(used)?;
        self.assignments
            .entry(bucket.to_owned())
            .or_default()
            .insert(rank, id);
        Some(id)
    }
}

struct Backend {
    device: RawBlockDevice,
    config: Config,
    capacity: u64,
    chunk_limit: usize,
    state: Mutex<Index>,
    placement: Mutex<Placement>,
    checkpoint_lock: Mutex<()>,
    stop_checkpoint: (Mutex<bool>, Condvar),
    event_fd: super::FdGuard,
    object_key_type: Py<PyAny>,
}

impl Backend {
    fn slot(&self, offset: u64) -> u64 {
        (offset - self.config.meta_total_bytes) / self.config.slot_bytes as u64
    }

    fn usable(&self, index: &Index) -> u64 {
        (index.max_slots - index.quarantined.len() as u64) * self.config.slot_bytes as u64
    }

    fn delete(&self, keys: Vec<String>) {
        let mut state = self.state.lock().unwrap();
        let mut removed = Vec::new();
        for key in keys {
            if state.pins.contains_key(&key) {
                continue;
            }
            if let Some(pending) = state.pending.get_mut(&key) {
                *pending = true;
            }
            if let Some(entry) = state.entries.remove(&key) {
                state.recycle(self.slot(entry.offset));
                removed.push(key);
            }
        }
        if !removed.is_empty() {
            state.mark_dirty();
            state
                .records
                .push_back(Record::Change(false, removed, None));
        }
    }

    fn restore(&self, py: Python<'_>) -> PyResult<()> {
        let cfg = &self.config;
        let Some((sequence, payload)) = self.device.read_checkpoint(
            py,
            cfg.meta_total_bytes,
            cfg.meta_magic.as_bytes(),
            cfg.meta_version,
            Some(self.chunk_limit),
        )?
        else {
            return Ok(());
        };
        let doc: Checkpoint = match serde_json::from_slice(payload.as_bytes()) {
            Ok(doc) => doc,
            Err(err) => {
                eprintln!("RawBlock ignoring invalid checkpoint: {err}");
                return Ok(());
            }
        };
        let max_slots = self.state.lock().unwrap().max_slots;
        if doc.version != 1
            || doc.device_path != cfg.device_path
            || doc.block_align != cfg.block_align
            || doc.header_bytes != cfg.header_bytes
            || doc.slot_bytes != cfg.slot_bytes
            || doc.meta_total_bytes != cfg.meta_total_bytes
            || doc.data_base_offset != cfg.meta_total_bytes
            || doc.meta_magic != cfg.meta_magic
            || doc.meta_version != cfg.meta_version
            || doc.next_slot > max_slots
        {
            return Ok(());
        }
        let mut seen = HashSet::new();
        let mut entries = BTreeMap::new();
        let eligible: Vec<_> = doc
            .entries
            .into_iter()
            .filter(|(_, entry)| {
                entry
                    .offset
                    .checked_sub(cfg.meta_total_bytes)
                    .is_some_and(|relative| {
                        relative % cfg.slot_bytes as u64 == 0
                            && self.slot(entry.offset) < doc.next_slot
                            && entry.size > 0
                            && entry.size <= cfg.slot_bytes - cfg.header_bytes
                    })
            })
            .collect();
        let mut valid = vec![true; eligible.len()];
        if cfg.meta_verify_on_load && !eligible.is_empty() {
            if self.device.use_iouring {
                self.verify_uring_headers(py, &eligible, &mut valid)?;
            } else {
                self.verify_posix_headers(py, &eligible, &mut valid)?;
            }
        }
        for ((key, entry), valid) in eligible.into_iter().zip(valid) {
            if valid && seen.insert(self.slot(entry.offset)) {
                entries.insert(key, entry);
            }
        }
        let mut index = self.state.lock().unwrap();
        index.entries = entries;
        index.sequence = sequence;
        index.next_slot = doc.next_slot;
        for slot in (0..doc.next_slot).filter(|slot| !seen.contains(slot)) {
            index.recycle(slot);
        }
        Ok(())
    }

    fn verify_uring_headers(
        &self,
        py: Python<'_>,
        entries: &[(String, Entry)],
        valid: &mut [bool],
    ) -> PyResult<()> {
        let header_bytes = self.config.header_bytes;
        for (batch, valid) in entries.chunks(64).zip(valid.chunks_mut(64)) {
            let headers = batch
                .iter()
                .map(|_| {
                    PyByteArray::new_with(py, header_bytes, |buf| {
                        buf.fill(0);
                        Ok(())
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let results = read_headers_with_retry(batch.len(), |range| {
                self.read_batch(
                    py,
                    batch[range.clone()]
                        .iter()
                        .map(|(_, entry)| entry.offset)
                        .collect(),
                    headers[range.clone()]
                        .iter()
                        .map(|header| header.clone().into_any())
                        .collect(),
                    vec![header_bytes; range.len()],
                )
                .into_iter()
                .map(|(ok, _)| ok)
                .collect()
            });
            for (i, ((key, entry), ok)) in batch.iter().zip(results).enumerate() {
                // These arrays are private and transport I/O has completed.
                valid[i] = ok
                    && unsafe { headers[i].as_bytes() }[..SLOT_HEADER_LEN]
                        == slot_header(key, entry.size);
            }
        }
        Ok(())
    }

    fn verify_posix_headers(
        &self,
        py: Python<'_>,
        entries: &[(String, Entry)],
        valid: &mut [bool],
    ) -> PyResult<()> {
        let header_bytes = self.config.header_bytes;
        let alignment = self.config.block_align;
        let fd = self.device.fd;
        let chunk_len = entries.len().div_ceil(POSIX_RECOVERY_READERS);
        py.allow_threads(|| {
            thread::scope(|scope| {
                let workers: Vec<_> = entries
                    .chunks(chunk_len)
                    .zip(valid.chunks_mut(chunk_len))
                    .map(|(entries, valid)| {
                        scope.spawn(move || -> PyResult<()> {
                            let buffer = AlignedBuf::new(header_bytes, alignment)?;
                            for ((key, entry), valid) in entries.iter().zip(valid) {
                                let read =
                                    pread_into(fd, entry.offset, buffer.as_mut_ptr(), header_bytes);
                                *valid = read.is_ok() && {
                                    // A successful read initialized the whole aligned buffer.
                                    let header = unsafe {
                                        std::slice::from_raw_parts(buffer.as_ptr(), SLOT_HEADER_LEN)
                                    };
                                    header == slot_header(key, entry.size)
                                };
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for worker in workers {
                    worker.join().expect("RawBlock recovery reader panicked")?;
                }
                Ok(())
            })
        })
    }

    fn checkpoint(&self, force: bool) -> PyResult<()> {
        let _writer = self.checkpoint_lock.lock().unwrap();
        let cfg = &self.config;
        let (doc, generation, sequence) = {
            let index = self.state.lock().unwrap();
            if index.generation == index.persisted {
                return Ok(());
            }
            let idle = index.pending.is_empty()
                && index.readers.is_empty()
                && index.activity.elapsed() >= Duration::from_millis(cfg.meta_idle_quiet_ms);
            let overdue = index.dirty_since.is_some_and(|since| {
                since.elapsed() >= Duration::from_secs(cfg.meta_checkpoint_interval_sec.max(1))
            });
            if !force && !idle && !overdue {
                return Ok(());
            }
            let doc = Checkpoint {
                version: 1,
                device_path: cfg.device_path.clone(),
                capacity_bytes: self.capacity,
                block_align: cfg.block_align,
                header_bytes: cfg.header_bytes,
                slot_bytes: cfg.slot_bytes,
                meta_total_bytes: cfg.meta_total_bytes,
                meta_magic: cfg.meta_magic.clone(),
                meta_version: cfg.meta_version,
                data_base_offset: cfg.meta_total_bytes,
                next_slot: index.next_slot,
                entries: index.entries.clone(),
            };
            (doc, index.generation, index.sequence + 1)
        };
        let payload =
            serde_json::to_vec(&doc).map_err(|err| PyValueError::new_err(err.to_string()))?;
        Python::with_gil(|py| {
            self.device.write_checkpoint(
                py,
                cfg.meta_total_bytes,
                cfg.meta_magic.as_bytes(),
                cfg.meta_version,
                sequence,
                &payload,
                cfg.meta_checkpoint_placement_id,
                Some(self.chunk_limit),
            )
        })?;
        let mut index = self.state.lock().unwrap();
        index.sequence = sequence;
        index.persisted = generation;
        index.dirty_since = (generation != index.generation).then(Instant::now);
        Ok(())
    }
}

struct Io<'py> {
    offset: u64,
    buffer: Bound<'py, PyAny>,
    len: usize,
    placement: Option<i32>,
}

impl Backend {
    fn transfers(
        &self,
        py: Python<'_>,
        input: Vec<Io<'_>>,
        write: bool,
    ) -> Vec<(bool, Option<String>)> {
        let align = if self.device.use_odirect || self.device.use_uring_cmd {
            self.config.block_align
        } else {
            1
        };
        let mut outcomes = vec![(true, None); input.len()];
        let mut chunks = Vec::new();
        for (index, item) in input.into_iter().enumerate() {
            let parts = (|| -> PyResult<_> {
                let view = py
                    .import("builtins")?
                    .getattr("memoryview")?
                    .call1((item.buffer,))?
                    .call_method1("cast", ("B",))?;
                let mut parts = Vec::new();
                for start in (0..item.len).step_by(self.chunk_limit) {
                    let logical = (item.len - start).min(self.chunk_limit);
                    let physical = logical.next_multiple_of(align);
                    // Include owned padding if present. The device uses a bounce
                    // buffer when a view doesn't span the physical transfer.
                    let end = start
                        + if self.config.enable_zero_copy {
                            physical
                        } else {
                            logical
                        };
                    let slice = pyo3::types::PySlice::new(py, start as isize, end as isize, 1);
                    parts.push((
                        index,
                        item.offset + start as u64,
                        view.get_item(slice)?,
                        logical,
                        physical,
                        item.placement,
                    ));
                }
                Ok(parts)
            })();
            match parts {
                Ok(parts) => chunks.extend(parts),
                Err(_) => outcomes[index].0 = false,
            }
        }
        if self.device.use_iouring {
            for batch in chunks.chunks(64) {
                let offsets = batch.iter().map(|c| c.1).collect();
                let buffers = batch.iter().map(|c| c.2.clone()).collect();
                let lengths = batch.iter().map(|c| c.4).collect();
                let result = if write {
                    self.device.batched_write(
                        py,
                        offsets,
                        buffers,
                        lengths,
                        Some(batch.iter().map(|c| c.5).collect()),
                        Some(batch.iter().map(|c| c.3).collect()),
                    )
                } else {
                    self.device.batched_read(py, offsets, buffers, lengths)
                }
                .and_then(|id| self.device.wait_iouring_exceptions(py, id));
                match result {
                    Ok((success, errors)) if success.len() == batch.len() => {
                        for ((index, ..), ok) in batch.iter().zip(success) {
                            outcomes[*index].0 &= ok;
                        }
                        if !write {
                            for (failed, error) in errors {
                                if failed < batch.len()
                                    && error.is_instance_of::<super::NvmeUnrecoveredReadError>(py)
                                {
                                    outcomes[batch[failed].0].1 = Some(error.to_string());
                                }
                            }
                        }
                    }
                    _ => {
                        for (index, ..) in batch {
                            outcomes[*index].0 = false;
                        }
                    }
                }
            }
        } else {
            for (index, offset, buffer, logical, physical, _) in chunks {
                let result = if write {
                    self.device.pwrite_from_buffer(
                        py,
                        offset,
                        &buffer,
                        Some(logical),
                        Some(physical),
                    )
                } else {
                    self.device
                        .pread_into(py, offset, &buffer, logical, Some(physical))
                };
                outcomes[index].0 &= result.is_ok();
            }
        }
        outcomes
    }

    fn read_batch(
        &self,
        py: Python<'_>,
        offsets: Vec<u64>,
        buffers: Vec<Bound<'_, PyAny>>,
        lengths: Vec<usize>,
    ) -> Vec<(bool, Option<String>)> {
        let input = offsets
            .into_iter()
            .zip(buffers)
            .zip(lengths)
            .map(|((offset, buffer), len)| Io {
                offset,
                buffer,
                len,
                placement: None,
            })
            .collect();
        self.transfers(py, input, false)
    }

    fn snapshot_metadata(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        size: usize,
    ) -> PyResult<Entry> {
        let metadata = obj.getattr("metadata")?;
        let shape = metadata.getattr("shape")?.extract::<Option<Vec<i64>>>()?;
        let dtype = metadata.getattr("dtype")?;
        let format = metadata.getattr("fmt")?;
        let positions = metadata.getattr("cached_positions")?;
        let cached_positions = if positions.is_none() {
            Value::Null
        } else {
            let text: String = py
                .import("json")?
                .call_method1("dumps", (positions.call_method0("tolist")?,))?
                .extract()?;
            serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))?
        };
        Ok(Entry {
            offset: 0,
            size,
            shape: serde_json::json!(shape),
            dtype: if dtype.is_none() {
                Value::Null
            } else {
                Value::String(dtype.str()?.extract()?)
            },
            fmt: if format.is_none() {
                Value::Null
            } else {
                Value::String(format.getattr("name")?.extract()?)
            },
            cached_positions,
        })
    }

    fn buffer<'py>(&self, obj: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, usize)> {
        let view = obj.getattr("byte_array")?;
        let len = view.len()?;
        if self.config.enable_zero_copy
            && self.device.use_iouring
            && (self.device.use_odirect || self.device.use_uring_cmd)
            && !len.is_multiple_of(self.config.block_align)
        {
            let span = len.next_multiple_of(self.config.block_align);
            let tensor = obj.getattr("raw_tensor")?;
            if !tensor.is_none()
                && tensor.getattr("nbytes")?.extract::<usize>()? >= span
                && obj.call_method0("get_physical_size")?.extract::<usize>()? >= span
            {
                let ptr = obj.getattr("data_ptr")?.extract::<usize>()?;
                if ptr != 0 && ptr.is_multiple_of(self.config.block_align) {
                    // Work owns obj until every submitted transfer completes.
                    // Tensor and allocator bounds both cover the extended view.
                    let raw = unsafe {
                        pyo3::ffi::PyMemoryView_FromMemory(
                            ptr as *mut libc::c_char,
                            span as isize,
                            pyo3::ffi::PyBUF_WRITE,
                        )
                    };
                    let physical = unsafe { Bound::from_owned_ptr_or_err(obj.py(), raw)? };
                    return Ok((physical, len));
                }
            }
        }
        Ok((view, len))
    }

    fn store(&self, keys: &[String], objs: Vec<Py<PyAny>>, placements: &[Option<i32>]) -> Outcome {
        let mut results = vec![false; keys.len()];
        let charged = Python::with_gil(|py| {
            let cfg = &self.config;
            let group_size = if self.device.use_iouring { 64 } else { 1 };
            let invalid_header = PyBytes::new(py, &vec![0; cfg.block_align]).into_any();
            let mut written = Vec::new();
            let mut reserved = HashSet::new();
            let mut duplicates = Vec::new();
            for start in (0..keys.len()).step_by(group_size) {
                let mut invalidations = Vec::new();
                let mut writes = Vec::new();
                let mut items = Vec::new();
                for i in start..(start + group_size).min(keys.len()) {
                    let key = &keys[i];
                    let obj = objs[i].bind(py);
                    let Ok((buffer, size)) = self.buffer(obj) else {
                        continue;
                    };
                    if size == 0 || size > cfg.slot_bytes - cfg.header_bytes {
                        continue;
                    }
                    let Ok(mut entry) = self.snapshot_metadata(py, obj, size) else {
                        continue;
                    };
                    let placement = placements[i];
                    let mut state = self.state.lock().unwrap();
                    if state.entries.contains_key(key) {
                        results[i] = true;
                        continue;
                    }
                    if state.pending.contains_key(key) {
                        if reserved.contains(key.as_str()) {
                            duplicates.push(i);
                        }
                        continue;
                    }
                    let Some(slot) =
                        state.take_slot(placement, cfg.fdp_slot_reuse_policy == "pid_affinity")
                    else {
                        continue;
                    };
                    state.pending.insert(key.clone(), false);
                    reserved.insert(key.as_str());
                    entry.offset = cfg.meta_total_bytes + slot * cfg.slot_bytes as u64;
                    invalidations.push(Io {
                        offset: entry.offset,
                        buffer: invalid_header.clone(),
                        len: cfg.block_align,
                        placement,
                    });
                    writes.push(Io {
                        offset: entry.offset + cfg.header_bytes as u64,
                        buffer,
                        len: size,
                        placement,
                    });
                    items.push((i, slot, entry));
                }
                // An older checkpoint can still name this slot. Clear its magic
                // before touching the payload, even when the index was reset.
                let invalidated = self.transfers(py, invalidations, true);
                let payloads = if invalidated.iter().all(|result| result.0) {
                    self.transfers(py, writes, true)
                } else {
                    vec![(false, None); items.len()]
                };
                let payloads_ok =
                    !self.device.use_iouring || payloads.iter().all(|result| result.0);
                let mut headers = Vec::new();
                let mut header_indices = Vec::new();
                for (item, ((i, _, entry), (payload_ok, _))) in
                    items.iter().zip(payloads).enumerate()
                {
                    if payloads_ok && payload_ok {
                        let header = slot_header(&keys[*i], entry.size);
                        let mut block = vec![0; cfg.header_bytes];
                        block[..SLOT_HEADER_LEN].copy_from_slice(&header);
                        headers.push(Io {
                            offset: entry.offset,
                            buffer: PyBytes::new(py, &block).into_any(),
                            len: block.len(),
                            placement: placements[*i],
                        });
                        header_indices.push(item);
                    }
                }
                let published: HashSet<_> = header_indices
                    .into_iter()
                    .zip(self.transfers(py, headers, true))
                    .filter_map(|(i, (ok, _))| ok.then_some(i))
                    .collect();
                let group_ok = !self.device.use_iouring || published.len() == items.len();
                let mut state = self.state.lock().unwrap();
                for (item, (i, slot, entry)) in items.into_iter().enumerate() {
                    let key = &keys[i];
                    if group_ok && published.contains(&item) {
                        written.push((i, slot, entry));
                    } else {
                        state.pending.remove(key);
                        reserved.remove(key.as_str());
                        state.recycle(slot);
                    }
                }
                state.activity = Instant::now();
            }
            // Publish the task as one batch. Keep entries reserved until this
            // point so deletes, lookups and notifications see the same order.
            let mut state = self.state.lock().unwrap();
            let mut committed = Vec::new();
            for (i, slot, entry) in written {
                let key = &keys[i];
                if state.pending.remove(key) == Some(false) {
                    state.entries.insert(key.clone(), entry);
                    results[i] = true;
                    committed.push(key.clone());
                } else {
                    state.recycle(slot);
                }
            }
            for i in duplicates {
                results[i] = state.entries.contains_key(&keys[i]);
            }
            let charged = committed.len() as u64 * cfg.slot_bytes as u64;
            if !committed.is_empty() {
                state.mark_dirty();
                state
                    .records
                    .push_back(Record::Change(true, committed, None));
            }
            charged
        });
        Outcome::Store(results.into_iter().all(|ok| ok), charged)
    }

    fn load(&self, keys: &[String], objs: Vec<Py<PyAny>>) -> Outcome {
        let mut results = vec![false; keys.len()];
        Python::with_gil(|py| {
            let mut reads = Vec::new();
            let mut items = Vec::new();
            for (i, key) in keys.iter().enumerate() {
                let Ok((buffer, cap)) = self.buffer(objs[i].bind(py)) else {
                    continue;
                };
                let mut state = self.state.lock().unwrap();
                let Some(entry) = state.entries.get(key).cloned() else {
                    continue;
                };
                if cap < entry.size {
                    continue;
                }
                *state.readers.entry(self.slot(entry.offset)).or_default() += 1;
                reads.push(Io {
                    offset: entry.offset + self.config.header_bytes as u64,
                    buffer,
                    len: entry.size,
                    placement: None,
                });
                items.push((i, entry));
            }
            for ((i, entry), (ok, uecc)) in items.into_iter().zip(self.transfers(py, reads, false))
            {
                let key = &keys[i];
                let current = {
                    let mut state = self.state.lock().unwrap();
                    let slot = self.slot(entry.offset);
                    let current = state
                        .entries
                        .get(key)
                        .is_some_and(|current| current.offset == entry.offset);
                    if let Some(error) = uecc.filter(|_| state.quarantined.insert(slot)) {
                        eprintln!(
                            "RawBlock quarantined slot {slot} on {}: {error}",
                            self.config.device_path
                        );
                        state.last_payload_uecc = Some(error);
                        let removed = if current {
                            state.entries.remove(key);
                            state.pins.remove(key);
                            vec![key.clone()]
                        } else {
                            Vec::new()
                        };
                        let capacity = self.usable(&state);
                        state.mark_dirty();
                        state
                            .records
                            .push_back(Record::Change(false, removed, Some(capacity)));
                    }
                    state.finish_read(slot);
                    state.activity = Instant::now();
                    current
                };
                if ok && current && self.restore_positions(py, objs[i].bind(py), &entry).is_ok() {
                    results[i] = true;
                }
            }
        });
        Outcome::Bitmap(results)
    }

    fn restore_positions(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        entry: &Entry,
    ) -> PyResult<()> {
        let positions = if entry.cached_positions.is_null() {
            py.None()
        } else {
            let list = py
                .import("json")?
                .call_method1("loads", (entry.cached_positions.to_string(),))?;
            let torch = py.import("torch")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", torch.getattr("long")?)?;
            torch
                .getattr("tensor")?
                .call((list,), Some(&kwargs))?
                .unbind()
        };
        obj.getattr("metadata")?
            .setattr("cached_positions", positions)
    }
}

fn encode_keys(py: Python<'_>, keys: &[Py<PyAny>]) -> PyResult<Vec<String>> {
    keys.iter().map(|key| encode_key(key.bind(py))).collect()
}

impl Backend {
    fn decode<'py>(&self, py: Python<'py>, keys: Vec<String>) -> Vec<Bound<'py, PyAny>> {
        let object_key_type = self.object_key_type.bind(py);
        keys.into_iter()
            .filter_map(|key| decode_key(object_key_type, &key).ok())
            .collect()
    }

    fn complete(&self, id: u64, outcome: Outcome) {
        self.state
            .lock()
            .unwrap()
            .records
            .push_back(Record::Done(id, outcome));
        self.signal();
    }

    fn signal(&self) {
        while unsafe { libc::eventfd_write(self.event_fd.fd, 1) } == -1
            && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
        {}
    }
}

struct Lane {
    submit: mpsc::Sender<Work>,
    workers: Vec<JoinHandle<()>>,
}

impl Lane {
    fn start(backend: &Arc<Backend>, count: usize) -> Self {
        let (submit, queue) = mpsc::channel::<Work>();
        let queue = Arc::new(Mutex::new(queue));
        let workers = (0..count)
            .map(|_| {
                let queue = queue.clone();
                let backend = backend.clone();
                thread::spawn(move || loop {
                    let work = queue.lock().unwrap().recv();
                    let Ok(Work { id, keys, kind }) = work else {
                        break;
                    };
                    let unavailable = backend.device.worker_error().is_some();
                    let result = match kind {
                        Kind::Store(objs, placements) if !unavailable => {
                            backend.store(&keys, objs, &placements)
                        }
                        Kind::Lookup if !unavailable => {
                            Outcome::Bitmap(backend.state.lock().unwrap().lookup(&keys))
                        }
                        Kind::Load(objs) if !unavailable => backend.load(&keys, objs),
                        Kind::Delete => {
                            backend.delete(keys);
                            Outcome::Delete
                        }
                        kind => kind.failed(keys.len()),
                    };
                    backend.complete(id, result);
                })
            })
            .collect();
        Self { submit, workers }
    }

    fn drain(self) {
        drop(self.submit);
        for thread in self.workers {
            let _ = thread.join();
        }
    }
}

struct Running {
    backend: Arc<Backend>,
    lanes: [Lane; 4],
    checkpoint_worker: Option<JoinHandle<()>>,
}

impl Running {
    fn close(self) {
        let (stop, wake) = &self.backend.stop_checkpoint;
        *stop.lock().unwrap() = true;
        wake.notify_one();
        if let Some(worker) = self.checkpoint_worker {
            let _ = worker.join();
        }
        for lane in self.lanes {
            lane.drain();
        }
        if let Err(err) = self.backend.checkpoint(true) {
            eprintln!("RawBlock checkpoint failed during close: {err}");
        }
    }
}

#[pyclass]
pub(super) struct RawBlockConnector {
    running: Option<Running>,
    closed_status: Option<Py<PyDict>>,
    next_id: std::sync::atomic::AtomicU64,
}

impl RawBlockConnector {
    fn running(&self) -> PyResult<&Running> {
        self.running
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("RawBlock connector is closed"))
    }

    fn submit(&self, lane: usize, keys: Vec<String>, kind: Kind) -> PyResult<u64> {
        if keys.is_empty() {
            return Err(PyValueError::new_err("keys must be non-empty"));
        }
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let running = self.running()?;
        if running.backend.device.worker_error().is_some() && !matches!(kind, Kind::Delete) {
            running.backend.complete(id, kind.failed(keys.len()));
        } else {
            running.lanes[lane]
                .submit
                .send(Work { id, keys, kind })
                .map_err(|_| PyRuntimeError::new_err("RawBlock worker stopped"))?;
        }
        Ok(id)
    }
}

#[pymethods]
impl RawBlockConnector {
    #[new]
    #[pyo3(signature = (setup_config, l1=None, num_workers=None, per_op_workers=None))]
    fn new(
        py: Python<'_>,
        setup_config: &str,
        l1: Option<(usize, usize, usize)>,
        num_workers: Option<usize>,
        per_op_workers: Option<HashMap<String, usize>>,
    ) -> PyResult<Self> {
        let cfg = Config::parse(setup_config)?;
        let object_key_type = py
            .import("lmcache.v1.distributed.api")?
            .getattr("ObjectKey")?
            .unbind();
        let worker_counts = cfg.worker_counts(num_workers, &per_op_workers.unwrap_or_default())?;
        let align = cfg.block_align;
        let meta_len = cfg.meta_total_bytes;
        if (cfg.use_odirect || cfg.use_uring_cmd)
            && l1.is_some_and(|(_, _, l1_align)| l1_align < align)
        {
            return Err(PyValueError::new_err(
                "raw_block requires l1_align_bytes >= block_align for direct I/O",
            ));
        }
        let device = RawBlockDevice::new_internal(
            cfg.device_path.clone(),
            true,
            cfg.use_odirect && !cfg.use_uring_cmd,
            align,
            cfg.io_engine == "io_uring",
            cfg.use_uring_cmd,
            Some(cfg.io_engine.clone()),
            cfg.iouring_queue_depth,
        )?;
        super::checkpoint::CheckpointLayout::new(
            meta_len,
            align,
            cfg.meta_magic
                .as_bytes()
                .try_into()
                .map_err(|_| PyValueError::new_err("checkpoint magic must be eight bytes"))?,
            cfg.meta_version,
        )?;
        let capacity = if cfg.capacity_bytes == 0 {
            device.size
        } else {
            cfg.capacity_bytes.min(device.size)
        };
        let slots = capacity.saturating_sub(meta_len) / cfg.slot_bytes as u64;
        if slots == 0 || meta_len > device.size {
            return Err(PyValueError::new_err(
                "raw block capacity too small for a data slot",
            ));
        }
        let chunk_limit = if cfg.max_data_transfer_size > 0 {
            cfg.max_data_transfer_size as usize
        } else if cfg.use_uring_cmd {
            nvme_transfer_limit(&cfg.device_path, align)?
        } else {
            (1024 * 1024_usize).max(align)
        };
        if !chunk_limit.is_multiple_of(align) {
            return Err(PyValueError::new_err(
                "transfer limit must align to block size",
            ));
        }
        if device.use_iouring && cfg.enable_zero_copy {
            if let Some((address, size)) =
                l1.map(|(ptr, size, _)| (ptr, size)).filter(|(ptr, size)| {
                    *ptr > 0
                        && ptr.is_multiple_of(align)
                        && *size > 0
                        && size.is_multiple_of(align)
                        && ptr.checked_add(*size).is_some()
                })
            {
                let max_region = (1usize << 30).max(align);
                let offsets = (0..size).step_by(max_region);
                let (ptrs, lengths): (Vec<_>, Vec<_>) = offsets
                    .map(|start| (address + start, (size - start).min(max_region)))
                    .unzip();
                if let Err(err) = device.register_fixed_buffers(ptrs, lengths) {
                    eprintln!("RawBlock: using ordinary I/O after fixed buffer registration failed: {err}");
                }
            }
        }
        let discovered = if cfg.fdp_enabled {
            device.fetch_fdp_status()?
        } else {
            Vec::new()
        };
        let reported: Vec<_> = discovered
            .iter()
            .map(|(id, _)| i32::from(*id))
            .filter(|id| *id != 0)
            .collect();
        let ids = if cfg.fdp_enabled {
            if cfg
                .meta_checkpoint_placement_id
                .is_some_and(|id| !reported.contains(&id))
            {
                return Err(PyRuntimeError::new_err(
                    "metadata placement identifier not reported by device",
                ));
            }
            let ids = cfg.fdp_placement_ids.clone().unwrap_or_else(|| {
                reported
                    .iter()
                    .copied()
                    .filter(|id| Some(*id) != cfg.meta_checkpoint_placement_id)
                    .collect()
            });
            if ids.is_empty()
                || ids.iter().any(|id| {
                    !reported.contains(id) || Some(*id) == cfg.meta_checkpoint_placement_id
                })
            {
                return Err(PyRuntimeError::new_err(
                    "no valid FDP data placement identifiers",
                ));
            }
            ids
        } else {
            Vec::new()
        };
        let rank_quota = fdp_rank_quota(py, &cfg.fdp_data_placement_policy);
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let backend = Arc::new(Backend {
            event_fd: super::FdGuard::new(fd),
            device,
            capacity,
            chunk_limit,
            state: Mutex::new(Index::new(slots)),
            config: cfg,
            placement: Mutex::new(Placement {
                discovered,
                ids,
                assignments: HashMap::new(),
                rank_quota,
                fallback_count: 0,
                fallback_samples: BTreeSet::new(),
            }),
            checkpoint_lock: Mutex::new(()),
            stop_checkpoint: (Mutex::new(false), Condvar::new()),
            object_key_type,
        });
        if backend.config.load_checkpoint_on_init {
            backend.restore(py)?;
        }
        let cfg = &backend.config;
        let lanes = worker_counts.map(|count| Lane::start(&backend, count));
        let checkpoint_worker = cfg.meta_enable_periodic.then(|| {
            let backend = backend.clone();
            thread::spawn(move || {
                let (stop, wake) = &backend.stop_checkpoint;
                let interval =
                    Duration::from_secs(backend.config.meta_checkpoint_interval_sec.max(1));
                loop {
                    let (stopped, _) = wake
                        .wait_timeout_while(stop.lock().unwrap(), interval, |stop| !*stop)
                        .unwrap();
                    if *stopped {
                        break;
                    }
                    drop(stopped);
                    if let Err(err) = backend.checkpoint(false) {
                        eprintln!("RawBlock checkpoint failed: {err}");
                    }
                }
            })
        });
        Ok(Self {
            running: Some(Running {
                backend,
                lanes,
                checkpoint_worker,
            }),
            next_id: std::sync::atomic::AtomicU64::new(0),
            closed_status: None,
        })
    }

    fn event_fd(&self) -> PyResult<i32> {
        Ok(self.running()?.backend.event_fd.fd)
    }

    fn submit_batch_set(
        &self,
        py: Python<'_>,
        keys: Vec<Py<PyAny>>,
        objs: Vec<Py<PyAny>>,
    ) -> PyResult<u64> {
        if keys.len() != objs.len() {
            return Err(PyValueError::new_err(
                "keys and objects must have the same length",
            ));
        }
        let backend = &self.running()?.backend;
        let encoded = encode_keys(py, &keys)?;
        let mut placements = vec![None; keys.len()];
        let policy = backend.config.fdp_data_placement_policy.as_str();
        if backend.config.fdp_enabled && policy != "none" {
            for (placement, key) in placements.iter_mut().zip(keys) {
                let key = key.bind(py);
                let salt: String = key
                    .getattr("cache_salt")?
                    .call_method0("casefold")?
                    .extract()?;
                let Some((bucket, _)) = salt.split_once(':') else {
                    continue;
                };
                if !bucket.is_empty() {
                    let per_rank = policy == "cache_salt_rank";
                    let rank = if per_rank {
                        key.getattr("kv_rank")?.extract::<i64>()? & 255
                    } else {
                        0
                    };
                    *placement = backend
                        .placement
                        .lock()
                        .unwrap()
                        .assign(bucket, rank, per_rank);
                }
            }
        }
        self.submit(0, encoded, Kind::Store(objs, placements))
    }

    fn submit_batch_exists(&self, py: Python<'_>, keys: Vec<Py<PyAny>>) -> PyResult<u64> {
        self.submit(1, encode_keys(py, &keys)?, Kind::Lookup)
    }

    fn submit_batch_get(
        &self,
        py: Python<'_>,
        keys: Vec<Py<PyAny>>,
        objs: Vec<Py<PyAny>>,
    ) -> PyResult<u64> {
        if keys.len() != objs.len() {
            return Err(PyValueError::new_err(
                "keys and objects must have the same length",
            ));
        }
        self.submit(2, encode_keys(py, &keys)?, Kind::Load(objs))
    }

    fn submit_batch_delete(&self, py: Python<'_>, keys: Vec<Py<PyAny>>) -> PyResult<u64> {
        self.submit(3, encode_keys(py, &keys)?, Kind::Delete)
    }

    fn submit_unlock(&self, py: Python<'_>, keys: Vec<Py<PyAny>>) -> PyResult<()> {
        let backend = &self.running()?.backend;
        let keys = encode_keys(py, &keys)?;
        backend.state.lock().unwrap().unlock(&keys);
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn inventory<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(u64, Vec<Bound<'py, PyAny>>, Vec<usize>)> {
        let backend = &self.running()?.backend;
        let (capacity, keys) = {
            let state = backend.state.lock().unwrap();
            let mut keys: BTreeSet<_> = state.entries.keys().cloned().collect();
            // Subscribers see the index as of the last drain. Pending events
            // will reach them through the ordinary notification path.
            for record in state.records.iter().rev() {
                if let Record::Change(stored, changed_keys, _) = record {
                    for key in changed_keys {
                        if *stored {
                            keys.remove(key);
                        } else {
                            keys.insert(key.clone());
                        }
                    }
                }
            }
            (backend.usable(&state), keys.into_iter().collect())
        };
        let keys = backend.decode(py, keys);
        let sizes = vec![backend.config.slot_bytes; keys.len()];
        Ok((capacity, keys, sizes))
    }

    #[allow(clippy::type_complexity)]
    fn drain_completions(
        &self,
        py: Python<'_>,
        notify_stored: &Bound<'_, PyAny>,
        notify_deleted: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(u64, bool, &'static str, Py<PyAny>)>> {
        let backend = &self.running()?.backend;
        let mut counter = 0;
        while unsafe { libc::eventfd_read(backend.event_fd.fd, &mut counter) } == -1
            && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
        {}
        let records = std::mem::take(&mut backend.state.lock().unwrap().records);
        let mut results = Vec::new();
        for record in records {
            let notified = match record {
                Record::Change(stored, keys, capacity) => {
                    let keys = backend.decode(py, keys);
                    let sizes = vec![backend.config.slot_bytes; keys.len()];
                    match (stored, capacity) {
                        (true, _) => notify_stored.call1((keys, sizes)),
                        (false, Some(bytes)) => notify_deleted.call1((keys, sizes, bytes)),
                        (false, None) => notify_deleted.call1((keys, sizes)),
                    }
                }
                Record::Done(id, outcome) => {
                    let (ok, result) = match outcome {
                        Outcome::Store(ok, bytes) => {
                            (ok, bytes.into_pyobject(py)?.into_any().unbind())
                        }
                        Outcome::Bitmap(bitmap) => {
                            (true, bitmap.into_pyobject(py)?.into_any().unbind())
                        }
                        Outcome::Delete => (true, py.None()),
                    };
                    results.push((id, ok, "", result));
                    continue;
                }
            };
            if let Err(error) = notified {
                error.write_unraisable(py, None);
            }
        }
        Ok(results)
    }

    fn report_status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(status) = &self.closed_status {
            return status.bind(py).copy();
        }
        let backend = &self.running()?.backend;
        let state = backend.state.lock().unwrap();
        let placement = backend.placement.lock().unwrap();
        let status = PyDict::new(py);
        let core = PyDict::new(py);
        let error = backend.device.worker_error();
        status.set_item("is_healthy", error.is_none())?;
        status.set_item("fdp_enabled", backend.config.fdp_enabled)?;
        status.set_item("fdp_placement_ids", placement.ids.clone())?;
        status.set_item("fdp_discovered_status", placement.discovered.clone())?;
        let ranks = &backend.config.fdp_data_placement_policy == "cache_salt_rank";
        let buckets: HashMap<_, _> = if ranks {
            HashMap::new()
        } else {
            placement
                .assignments
                .iter()
                .map(|(bucket, ids)| (bucket, ids[&0]))
                .collect()
        };
        status.set_item("fdp_cache_salt_bucket_separator", ":")?;
        status.set_item("fdp_cache_salt_bucket_placements", buckets)?;
        status.set_item(
            "fdp_cache_salt_rank_placements",
            if ranks {
                placement.assignments.clone()
            } else {
                HashMap::new()
            },
        )?;
        status.set_item("fdp_cache_salt_fallback_count", placement.fallback_count)?;
        status.set_item(
            "fdp_cache_salt_fallback_buckets",
            placement.fallback_samples.iter().collect::<Vec<_>>(),
        )?;
        status.set_item(
            "fdp_cache_salt_rank_max_placements_per_bucket",
            placement.rank_quota,
        )?;
        status.set_item(
            "fdp_data_placement_policy",
            &backend.config.fdp_data_placement_policy,
        )?;
        status.set_item(
            "fdp_slot_reuse_policy",
            &backend.config.fdp_slot_reuse_policy,
        )?;
        core.set_item("is_healthy", error.is_none())?;
        core.set_item("worker_error", error)?;
        core.set_item("metadata_seq", state.sequence)?;
        core.set_item("usable_capacity_bytes", backend.usable(&state))?;
        core.set_item("indexed_key_count", state.entries.len())?;
        core.set_item("quarantined_slot_count", state.quarantined.len())?;
        core.set_item("io_engine", &backend.config.io_engine)?;
        core.set_item("device_path", &backend.config.device_path)?;
        core.set_item("block_align", backend.config.block_align)?;
        core.set_item("header_bytes", backend.config.header_bytes)?;
        core.set_item("meta_total_bytes", backend.config.meta_total_bytes)?;
        core.set_item("use_odirect", backend.config.use_odirect)?;
        core.set_item("use_uring_cmd", backend.config.use_uring_cmd)?;
        core.set_item("enable_zero_copy", backend.config.enable_zero_copy)?;
        core.set_item("locked_key_count", state.pins.len())?;
        core.set_item("inflight_key_count", state.pending.len())?;
        core.set_item("free_slot_count", state.free.len())?;
        core.set_item("next_slot", state.next_slot)?;
        core.set_item("max_slots", state.max_slots)?;
        core.set_item("metadata_dirty_total", state.generation)?;
        core.set_item("metadata_persisted", state.persisted)?;
        core.set_item(
            "fdp_slot_affinity_enabled",
            backend.config.fdp_slot_reuse_policy == "pid_affinity",
        )?;
        core.set_item("fdp_slot_affinity_hit_count", state.affinity_hits)?;
        core.set_item("fdp_slot_affinity_fallback_count", state.affinity_fallbacks)?;
        core.set_item("slot_bytes", backend.config.slot_bytes)?;
        core.set_item("last_payload_uecc", &state.last_payload_uecc)?;
        let (registered, registered_bytes) = backend.device.fixed_buffer_status();
        core.set_item("fixed_buffers_registered", registered)?;
        core.set_item("fixed_buffer_registered_bytes", registered_bytes)?;
        status.set_item("core", core)?;
        Ok(status)
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.running.is_some() {
            let status = self.report_status(py)?;
            let core = status.get_item("core")?.unwrap();
            status.set_item("is_healthy", false)?;
            core.set_item("is_healthy", false)?;
            core.set_item("fixed_buffers_registered", false)?;
            core.set_item("fixed_buffer_registered_bytes", 0)?;
            self.closed_status = Some(status.unbind());
            let running = self.running.take().unwrap();
            py.allow_threads(|| running.close());
        }
        Ok(())
    }
}

impl Drop for RawBlockConnector {
    fn drop(&mut self) {
        if let Some(running) = self.running.take() {
            Python::with_gil(|py| {
                py.allow_threads(|| running.close());
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_retries_only_failed_header_reads_individually() {
        let mut reads = Vec::new();
        let recovered = read_headers_with_retry(3, |range| {
            reads.push(range.clone());
            match (range.start, range.end) {
                (0, 3) => vec![false, true, false],
                (0, 1) => vec![true],
                (2, 3) => vec![false],
                _ => panic!("unexpected recovery read {range:?}"),
            }
        });
        assert_eq!(reads, [0..3, 0..1, 2..3]);
        assert_eq!(recovered, [true, true, false]);
    }

    fn parse_setup(mut keys: serde_json::Value) -> PyResult<Config> {
        keys["device_path"] = serde_json::json!("/dev/null");
        keys["slot_bytes"] = serde_json::json!(65536);
        Config::parse(&keys.to_string())
    }

    #[test]
    fn setup_uses_native_defaults_and_accepts_legacy_engine_flags() {
        use serde_json::json;

        let defaults = parse_setup(json!({})).unwrap();
        assert_eq!(defaults.io_engine, "posix");
        assert_eq!(defaults.meta_magic, "LMCIDX01");
        assert_eq!(defaults.meta_total_bytes, 256 * 1024 * 1024);
        assert_eq!(
            defaults.worker_counts(None, &HashMap::new()).unwrap(),
            [2, 1, 4, 1]
        );
        let overrides = HashMap::from([("retrieve".to_owned(), 2)]);
        assert_eq!(
            defaults.worker_counts(Some(3), &overrides).unwrap(),
            [3, 3, 2, 3]
        );

        for key in ["use_iouring", "use_uring"] {
            let cfg = parse_setup(json!({key: true})).unwrap();
            assert_eq!(cfg.io_engine, "io_uring");
        }
        let explicit = parse_setup(json!({"io_engine": "POSIX", "use_iouring": true})).unwrap();
        assert_eq!(explicit.io_engine, "posix");
    }

    #[test]
    fn setup_checks_alignment_engine_and_fdp_before_opening_device() {
        use serde_json::json;

        for invalid in [
            json!({"block_align": 4095}),
            json!({"iouring_queue_depth": 0}),
            json!({"io_engine": "uring"}),
            json!({"use_uring_cmd": true}),
            json!({"fdp_enabled": true}),
            json!({"fdp_slot_reuse_policy": "pid_affinity"}),
            json!({"meta_checkpoint_placement_id": 1}),
            json!({"io_engine": "io_uring", "use_uring_cmd": true, "meta_checkpoint_placement_id": 0}),
            json!({"io_engine": "io_uring", "use_uring_cmd": true, "fdp_enabled": true,
                   "fdp_placement_ids": [1, 2], "meta_checkpoint_placement_id": 2}),
        ] {
            assert!(parse_setup(invalid.clone()).is_err(), "{invalid}");
        }
        let fdp = parse_setup(json!({
            "io_engine": "io_uring", "use_uring_cmd": true, "fdp_enabled": true,
            "fdp_placement_ids": [1, 2], "meta_checkpoint_placement_id": 7,
        }))
        .unwrap();
        assert_eq!(fdp.fdp_data_placement_policy, "cache_salt_prefix");
        assert_eq!(fdp.fdp_slot_reuse_policy, "pid_affinity");
    }

    #[test]
    fn deleted_slot_waits_for_readers_and_keeps_runtime_placement() {
        let mut index = Index::new(2);
        assert_eq!(index.take_slot(Some(7), true), Some(0));
        assert_eq!(index.take_slot(Some(8), true), Some(1));
        index.readers.insert(0, 2);
        index.recycle(0);
        index.recycle(1);
        index.finish_read(0);
        assert_eq!(index.take_slot(Some(7), true), Some(1));
        assert_eq!(index.take_slot(Some(7), true), None);
        index.finish_read(0);
        index.recycle(1);
        assert_eq!(index.take_slot(Some(7), true), Some(1));
        assert_eq!(index.take_slot(Some(7), true), Some(0));
    }

    #[test]
    fn rank_quota_uses_lmcache_runtime_only_for_rank_placement() {
        use pyo3::types::PyModule;

        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let fake = PyModule::from_code(
                py,
                cr#"from types import SimpleNamespace
calls = []
def count():
    calls.append("count")
    return 2
def fail():
    calls.append("fail")
    raise RuntimeError("probe unavailable")
torch_dev = SimpleNamespace(is_available=lambda: True, device_count=count)
"#,
                c"",
                c"raw_block_rank_test",
            )
            .unwrap();
            let modules = py.import("sys").unwrap().getattr("modules").unwrap();
            let original = modules.get_item("lmcache").ok();
            modules.set_item("lmcache", &fake).unwrap();
            let prefix = fdp_rank_quota(py, "cache_salt_prefix");
            let rank = fdp_rank_quota(py, "cache_salt_rank");
            let runtime = fake.getattr("torch_dev").unwrap();
            runtime
                .setattr("device_count", fake.getattr("fail").unwrap())
                .unwrap();
            let failed = fdp_rank_quota(py, "cache_salt_rank");
            let unavailable = py.eval(c"lambda: False", None, None).unwrap();
            runtime.setattr("is_available", unavailable).unwrap();
            let no_device = fdp_rank_quota(py, "cache_salt_rank");
            if let Some(original) = original {
                modules.set_item("lmcache", original).unwrap();
            } else {
                modules.del_item("lmcache").unwrap();
            }
            assert_eq!([prefix, rank, failed, no_device], [0, 2, 0, 0]);
            let calls: Vec<String> = fake.getattr("calls").unwrap().extract().unwrap();
            assert_eq!(calls, ["count", "fail"]);
        });
    }

    #[test]
    fn rank_placement_is_stable_and_fallback_is_bounded() {
        let mut placements = Placement {
            discovered: vec![],
            ids: vec![7, 9],
            assignments: HashMap::new(),
            rank_quota: 1,
            fallback_count: 0,
            fallback_samples: BTreeSet::new(),
        };
        assert_eq!(placements.assign("tenant", 0, true), Some(7));
        assert_eq!(placements.assign("tenant", 1, true), None);
        assert_eq!(placements.assign("tenant", 0, true), Some(7));
        assert_eq!(placements.assign("other", 1, true), Some(9));
        for i in 0..68 {
            assert_eq!(placements.assign(&format!("unassigned-{i}"), 0, true), None);
        }
        assert_eq!(placements.fallback_count, 69);
        assert_eq!(placements.fallback_samples.len(), 64);
    }
}
