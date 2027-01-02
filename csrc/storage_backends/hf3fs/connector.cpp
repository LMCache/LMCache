// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText:Copyright (c) 2026 Samsung Electronics Co., Ltd.

#include "connector.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits.h>
#include <random>
#include <stdexcept>
#include <sstream>
#include <system_error>
#include <thread>

#include "../keys.h"

namespace lmcache {
namespace connector {

/**
 * Construct a new Hf3fsConnector.
 *
 * Validates:
 * - mount_point is a valid 3FS path (via hf3fs_extract_mount_point)
 * - Each base_path is a subdirectory of mount_point
 * - Parameters are within valid ranges
 */
Hf3fsConnector::Hf3fsConnector(std::string mount_point, std::string base_paths,
                               int num_workers, int ior_entries, int io_depth,
                               int numa_id, size_t iov_size, int time_out,
                               bool enable_key_buffer, bool shard_dirs,
                               WorkerPoolConfig worker_pool_config)
    : ConnectorBase(num_workers, std::move(worker_pool_config)),
      mount_point_(std::move(mount_point)),
      ior_entries_(ior_entries),
      io_depth_(io_depth),
      numa_id_(numa_id),
      iov_size_(iov_size),
      time_out_(time_out),
      buffer_enabled_(enable_key_buffer),
      shard_dirs_(shard_dirs) {
  // Debug print worker pool configuration
  fprintf(stderr,
          "[LMCache HF3FS] Worker pool: num_workers=%d, "
          "per_op_workers={",
          num_workers_);
  for (const auto& [key, count] : worker_pool_config_.per_op_workers) {
    fprintf(stderr, "%s=\"%d\"", key.c_str(), count);
  }
  fprintf(stderr, "}\n");

  // Validate mount_point using 3FS SDK
  char mount_point_buf[PATH_MAX];
  int ret = hf3fs_extract_mount_point(mount_point_buf, sizeof(mount_point_buf),
                                      mount_point_.c_str());
  if (ret < 0) {
    throw std::runtime_error("hf3fs_extract_mount_point failed: '" +
                             mount_point_ + "' is not a valid 3FS path");
  }
  if (ret > static_cast<int>(sizeof(mount_point_buf))) {
    throw std::runtime_error("Mount point path too long: '" + mount_point_ +
                             "'");
  }

  std::string extracted(mount_point_buf);
  if (extracted != mount_point_) {
    throw std::runtime_error("Mount point mismatch: config='" + mount_point_ +
                             "', extracted='" + extracted + "'");
  }

  // Parse comma-separated base_paths
  std::stringstream ss(base_paths);
  std::string path;
  while (std::getline(ss, path, ',')) {
    // Trim whitespace
    path.erase(0, path.find_first_not_of(" \t"));
    path.erase(path.find_last_not_of(" \t") + 1);
    if (!path.empty()) {
      base_paths_.push_back(path);
    }
  }

  if (base_paths_.empty()) {
    throw std::runtime_error("No valid base_paths provided");
  }

  // Validate each base_path is a subdirectory of mount_point
  for (const auto& bp : base_paths_) {
    if (bp.find(mount_point_) != 0) {
      throw std::runtime_error("base_path '" + bp +
                               "' is not a subdirectory of mount_point '" +
                               mount_point_ + "'");
    }
  }

  if (buffer_enabled_) {
    fprintf(stderr, "[LMCache HF3FS] Buffer enabled, begin scan...\n");
    auto t0 = std::chrono::high_resolution_clock::now();
    scan_and_build_buffer_();
    auto t1 = std::chrono::high_resolution_clock::now();
    auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    fprintf(stderr,
            "[LMCache HF3FS] End of scan, scanned %zu keys from %zu "
            "base_path(s), elapsed %ld ms\n",
            key_buffer_.size(), base_paths_.size(), elapsed_ms);
  } else {
    fprintf(stderr, "[LMCache HF3FS] Buffer disabled\n");
  }

  // IMPORTANT: start worker threads at the END of the constructor
  start_workers();
}

/**
 * Initialize read Ior (I/O ring).
 *
 * @param ior Ior structure to initialize
 * @throws std::runtime_error if hf3fs_iorcreate4 fails
 */
void Hf3fsConnector::init_read_ior(hf3fs_ior& ior) {
  int ret = hf3fs_iorcreate4(&ior, mount_point_.c_str(), ior_entries_,
                             true,  // for_read=true
                             io_depth_,
                             time_out_,  // timeout (ms)
                             numa_id_,
                             0);  // flags
  if (ret < 0) {
    throw std::runtime_error("hf3fs_iorcreate4 (read) failed: " +
                             std::to_string(-ret));
  }
}

/**
 * Initialize write Ior (I/O ring).
 *
 * @param ior Ior structure to initialize
 * @throws std::runtime_error if hf3fs_iorcreate4 fails
 */
void Hf3fsConnector::init_write_ior(hf3fs_ior& ior) {
  int ret = hf3fs_iorcreate4(&ior, mount_point_.c_str(), ior_entries_,
                             false,  // for_read=false
                             io_depth_,
                             time_out_,  // timeout (ms)
                             numa_id_,
                             0);  // flags
  if (ret < 0) {
    throw std::runtime_error("hf3fs_iorcreate4 (write) failed: " +
                             std::to_string(-ret));
  }
}

/**
 * Initialize read Iov (I/O buffer).
 *
 * @param iov Iov structure to initialize
 * @throws std::runtime_error if hf3fs_iovcreate fails
 */
void Hf3fsConnector::init_read_iov(hf3fs_iov& iov) {
  int ret = hf3fs_iovcreate(&iov, mount_point_.c_str(), iov_size_,
                            0,  // block_size
                            numa_id_);
  if (ret < 0) {
    throw std::runtime_error("hf3fs_iovcreate (read) failed: " +
                             std::to_string(-ret));
  }
  // 3FS FUSE has mapped the buffer by now. Without the unlink, its /dev/shm
  // file is removed only by hf3fs_iovdestroy and outlives a SIGKILL.
  hf3fs_iovunlink(&iov);
}

/**
 * Initialize write Iov (I/O buffer).
 *
 * @param iov Iov structure to initialize
 * @throws std::runtime_error if hf3fs_iovcreate fails
 */
void Hf3fsConnector::init_write_iov(hf3fs_iov& iov) {
  int ret = hf3fs_iovcreate(&iov, mount_point_.c_str(), iov_size_,
                            0,  // block_size
                            numa_id_);
  if (ret < 0) {
    throw std::runtime_error("hf3fs_iovcreate (write) failed: " +
                             std::to_string(-ret));
  }
  // See init_read_iov.
  hf3fs_iovunlink(&iov);
}

/**
 * Create a new per-thread connection.
 *
 * Initializes:
 * - Read Ior and Iov
 * - Write Ior and Iov
 * - File descriptors (initialized to -1)
 *
 * @return WorkerHf3fsConn Initialized connection structure
 */
WorkerHf3fsConn Hf3fsConnector::create_connection() {
  WorkerHf3fsConn conn;

  // Initialize read Ior
  init_read_ior(conn.read_ior);
  conn.read_ior_initialized = true;

  // Initialize write Ior
  init_write_ior(conn.write_ior);
  conn.write_ior_initialized = true;

  // Initialize read Iov
  init_read_iov(conn.read_iov);
  conn.read_iov_initialized = true;

  // Initialize write Iov
  init_write_iov(conn.write_iov);
  conn.write_iov_initialized = true;

  // File descriptors start uninitialized
  conn.fd = -1;

  return conn;
}

/**
 * Open a file for read or write.
 *
 * Steps:
 * 1. Open file with appropriate flags (O_RDONLY or O_WRONLY|O_CREAT)
 * 2. Register FD with 3FS via hf3fs_reg_fd
 * 3. Store file path in connection
 *
 * @param conn Connection to use
 * @param file_path Path to file
 * @param for_write true for write, false for read
 * @throws std::system_error with the errno if open fails
 * @throws std::runtime_error if hf3fs_reg_fd fails
 */
void Hf3fsConnector::open_file(WorkerHf3fsConn& conn,
                               const std::string& file_path, bool for_write) {
  std::string opened_path = file_path;
  if (for_write) {
    // The final basename can already use all NAME_MAX bytes.
    const auto parent = std::filesystem::path(file_path).parent_path();
    std::random_device random;
    do {
      // O_EXCL prevents collisions across workers, processes, and hosts.
      const auto name =
          ".tmp." + std::to_string(random()) + "." + std::to_string(random());
      opened_path = (parent / name).string();
      conn.fd = ::open(opened_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    } while (conn.fd < 0 && errno == EEXIST);
  } else {
    conn.fd = ::open(opened_path.c_str(), O_RDONLY);
  }
  if (conn.fd < 0) {
    throw std::system_error(errno, std::generic_category(), "open failed");
  }

  int reg_result = hf3fs_reg_fd(conn.fd, 0);
  if (reg_result > 0) {
    ::close(conn.fd);
    conn.fd = -1;
    if (for_write && ::unlink(opened_path.c_str()) < 0) {
      fprintf(stderr, "[LMCache HF3FS] Remove temporary file %s failed: %s\n",
              opened_path.c_str(), strerror(errno));
    }
    throw std::runtime_error(
        "hf3fs_reg_fd failed: " + std::to_string(reg_result) +
        " (errno=" + strerror(reg_result) + ")");
  }
  conn.registered = true;
  conn.file_path = std::move(opened_path);
}

/**
 * Close a file and deregister from 3FS.
 *
 * Steps:
 * 1. Deregister FD from 3FS via hf3fs_dereg_fd
 * 2. Close Linux FD
 * 3. Clear file path
 *
 * @param conn Connection to use
 */
void Hf3fsConnector::close_file(WorkerHf3fsConn& conn) {
  // Step 1: Deregister FD from 3FS first (only if registration succeeded)
  if (conn.registered) {
    hf3fs_dereg_fd(conn.fd);
    conn.registered = false;
  }
  // Step 2: Close Linux FD
  if (conn.fd >= 0) {
    ::close(conn.fd);
    conn.fd = -1;
  }
  conn.file_path.clear();
}

/**
 * Read data from a file using 3FS I/O.
 *
 * Steps (per chunk):
 * 1. Prepare I/O request via hf3fs_prep_io
 * 2. Submit I/O via hf3fs_submit_ios
 * 3. Wait for completion via hf3fs_wait_for_ios
 * 4. Copy data from Iov buffer to output buffer
 *
 * If len > iov_size_, data is read in multiple chunks.
 *
 * @param conn Connection to use
 * @param ior Ior to use for I/O
 * @param iov Iov buffer for data
 * @param buf Output buffer
 * @param len Number of bytes to read
 * @throws std::runtime_error if any 3FS operation fails
 */
void Hf3fsConnector::read_file(WorkerHf3fsConn& conn, hf3fs_ior& ior,
                               hf3fs_iov& iov, void* buf, size_t len) {
  size_t file_offset = 0;
  size_t total_read = 0;

  while (file_offset < len) {
    size_t sub_len = std::min(iov_size_, len - file_offset);

    int ret = hf3fs_prep_io(&ior, &iov, true, iov.base, conn.fd, file_offset,
                            sub_len, nullptr);
    if (ret < 0) {
      throw std::runtime_error("hf3fs_prep_io failed: " + std::to_string(-ret));
    }

    ret = hf3fs_submit_ios(&ior);
    if (ret < 0) {
      throw std::runtime_error("hf3fs_submit_ios failed: " +
                               std::to_string(-ret));
    }

    hf3fs_cqe cqe;
    ret = hf3fs_wait_for_ios(&ior, &cqe, 1, 1, nullptr);
    if (ret < 0) {
      throw std::runtime_error("hf3fs_wait_for_ios failed: " +
                               std::to_string(-ret));
    }
    if (cqe.result < 0) {
      throw std::runtime_error("I/O failed: " + std::to_string(-cqe.result));
    }
    if (cqe.result != sub_len) {
      throw std::runtime_error(
          "read_file (" + conn.file_path + ") failed, requested " +
          std::to_string(sub_len) + " but got " + std::to_string(cqe.result));
    }
    memcpy(static_cast<char*>(buf) + total_read, iov.base, sub_len);
    total_read += sub_len;
    file_offset += sub_len;
  }
}

/**
 * Write data to a file using 3FS I/O.
 *
 * Steps (per chunk):
 * 1. Copy data to Iov buffer
 * 2. Prepare I/O request via hf3fs_prep_io
 * 3. Submit I/O via hf3fs_submit_ios
 * 4. Wait for completion via hf3fs_wait_for_ios
 *
 * If len > iov_size_, data is written in multiple chunks.
 *
 * @param conn Connection to use
 * @param ior Ior to use for I/O
 * @param iov Iov buffer for data
 * @param buf Input buffer
 * @param len Number of bytes to write
 * @throws std::runtime_error if any 3FS operation fails
 */
void Hf3fsConnector::write_file(WorkerHf3fsConn& conn, hf3fs_ior& ior,
                                hf3fs_iov& iov, const void* buf, size_t len) {
  size_t file_offset = 0;
  size_t total_written = 0;

  while (file_offset < len) {
    size_t sub_len = std::min(iov_size_, len - file_offset);

    // Copy data to Iov buffer
    memcpy(iov.base, static_cast<const char*>(buf) + file_offset, sub_len);

    int ret = hf3fs_prep_io(&ior, &iov, false, iov.base, conn.fd, file_offset,
                            sub_len, nullptr);
    if (ret < 0) {
      throw std::runtime_error("hf3fs_prep_io failed: " + std::to_string(-ret));
    }

    ret = hf3fs_submit_ios(&ior);
    if (ret < 0) {
      throw std::runtime_error("hf3fs_submit_ios failed: " +
                               std::to_string(-ret));
    }

    hf3fs_cqe cqe;
    ret = hf3fs_wait_for_ios(&ior, &cqe, 1, 1, nullptr);
    if (ret < 0) {
      throw std::runtime_error("hf3fs_wait_for_ios failed: " +
                               std::to_string(-ret));
    }
    if (cqe.result < 0) {
      throw std::runtime_error("I/O failed: " + std::to_string(-cqe.result));
    }

    if (cqe.result != sub_len) {
      throw std::runtime_error(
          "write_file (" + conn.file_path + ") failed, requested " +
          std::to_string(sub_len) + " but got " + std::to_string(cqe.result));
    }
    total_written += sub_len;
    file_offset += sub_len;
  }
}

/**
 * Select a base path based on the key's ``chunk_hash``.
 *
 * Wire format:
 *   <model>@<kv_rank_hex>@<ogid_hex>@<chunk_hash_hex>[@<cache_salt>]
 *
 * Algorithm:
 * 1. Extract the ``chunk_hash_hex`` field via
 * ``keys.h::get_chunk_hash_from_key``.
 * 2. Use the LAST 16 hex chars (64 bits) of that hash: sequential keys
 *    like ``...00000000``, ``...00000001`` share leading zeros but differ
 *    in their low bits, so the tail carries the entropy.
 * 3. Convert to uint64 and mod by number of paths.
 *
 * @param key Key string
 * @return Selected base path
 */
const std::string& Hf3fsConnector::select_base_path(
    const std::string& key) const {
  if (base_paths_.size() == 1) {
    return base_paths_[0];
  }

  std::string hash_str;
  try {
    hash_str = get_chunk_hash_from_key(key);
  } catch (const std::exception& e) {
    fprintf(stderr, "[LMCache HF3FS] get chunk hash failed: %s\n", e.what());
    return base_paths_[0];
  }

  // Use last 16 characters (64 bits) for better distribution.
  size_t hash_len = hash_str.length();
  size_t substr_start = (hash_len > 16) ? (hash_len - 16) : 0;
  std::string hash_substr = hash_str.substr(substr_start);

  uint64_t hash_val = std::stoull(hash_substr, nullptr, 16);
  size_t idx = hash_val % base_paths_.size();

  return base_paths_[idx];
}

/**
 * Convert a key to a full file path.
 *
 * The filename is produced by  ``keys.h::key_to_filename`` The base path is
 * selected by hashing the key's ``chunk_hash`` across ``base_paths_``. With
 * ``shard_dirs_``, the filename is prefixed by two chunk-hash subdirectories
 * (``ab/cd/``) so metadata operations spread across many directories.
 *
 * @param key Key string (wire format ``model@kv_rank@ogid@chunk_hash[@salt]``)
 * @return Full file path (base_path + [shard dirs +] filename)
 */
std::string Hf3fsConnector::key_to_path(const std::string& key) {
  const std::string& base_path = select_base_path(key);
  std::string filename = key_to_filename(key, shard_dirs_, true);
  return base_path + "/" + filename;
}

// Legacy digest path for a long name written before the hierarchical layout.
// Returns an empty string when the current path is already the digest path.
std::string Hf3fsConnector::legacy_key_to_path(const std::string& key) {
  const std::string primary = key_to_filename(key, shard_dirs_, true);
  const std::string legacy = key_to_filename(key, shard_dirs_, false);
  if (legacy == primary) {
    return {};
  }
  const std::string& base_path = select_base_path(key);
  return base_path + "/" + legacy;
}

/**
 * Create the parent directory of a sharded file path once per connector.
 *
 * The directory is recorded only after ``create_directories`` returns, so a
 * concurrent store never skips creation for a directory that does not exist
 * yet. Concurrent creators of the same directory are safe: the losers see an
 * existing directory and return without error.
 *
 * @param file_path Final path of the file about to be written
 * @throws std::filesystem::filesystem_error if the directory cannot be created
 */
void Hf3fsConnector::ensure_parent_dir_(const std::string& file_path) {
  std::string parent = std::filesystem::path(file_path).parent_path().string();
  if (created_dirs_.Contains(parent)) {
    return;
  }
  std::filesystem::create_directories(parent);
  created_dirs_.Insert(std::move(parent));
}

/**
 * Retrieve data for a key.
 *
 * Steps:
 * 1. Convert key to file path
 * 2. Open file for reading
 * 3. Read data using 3FS I/O
 * 4. Close file
 *
 * If the file does not exist, the key is removed from the key buffer before
 * the error is rethrown.
 *
 * @param conn Connection to use
 * @param key Key to retrieve
 * @param buf Output buffer
 * @param len Number of bytes to read
 * @param chunk_size Chunk size (unused for 3FS)
 * @throws std::system_error if the file cannot be opened
 * @throws std::runtime_error if registering or reading the file fails
 */
void Hf3fsConnector::do_single_get(WorkerHf3fsConn& conn,
                                   const std::string& key, void* buf,
                                   size_t len, size_t chunk_size) {
  (void)chunk_size;  // Unused for 3FS
  std::string file_path = key_to_path(key);
  auto remove_if_missing = [&](const std::system_error& error) {
    // Another instance sharing base_paths deleted the file after this
    // instance buffered the key; stop reporting it as present.
    if (buffer_enabled_ &&
        error.code() == std::errc::no_such_file_or_directory) {
      buffer_remove_(key);
    }
  };
  try {
    open_file(conn, file_path, false);
  } catch (const std::system_error& first_error) {
    const std::string legacy_path = legacy_key_to_path(key);
    if (first_error.code() != std::errc::no_such_file_or_directory ||
        legacy_path.empty()) {
      remove_if_missing(first_error);
      throw;
    }
    try {
      open_file(conn, legacy_path, false);
      file_path = legacy_path;
    } catch (const std::system_error& legacy_error) {
      remove_if_missing(legacy_error);
      throw;
    }
  }
  try {
    read_file(conn, conn.read_ior, conn.read_iov, buf, len);
  } catch (const std::exception& e) {
    close_file(conn);
    throw;
  }
  close_file(conn);
}

/**
 * Store data for a key.
 *
 * Steps:
 * 1. Convert key to file path
 * 2. Open a unique temporary file for writing
 * 3. Write data using 3FS I/O
 * 4. Close file and atomically rename to final path
 * 5. Update key buffer
 *
 * @param conn Connection to use
 * @param key Key to store
 * @param buf Input buffer
 * @param len Number of bytes to write
 * @param chunk_size Chunk size (unused for 3FS)
 */
void Hf3fsConnector::do_single_set(WorkerHf3fsConn& conn,
                                   const std::string& key, const void* buf,
                                   size_t len, size_t chunk_size) {
  (void)chunk_size;  // Unused for 3FS

  std::string file_path = key_to_path(key);
  const std::string legacy_path = legacy_key_to_path(key);
  if (!legacy_path.empty() && std::filesystem::exists(legacy_path)) {
    if (buffer_enabled_) {
      buffer_add_(key);
    }
    return;
  }
  ensure_parent_dir_(file_path);
  open_file(conn, file_path, true);
  const std::string temporary_path = conn.file_path;
  try {
    write_file(conn, conn.write_ior, conn.write_iov, buf, len);
    close_file(conn);
    std::filesystem::rename(temporary_path, file_path);
  } catch (const std::exception& e) {
    close_file(conn);
    if (::unlink(temporary_path.c_str()) < 0) {
      fprintf(stderr, "[LMCache HF3FS] Remove temporary file %s failed: %s\n",
              temporary_path.c_str(), strerror(errno));
    }
    throw;
  }
  if (buffer_enabled_) {
    buffer_add_(key);
  }
}

/**
 * Check if a key exists.
 *
 * With the key buffer enabled, a buffer hit is answered without I/O. A
 * buffer miss is confirmed against 3FS, because other instances sharing
 * base_paths keep writing after this instance's startup scan; a key found
 * that way is added to the buffer so later lookups hit in memory.
 *
 * A filesystem error (e.g. EACCES, EIO) is reported as a miss for this key
 * only, so it does not fail the whole batch.
 *
 * @param conn Connection to use
 * @param key Key to check
 * @return true if key exists, false otherwise
 */
bool Hf3fsConnector::do_single_exists(WorkerHf3fsConn& conn,
                                      const std::string& key) {
  (void)conn;  // Unused
  if (buffer_enabled_ && buffer_contains_(key)) {
    return true;
  }
  std::string file_path = key_to_path(key);
  std::error_code ec;
  if (!std::filesystem::exists(file_path, ec)) {
    if (ec) {
      fprintf(stderr, "[LMCache HF3FS] Check %s failed: %s\n",
              file_path.c_str(), ec.message().c_str());
      return false;
    }
    const std::string legacy_path = legacy_key_to_path(key);
    if (legacy_path.empty()) {
      return false;
    }
    if (!std::filesystem::exists(legacy_path, ec)) {
      if (ec) {
        fprintf(stderr, "[LMCache HF3FS] Check %s failed: %s\n",
                legacy_path.c_str(), ec.message().c_str());
      }
      return false;
    }
  }
  if (buffer_enabled_) {
    buffer_add_(key);
  }
  return true;
}

/**
 * Delete a key.
 *
 * The key leaves the key buffer even when the file was already gone, e.g.
 * deleted by another instance sharing base_paths.
 *
 * @param conn Connection to use
 * @param key Key to delete
 * @return DELETED if removed, NOT_FOUND if the file was already gone,
 *         NOT_DELETED if the removal failed
 */
DeleteResult Hf3fsConnector::do_single_delete_result(WorkerHf3fsConn& conn,
                                                     const std::string& key) {
  (void)conn;  // Unused
  std::vector<std::string> paths{key_to_path(key)};
  const std::string legacy_path = legacy_key_to_path(key);
  if (!legacy_path.empty()) {
    paths.push_back(legacy_path);
  }
  bool removed = false;
  bool failed = false;
  for (const auto& file_path : paths) {
    try {
      if (std::filesystem::remove(file_path)) {
        removed = true;
      }
    } catch (const std::filesystem::filesystem_error& e) {
      fprintf(stderr, "[LMCache HF3FS] Delete file %s failed: %s\n",
              file_path.c_str(), e.what());
      failed = true;
    }
  }
  if (failed) {
    return DeleteResult::NOT_DELETED;
  }
  if (buffer_enabled_) {
    buffer_remove_(key);
  }
  return removed ? DeleteResult::DELETED : DeleteResult::NOT_FOUND;
}

/**
 * Scan all base_paths in parallel and populate the key buffer.
 *
 * The scan roots are the base paths, or with ``shard_dirs_`` the first-level
 * shard directories under every base path. Splits the roots into
 * num_workers_ contiguous slices (bounded by the number of roots). Each
 * thread scans one slice of directories into a
 * private local_set to avoid contention, then all local_sets are merged into
 * key_buffer_ in a single-threaded pass.
 *
 * Called from the constructor (single-threaded, before workers start).
 */
void Hf3fsConnector::scan_and_build_buffer_() {
  if (base_paths_.empty()) {
    return;
  }

  // With sharding, the first-level shard directories are the unit of work so
  // a single base path still scans in parallel.
  std::vector<std::string> scan_roots;
  if (shard_dirs_) {
    std::error_code ec;
    for (const auto& base_path : base_paths_) {
      for (const auto& entry :
           std::filesystem::directory_iterator(base_path, ec)) {
        if (entry.is_directory(ec)) {
          scan_roots.push_back(entry.path().string());
        }
      }
    }
  } else {
    scan_roots = base_paths_;
  }
  if (scan_roots.empty()) {
    return;
  }

  int num_workers = std::min(num_workers_, static_cast<int>(scan_roots.size()));
  if (num_workers <= 0) {
    num_workers = 1;
  }

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(num_workers));
  std::vector<std::unordered_set<std::string>> local_sets(num_workers);

  for (int i = 0; i < num_workers; ++i) {
    // slice sizes differ by at most one.
    size_t start = static_cast<size_t>(i) * scan_roots.size() /
                   static_cast<size_t>(num_workers);
    size_t end = static_cast<size_t>(i + 1) * scan_roots.size() /
                 static_cast<size_t>(num_workers);

    threads.emplace_back(
        &Hf3fsConnector::buffer_scan_worker_, this,
        std::vector<std::string>(
            scan_roots.begin() + static_cast<std::ptrdiff_t>(start),
            scan_roots.begin() + static_cast<std::ptrdiff_t>(end)),
        std::ref(local_sets[i]));
  }

  for (auto& t : threads) {
    if (t.joinable()) {
      t.join();
    }
  }

  // Single-threaded merge -- no contention
  for (int i = 0; i < num_workers; ++i) {
    for (const auto& key : local_sets[i]) {
      key_buffer_.Insert(key);
    }
  }
}

/**
 * Scan the given directories and recover keys from .data filenames.
 *
 * This keeps directory traversal local to the connector; the per-file mapping
 * from a relative path to the original wire key is delegated to the shared
 * ``keys.h::path_to_key`` (the inverse of hierarchical ``key_to_filename``),
 * so the on-disk encoding stays consistent with the fs_native connector.
 *
 * Without sharding, each root is a base path holding flat .data files and a
 * recursive ``_long/`` hierarchy. With sharding, each root is a first-level
 * shard directory; second-level shard directories hold flat files and their
 * own ``_long/`` tree. Every regular ".data" file that decodes to a well-formed
 * key is inserted into the provided local set.
 *
 * Called from worker threads spawned in scan_and_build_buffer_().
 *
 * @param scan_roots Base paths, or first-level shard directories
 * @param local_set Set to populate with recovered keys
 */
void Hf3fsConnector::buffer_scan_worker_(
    const std::vector<std::string>& scan_roots,
    std::unordered_set<std::string>& local_set) {
  std::error_code ec;

  auto recover_path = [&](const std::filesystem::path& path,
                          const std::filesystem::path& base) {
    std::filesystem::path relative = path.lexically_relative(base);
    if (shard_dirs_) {
      auto component = relative.begin();
      if (component == relative.end()) return;
      ++component;
      if (component == relative.end()) return;
      ++component;
      std::filesystem::path tail;
      for (; component != relative.end(); ++component) {
        tail /= *component;
      }
      relative = tail;
    }
    std::string recovered = path_to_key(relative.generic_string());
    if (!recovered.empty()) {
      local_set.insert(std::move(recovered));
    }
  };

  auto scan_directory = [&](const std::filesystem::path& directory,
                            const std::filesystem::path& base) {
    for (const auto& entry :
         std::filesystem::directory_iterator(directory, ec)) {
      if (ec) {
        ec.clear();
        continue;
      }
      if (entry.is_regular_file(ec)) {
        recover_path(entry.path(), base);
      }
    }

    const std::filesystem::path long_dir = directory / FS_LONG_PATH_DIR;
    std::error_code long_ec;
    if (!std::filesystem::is_directory(long_dir, long_ec)) {
      return;
    }
    for (std::filesystem::recursive_directory_iterator
             it(long_dir,
                std::filesystem::directory_options::skip_permission_denied, ec),
         end;
         it != end; it.increment(ec)) {
      if (ec) {
        ec.clear();
        continue;
      }
      if (it->is_regular_file(ec)) {
        recover_path(it->path(), base);
      }
    }
  };

  for (const auto& root : scan_roots) {
    if (!shard_dirs_) {
      scan_directory(root, root);
      continue;
    }
    std::filesystem::path root_path(root);
    for (const auto& entry :
         std::filesystem::directory_iterator(root_path, ec)) {
      if (ec) {
        ec.clear();
        continue;
      }
      if (entry.is_directory(ec)) {
        scan_directory(entry.path(), root_path.parent_path());
      }
    }
  }
}

/**
 * Add a key to the buffer.
 *
 * Thread-safe via concurrent_flat_hash_set (sharded locks).
 * Called after a successful do_single_set(), and when do_single_exists()
 * finds a key on 3FS that the buffer does not hold.
 */
void Hf3fsConnector::buffer_add_(const std::string& key) {
  key_buffer_.Insert(key);
}

/**
 * Remove a key from the buffer.
 *
 * Thread-safe via concurrent_flat_hash_set (sharded locks).
 * Called by do_single_delete_result(), and when do_single_get() finds the
 * key's file gone.
 */
void Hf3fsConnector::buffer_remove_(const std::string& key) {
  key_buffer_.Erase(key);
}

/**
 * Check if a key exists in the buffer.
 *
 * Thread-safe read using sharded_flat_hash_set::Contains().
 * Each shard has its own lock, reducing contention.
 *
 * @param key Key to check
 * @return true if key is in the buffer, false otherwise
 */
bool Hf3fsConnector::buffer_contains_(const std::string& key) const {
  return key_buffer_.Contains(key);
}

/**
 * Shutdown all connections.
 *
 * Worker destructors handle cleanup automatically,
 * so this method is a no-op.
 */
void Hf3fsConnector::shutdown_connections() {
  // Worker destructors handle cleanup
}

}  // namespace connector
}  // namespace lmcache
