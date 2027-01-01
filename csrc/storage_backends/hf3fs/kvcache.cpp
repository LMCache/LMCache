// SPDX-License-Identifier: Apache-2.0
// Standalone native_plugin: the vnext KVCache SDK requires C++20, unlike the
// ordinary hf3fs FUSE extension. Do not link the SDK into that extension.
#include <KvCacheLib.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../connector_pybind_utils.h"

namespace lmcache::connector {
namespace {
namespace kv = hf3fs::kvcache::lib;

// The installed SDK exposes Status::code(), but not StatusCodeDetails.h.
constexpr int32_t kChunkNotFound = 7007;

// Batches can be reordered or start mid-prefix. Each wire key must therefore
// route independently, including its model, rank, object group and cache salt.
kv::BlobKey blob_key(const std::string& key) {
  kv::SmallBytesKey bytes(reinterpret_cast<const uint8_t*>(key.data()),
                          key.size());
  return {bytes, std::move(bytes), 0};
}

std::vector<kv::BlobKey> blob_keys(const std::vector<std::string>& keys) {
  std::vector<kv::BlobKey> out;
  out.reserve(keys.size());
  for (const auto& key : keys) out.push_back(blob_key(key));
  return out;
}

// One synchronous call per worker at a time. Destroy registrations before
// freeing their storage; the SDK may use each slot's tail for EC parity.
struct Slab {
  std::unique_ptr<uint8_t[]> data;
  std::vector<std::shared_ptr<kv::IoBufHandle>> slots;
};

// Each SDK client's shutdown stops the process-wide IBManager and Monitor.
// Acquire before starting the SDK, including for clients that fail to open.
struct ClientLease {
  inline static std::atomic_flag active{};
  ClientLease() {
    if (active.test_and_set()) {
      throw std::runtime_error("3FS KVCache client already active");
    }
  }
  ~ClientLease() { active.clear(); }
  ClientLease(const ClientLease&) = delete;
  ClientLease& operator=(const ClientLease&) = delete;
};

class KvConnector final : public ConnectorBase<Slab> {
 public:
  KvConnector(const std::string& table, size_t slot_bytes, size_t batch_size,
              int num_workers, const std::string& launcher)
      : ConnectorBase(num_workers),
        slot_bytes_(slot_bytes),
        batch_size_(batch_size) {
    if (!slot_bytes || !batch_size ||
        slot_bytes > std::numeric_limits<size_t>::max() / batch_size) {
      throw std::invalid_argument("invalid slot_bytes or batch_size");
    }
#ifdef LMCACHE_HF3FS_KVCACHE_TEST
    (void)launcher;
    client_ = kv::KvCacheLibClient::createInMemory(1);
#else
    if (launcher.empty()) {
      throw std::invalid_argument("3FS launcher path is required");
    }
    auto result = kv::KvCacheLibClient::createFromMgmtd(
        launcher, kv::RuntimeConfigType::KVCACHE, std::nullopt);
    if (!result) throw std::runtime_error(result.error().describe());
    client_ = std::move(*result);
#endif
    auto opened = client_->open_table(table);
    if (!opened) throw std::runtime_error(opened.error().describe());
    table_ = std::move(*opened);
    start_workers();
  }

  ~KvConnector() override { close(); }

 private:
  Slab create_connection() override { return {}; }

  void on_workers_stopped() override {
    table_.reset();
    client_->shutdown();
    client_.reset();
    lease_.reset();
  }

  // ConnectorBase evenly partitions the batch. Bound the largest data tile
  // by the registered slot count, without splitting small SDK batches.
  size_t choose_num_tiles(Op op, size_t count) const override {
    if (op == Op::BATCH_TILE_EXISTS || op == Op::BATCH_TILE_DELETE) return 1;
    return 1 + (count - 1) / batch_size_;
  }

  void ensure_registered(Slab& slab) const {
    if (slab.data) return;
    Slab next;
    const size_t bytes = slot_bytes_ * batch_size_;
    next.data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    auto handle = client_->register_io_buf(next.data.get(), bytes, -1);
    if (!handle) throw std::runtime_error("3FS buffer registration failed");
    next.slots.reserve(batch_size_);
    for (size_t i = 0; i < batch_size_; ++i) {
      next.slots.push_back(
          client_->sub_slice(*handle, i * slot_bytes_, slot_bytes_));
    }
    slab = std::move(next);
  }

  void write(Slab& slab, std::span<const std::string> keys,
             std::span<const void* const> buffers,
             std::span<const size_t> lengths) const {
    ensure_registered(slab);
    std::vector<kv::WriteRequest> writes(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      if (lengths[i] > slot_bytes_) {
        throw std::length_error("3FS payload exceeds slot_bytes");
      }
      std::memcpy(slab.data.get() + i * slot_bytes_, buffers[i], lengths[i]);
      writes[i].key = blob_key(keys[i]);
      writes[i].buf = slab.slots[i];
      writes[i].dataLength = lengths[i];
    }
    for (const auto& status : table_->write(writes, 0)) {
      if (!status) throw std::runtime_error(status.describe());
    }
  }

  void read(Slab& slab, std::span<const std::string> keys,
            std::span<void* const> buffers, std::span<const size_t> lengths,
            std::span<uint8_t> hits) const {
    ensure_registered(slab);
    std::vector<kv::ReadRequest> reads;
    reads.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      reads.push_back({blob_key(keys[i]), slab.slots[i],
                       std::min(lengths[i], slot_bytes_)});
    }
    auto results = table_->read(reads, kv::ReadOptions::withTimeout(0));
    for (size_t i = 0; i < keys.size(); ++i) {
      // RDMA uses the stored length, not ReadRequest::dataLength. Never
      // publish a short read, stale tail or truncated prefix to L1.
      if (results[i] && results[i]->dataLength == lengths[i] &&
          lengths[i] <= slot_bytes_) {
        std::memcpy(buffers[i], slab.data.get() + i * slot_bytes_, lengths[i]);
        hits[i] = 1;
      }
    }
  }

  void do_batch_set(Slab& slab, const Request& req) override {
    write(slab, req.keys, req.buf_ptrs, req.buf_lens);
  }

  void do_batch_get(Slab& slab, const Request& req) override {
    read(slab, req.keys, req.buf_ptrs, req.buf_lens,
         std::span(req.batch->per_key_results)
             .subspan(req.start_idx, req.keys.size()));
  }

  void do_batch_exists(Slab&, const Request& req) override {
    auto results = table_->check(blob_keys(req.keys), 0);
    for (size_t i = 0; i < results.size(); ++i) {
      req.batch->per_key_results[req.start_idx + i] = results[i].hasValue();
    }
  }

  void do_batch_delete(Slab&, const Request& req) override {
    auto results = table_->remove(blob_keys(req.keys), 0);
    for (size_t i = 0; i < results.size(); ++i) {
      auto result = DeleteResult::NOT_DELETED;
      if (results[i]) {
        result = DeleteResult::DELETED;
      } else if (results[i].code() == kChunkNotFound) {
        result = DeleteResult::NOT_FOUND;
      }
      req.batch->per_key_results[req.start_idx + i] =
          static_cast<uint8_t>(result);
    }
  }

  void do_single_set(Slab& slab, const std::string& key, const void* buf,
                     size_t len, size_t) override {
    write(slab, {&key, 1}, {&buf, 1}, {&len, 1});
  }

  void do_single_get(Slab& slab, const std::string& key, void* buf, size_t len,
                     size_t) override {
    uint8_t hit = 0;
    read(slab, {&key, 1}, {&buf, 1}, {&len, 1}, {&hit, 1});
    if (!hit) throw std::runtime_error("3FS KVCache read failed");
  }

  bool do_single_exists(Slab&, const std::string& key) override {
    auto id = blob_key(key);
    return table_->check(&id, 1, 0).front().hasValue();
  }

  // Declared first so a failed constructor destroys the SDK client before
  // another worker can start a new one.
  std::optional<ClientLease> lease_{std::in_place};
  std::shared_ptr<kv::KvCacheLibClient> client_;
  std::shared_ptr<kv::KvCacheLibTable> table_;
  const size_t slot_bytes_;
  const size_t batch_size_;
};
}  // namespace

// Keep the in-memory factory out of the production module entirely.
#ifdef LMCACHE_HF3FS_KVCACHE_TEST
PYBIND11_MODULE(_hf3fs_kvcache_test, m) {
#else
PYBIND11_MODULE(_hf3fs_kvcache, m) {
#endif
  static std::once_flag init;
  std::call_once(init, kv::init);
  py::class_<KvConnector>(m, "_Client")
      .def(py::init<const std::string&, size_t, size_t, int,
                    const std::string&>(),
           py::arg("table"), py::arg("slot_bytes"), py::arg("batch_size"),
           py::arg("num_workers") = 1, py::arg("launcher") = "",
           py::call_guard<py::gil_scoped_release>())
          LMCACHE_BIND_CONNECTOR_METHODS(KvConnector);
}
}  // namespace lmcache::connector
