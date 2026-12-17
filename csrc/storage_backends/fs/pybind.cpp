// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include <stdexcept>
#include "../connector_pybind_utils.h"
#include "connector.h"

namespace py = pybind11;

namespace {

const char* store_admission_to_string(
    lmcache::connector::FSStoreAdmission admission) {
  using lmcache::connector::FSStoreAdmission;
  switch (admission) {
    case FSStoreAdmission::OK:
      return "OK";
    case FSStoreAdmission::SKIP:
      return "SKIP";
    case FSStoreAdmission::STOP:
      return "STOP";
  }
  throw std::logic_error("Unknown FS store admission");
}

}  // namespace

PYBIND11_MODULE(lmcache_fs, m) {
  py::class_<lmcache::connector::FSConnector>(m, "LMCacheFSClient")
      .def(py::init<std::string, int, std::string, bool, size_t, int, size_t,
                    size_t, uint64_t>(),
           py::arg("base_path"), py::arg("num_workers"),
           py::arg("relative_tmp_dir") = "", py::arg("use_odirect") = false,
           py::arg("read_ahead_size") = 0, py::arg("num_read_workers") = 0,
           py::arg("read_max_bytes_in_flight") = 0,
           py::arg("store_queue_max_bytes") = 0,
           py::arg("store_stall_timeout_ms") = 0)
      .def("read_budget_bytes",
           &lmcache::connector::FSConnector::read_budget_bytes,
           "Bytes allowed outstanding against the device; 0 when there is "
           "no read pool.")
      .def("disk_block_size", &lmcache::connector::FSConnector::disk_block_size,
           "Block size O_DIRECT transfers align to; 0 when O_DIRECT is "
           "off.")
      .def(
          "store_admission",
          [](lmcache::connector::FSConnector& self) {
            return store_admission_to_string(self.store_admission());
          },
          "Current decision for accepting a new store: OK, SKIP, or STOP.")
      .def("report_status", [](lmcache::connector::FSConnector& self) {
        auto status = self.evaluate_store_status();
        py::dict result;
        result["store_admission"] = store_admission_to_string(status.admission);
        result["store_tile_stats_enabled"] = status.write_tile_stats_enabled;
        result["store_stall_tracking_enabled"] = status.stall_tracking_enabled;
        result["store_queue_max_bytes"] = status.queue_max_bytes;
        result["store_stall_timeout_ms"] = status.stall_timeout_ms;
        if (status.write_tile_stats_enabled) {
          result["queued_store_tiles"] = status.write_tile_stats.queued_tiles;
          result["queued_store_bytes"] = status.write_tile_stats.queued_bytes;
          result["active_store_tiles"] = status.write_tile_stats.active_tiles;
          result["max_queued_store_wait_ms"] =
              status.write_tile_stats.max_queued_wait_ms;
        } else {
          result["queued_store_tiles"] = py::none();
          result["queued_store_bytes"] = py::none();
          result["active_store_tiles"] = py::none();
          result["max_queued_store_wait_ms"] = py::none();
        }
        if (status.stall_tracking_enabled) {
          result["max_active_store_no_key_completion_ms"] =
              status.write_tile_stats.max_active_no_key_completion_ms;
        } else {
          result["max_active_store_no_key_completion_ms"] = py::none();
        }
        return result;
      }) LMCACHE_BIND_CONNECTOR_METHODS(lmcache::connector::FSConnector);
}
