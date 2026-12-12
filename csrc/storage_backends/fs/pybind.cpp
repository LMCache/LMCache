// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include "../connector_pybind_utils.h"
#include "connector.h"

namespace py = pybind11;

PYBIND11_MODULE(lmcache_fs, m) {
  py::class_<lmcache::connector::FSConnector>(m, "LMCacheFSClient")
      .def(py::init<std::string, int, std::string, bool, size_t, int, size_t>(),
           py::arg("base_path"), py::arg("num_workers"),
           py::arg("relative_tmp_dir") = "", py::arg("use_odirect") = false,
           py::arg("read_ahead_size") = 0, py::arg("num_read_workers") = 0,
           py::arg("read_max_bytes_in_flight") = 0)
      .def("read_budget_bytes",
           &lmcache::connector::FSConnector::read_budget_bytes,
           "Bytes allowed outstanding against the device; 0 when there is "
           "no read pool.")
      .def(
          "submit_batch_get_ranges",
          [](lmcache::connector::FSConnector& self,
             const std::vector<std::string>& keys, py::list memoryviews,
             const std::vector<size_t>& source_sizes,
             const std::vector<std::vector<std::pair<size_t, size_t>>>&
                 ranges) {
            if (keys.size() != memoryviews.size()) {
              throw std::invalid_argument("key/buffer size mismatch");
            }
            std::vector<void*> buffers;
            std::vector<size_t> sizes;
            buffers.reserve(keys.size());
            sizes.reserve(keys.size());
            for (auto view : memoryviews) {
              auto info =
                  py::reinterpret_borrow<py::buffer>(view).request(true);
              if (info.itemsize != 1 || info.ndim != 1 ||
                  info.strides[0] != 1) {
                throw std::invalid_argument(
                    "range destination must be contiguous writable bytes");
              }
              buffers.push_back(info.ptr);
              sizes.push_back(static_cast<size_t>(info.size));
            }
            py::gil_scoped_release release;
            return self.submit_batch_get_ranges(keys, buffers, sizes,
                                                source_sizes, ranges);
          },
          py::arg("keys"), py::arg("memoryviews"), py::arg("source_sizes"),
          py::arg("ranges"))
      .def("disk_block_size", &lmcache::connector::FSConnector::disk_block_size,
           "Block size O_DIRECT transfers align to; 0 when O_DIRECT is "
           "off.")
          LMCACHE_BIND_CONNECTOR_METHODS(lmcache::connector::FSConnector);
}
