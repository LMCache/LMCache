// SPDX-License-Identifier: Apache-2.0
#include <stdexcept>
#include <string>
#include <utility>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../connector_pybind_utils.h"
#include "connector.h"

namespace py = pybind11;

PYBIND11_MODULE(lmcache_mooncake, m) {
  using lmcache::connector::L1Requirements;
  py::class_<L1Requirements>(m, "L1Requirements")
      .def_readonly("requires_registration",
                    &L1Requirements::requires_registration)
      .def_readonly("requires_hugepages", &L1Requirements::requires_hugepages)
      .def_readonly("pad_buffers_to_alignment",
                    &L1Requirements::pad_buffers_to_alignment);
  m.def("get_l1_requirements", &lmcache::connector::get_l1_requirements,
        py::arg("config"),
        "Return L1 requirements without connecting to Mooncake.");

  py::class_<lmcache::connector::L1RegistrationConfig>(m,
                                                       "L1RegistrationConfig")
      .def(py::init<>())
      .def_readwrite("enabled",
                     &lmcache::connector::L1RegistrationConfig::enabled)
      .def_readwrite("base", &lmcache::connector::L1RegistrationConfig::base)
      .def_readwrite("size", &lmcache::connector::L1RegistrationConfig::size);

  py::class_<lmcache::connector::MooncakeConnector>(m, "LMCacheMooncakeClient")
      .def(py::init([](lmcache::connector::ConfigDict config, int num_workers,
                       lmcache::connector::L1RegistrationConfig l1_registration,
                       py::object per_op_workers) {
             auto worker_config =
                 lmcache::connector::pybind_utils::parse_per_op_workers(
                     per_op_workers);
             // SDK setup may block; Python argument parsing requires the GIL.
             py::gil_scoped_release release;
             return new lmcache::connector::MooncakeConnector(
                 std::move(config), num_workers, l1_registration,
                 std::move(worker_config));
           }),
           py::arg("config"), py::arg("num_workers"),
           py::arg("l1_registration") =
               lmcache::connector::L1RegistrationConfig{},
           py::arg("per_op_workers") = py::none())
      .def_property_readonly(
          "nof_alignment",
          &lmcache::connector::MooncakeConnector::nof_alignment)
          LMCACHE_BIND_CONNECTOR_METHODS(lmcache::connector::MooncakeConnector);
}
