#include <pybind11/pybind11.h>
#include "../include/aidge/Registrar.hpp"
//#include <aidge/utils/Registrar.hpp>
#include "../include/aidge/PyOpImpl.hpp"


using namespace Aidge;

namespace py = pybind11;

void register_python_impl(const std::string& op, const std::string& backend, py::object fn) {

    // store python fn
    PyOpImpl::register_fn(op, fn);

    // register factory
    Registrar<OpImpl>::Register(
        //op + "_" + backend,
        {op, backend},
        [op]() {
            return std::make_unique<PyOpImpl>(op);
        });
}

void init_aidge_backend_python_bridge(py::module& m){
    m.def("register_python_impl", &register_python_impl, py::arg("g"), R"mydelimiter(
      Returns the number of nodes in a computing graph.

      :param g: The computing graph.
      :type g: :py:class:`aidge_core.GraphView`
      :returns: Number of nodes in the graph
      :rtype: int

      )mydelimiter");
    //////////////////////////////////////////////////////////////////////////////
}

PYBIND11_MODULE(aidge_backend_python_bridge, m) {
    init_aidge_backend_python_bridge(m);
}
