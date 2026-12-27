// labext: a tiny C++ extension for Python, built with CMake + pybind11.
//   burn(n)        - CPU loop that keeps holding the GIL while it runs
//   burn_nogil(n)  - the same loop, but releases the GIL first (py::gil_scoped_release)
//   sum_f32(a)     - sums a float32 numpy array through a raw pointer
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

static double spin(long n) {
    double x = 1.0;
    for (long i = 0; i < n; ++i) x = x * 1.0000001 + 1e-9;   // dependent chain: cannot be skipped
    return x;
}

double burn(long n) { return spin(n); }

double burn_nogil(long n) {
    py::gil_scoped_release release;      // other Python threads may run until this object is destroyed
    return spin(n);
}

double sum_f32(py::array_t<float, py::array::c_style | py::array::forcecast> a) {
    auto buf = a.request();
    // raw pointer into numpy's memory: no copy when the caller passes a C-contiguous float32 array;
    // forcecast/c_style make pybind11 convert (copy) any other input before this function runs
    const float* p = static_cast<const float*>(buf.ptr);
    double s = 0;
    for (py::ssize_t i = 0; i < buf.size; ++i) s += p[i];
    return s;
}

PYBIND11_MODULE(labext, m) {
    m.def("burn", &burn);
    m.def("burn_nogil", &burn_nogil);
    m.def("sum_f32", &sum_f32);
}
