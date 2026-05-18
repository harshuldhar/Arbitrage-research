#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>

namespace py = pybind11;

py::array_t<int> compute_signals(py::array_t<double> spread, int window, double entry_z, double exit_z) {
    py::buffer_info buf = spread.request();
    double *ptr = static_cast<double *>(buf.ptr);
    size_t size = buf.size;

    auto result = py::array_t<int>(size);
    py::buffer_info res_buf = result.request();
    int *res_ptr = static_cast<int *>(res_buf.ptr);

    int position = 0;

    for (size_t i = 0; i < size; i++) {
        if (i < (size_t)window - 1) {
            res_ptr[i] = 0;
            continue;
        }

        double sum = 0.0;
        for (size_t j = i - window + 1; j <= i; j++) {
            sum += ptr[j];
        }
        double mean = sum / window;

        double var_sum = 0.0;
        for (size_t j = i - window + 1; j <= i; j++) {
            var_sum += (ptr[j] - mean) * (ptr[j] - mean);
        }
        double stddev = std::sqrt(var_sum / window);
        
        double z_score = (stddev == 0) ? 0 : (ptr[i] - mean) / stddev;

        if (position == 0) {
            if (z_score > entry_z) position = -1; // short spread
            else if (z_score < -entry_z) position = 1; // long spread
        } else if (position == -1 && z_score < exit_z) {
            position = 0; // exit
        } else if (position == 1 && z_score > -exit_z) {
            position = 0; // exit
        }

        res_ptr[i] = position;
    }

    return result;
}

PYBIND11_MODULE(_statarb_cpp, m) {
    m.def("compute_signals", &compute_signals, "Compute z-score trading signals");
}
