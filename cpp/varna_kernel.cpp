#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

py::array_t<double> mahalanobis_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> pixels,
    py::array_t<double, py::array::c_style | py::array::forcecast> mu,
    py::array_t<double, py::array::c_style | py::array::forcecast> inv_cov) {
    if (pixels.ndim() != 2 || mu.ndim() != 1 || inv_cov.ndim() != 2) {
        throw std::invalid_argument("Expected pixels(N,B), mu(B), inv_cov(B,B)");
    }
    const std::size_t n = static_cast<std::size_t>(pixels.shape(0));
    const std::size_t b = static_cast<std::size_t>(pixels.shape(1));
    if (static_cast<std::size_t>(mu.shape(0)) != b ||
        static_cast<std::size_t>(inv_cov.shape(0)) != b ||
        static_cast<std::size_t>(inv_cov.shape(1)) != b) {
        throw std::invalid_argument("Shape mismatch in mahalanobis_batch");
    }

    py::array_t<double> out(n);
    const double* px = pixels.data();
    const double* m = mu.data();
    const double* ic = inv_cov.data();
    double* dst = out.mutable_data();

    // Release GIL for deterministic multi-core / pure C++17 execution
    py::gil_scoped_release release;
    std::vector<double> d(b);
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = px + i * b;
        for (std::size_t k = 0; k < b; ++k) {
            d[k] = row[k] - m[k];
        }
        double acc = 0.0;
        for (std::size_t r = 0; r < b; ++r) {
            const double* ic_row = ic + r * b;
            double inner = 0.0;
            for (std::size_t c = 0; c < b; ++c) {
                inner += ic_row[c] * d[c];
            }
            acc += d[r] * inner;
        }
        dst[i] = acc;
    }
    return out;
}

py::array_t<double> norm_ace_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> pixels,
    py::array_t<double, py::array::c_style | py::array::forcecast> mu,
    py::array_t<double, py::array::c_style | py::array::forcecast> inv_cov,
    py::array_t<double, py::array::c_style | py::array::forcecast> s_inv,
    double denom_s) {
    const std::size_t n = static_cast<std::size_t>(pixels.shape(0));
    const std::size_t b = static_cast<std::size_t>(pixels.shape(1));
    if (static_cast<std::size_t>(mu.shape(0)) != b ||
        static_cast<std::size_t>(inv_cov.shape(0)) != b ||
        static_cast<std::size_t>(inv_cov.shape(1)) != b ||
        static_cast<std::size_t>(s_inv.shape(0)) != b) {
        throw std::invalid_argument("Shape mismatch in norm_ace_batch");
    }

    py::array_t<double> out(n);
    const double* px = pixels.data();
    const double* m = mu.data();
    const double* ic = inv_cov.data();
    const double* si = s_inv.data();
    double* dst = out.mutable_data();

    py::gil_scoped_release release;
    std::vector<double> d(b);
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = px + i * b;
        double norm2 = 0.0;
        for (std::size_t k = 0; k < b; ++k) {
            norm2 += row[k] * row[k];
        }
        const double inv_norm = 1.0 / std::max(std::sqrt(norm2), 1e-12);
        double num = 0.0;
        for (std::size_t k = 0; k < b; ++k) {
            d[k] = row[k] * inv_norm - m[k];
            num += d[k] * si[k];
        }
        double denom_x = 0.0;
        for (std::size_t r = 0; r < b; ++r) {
            const double* ic_row = ic + r * b;
            double inner = 0.0;
            for (std::size_t c = 0; c < b; ++c) {
                inner += ic_row[c] * d[c];
            }
            denom_x += d[r] * inner;
        }
        const double val = (num * num) / (denom_s * (denom_x + 1e-12));
        dst[i] = std::clamp(val, 0.0, 1.0);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(varna_kernel, m) {
    m.doc() = "VARNA C++17 fast hyperspectral RX / Norm-ACE quadratic kernel";
    m.def("mahalanobis_batch", &mahalanobis_batch,
          "Compute exact Mahalanobis quadratic form (x-mu)^T Sigma^-1 (x-mu) in C++17");
    m.def("norm_ace_batch", &norm_ace_batch,
          "Compute L2-normalized shadow-invariant ACE scores in C++17");
}
