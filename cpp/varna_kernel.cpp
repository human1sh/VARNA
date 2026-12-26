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

inline void project_simplex_duchi(std::vector<double>& v, std::vector<double>& u) {
    const std::size_t p = v.size();
    u = v;
    std::sort(u.begin(), u.end(), std::greater<double>());
    double cssv = 0.0;
    std::size_t rho = 0;
    for (std::size_t j = 0; j < p; ++j) {
        cssv += u[j];
        const double t = (cssv - 1.0) / static_cast<double>(j + 1);
        if (u[j] - t > 0.0) {
            rho = j;
        }
    }
    double sum_rho = 0.0;
    for (std::size_t j = 0; j <= rho; ++j) {
        sum_rho += u[j];
    }
    const double theta = (sum_rho - 1.0) / static_cast<double>(rho + 1);
    for (std::size_t j = 0; j < p; ++j) {
        v[j] = std::max(v[j] - theta, 0.0);
    }
}

py::array_t<double> solve_fcls_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> pixels,
    py::array_t<double, py::array::c_style | py::array::forcecast> endmembers,
    double step_size,
    int max_iter,
    double tol) {
    if (pixels.ndim() != 2 || endmembers.ndim() != 2) {
        throw std::invalid_argument("Expected pixels(N,B) and endmembers(B,P)");
    }
    const std::size_t n = static_cast<std::size_t>(pixels.shape(0));
    const std::size_t b = static_cast<std::size_t>(pixels.shape(1));
    const std::size_t p = static_cast<std::size_t>(endmembers.shape(1));
    if (static_cast<std::size_t>(endmembers.shape(0)) != b) {
        throw std::invalid_argument("Band dimension mismatch in solve_fcls_batch");
    }

    py::array_t<double> out({n, p});
    const double* px = pixels.data();
    const double* em = endmembers.data();
    double* dst = out.mutable_data();

    py::gil_scoped_release release;

    // Precompute Gram matrix G = M^T M (P x P)
    std::vector<double> G(p * p, 0.0);
    for (std::size_t r = 0; r < p; ++r) {
        for (std::size_t c = 0; c < p; ++c) {
            double acc = 0.0;
            for (std::size_t k = 0; k < b; ++k) {
                acc += em[k * p + r] * em[k * p + c];
            }
            G[r * p + c] = acc;
        }
    }

    std::vector<double> mty(p);
    std::vector<double> a(p);
    std::vector<double> a_prev(p);
    std::vector<double> grad(p);
    std::vector<double> u(p);
    const double init_val = 1.0 / static_cast<double>(p);

    for (std::size_t i = 0; i < n; ++i) {
        const double* y = px + i * b;
        for (std::size_t r = 0; r < p; ++r) {
            double acc = 0.0;
            for (std::size_t k = 0; k < b; ++k) {
                acc += em[k * p + r] * y[k];
            }
            mty[r] = acc;
            a[r] = init_val;
        }

        for (int it = 0; it < max_iter; ++it) {
            a_prev = a;
            for (std::size_t r = 0; r < p; ++r) {
                double ga = 0.0;
                const double* g_row = G.data() + r * p;
                for (std::size_t c = 0; c < p; ++c) {
                    ga += g_row[c] * a_prev[c];
                }
                grad[r] = ga - mty[r];
                a[r] = a_prev[r] - step_size * grad[r];
            }
            project_simplex_duchi(a, u);
            double diff = 0.0;
            for (std::size_t r = 0; r < p; ++r) {
                diff = std::max(diff, std::abs(a[r] - a_prev[r]));
            }
            if (diff < tol) {
                break;
            }
        }

        double* out_row = dst + i * p;
        for (std::size_t r = 0; r < p; ++r) {
            out_row[r] = a[r];
        }
    }
    return out;
}

std::pair<py::array_t<double>, py::array_t<double>> solve_elmm_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> pixels,
    py::array_t<double, py::array::c_style | py::array::forcecast> endmembers,
    double step_size,
    int max_iter,
    int inner_pgd_steps,
    double psi_min,
    double psi_max,
    double tol) {
    if (pixels.ndim() != 2 || endmembers.ndim() != 2) {
        throw std::invalid_argument("Expected pixels(N,B) and endmembers(B,P)");
    }
    const std::size_t n = static_cast<std::size_t>(pixels.shape(0));
    const std::size_t b = static_cast<std::size_t>(pixels.shape(1));
    const std::size_t p = static_cast<std::size_t>(endmembers.shape(1));
    if (static_cast<std::size_t>(endmembers.shape(0)) != b) {
        throw std::invalid_argument("Band dimension mismatch in solve_elmm_batch");
    }

    py::array_t<double> out_a({n, p});
    py::array_t<double> out_psi(n);
    const double* px = pixels.data();
    const double* em = endmembers.data();
    double* dst_a = out_a.mutable_data();
    double* dst_psi = out_psi.mutable_data();

    {
        py::gil_scoped_release release;

        std::vector<double> G(p * p, 0.0);
        for (std::size_t r = 0; r < p; ++r) {
            for (std::size_t c = 0; c < p; ++c) {
                double acc = 0.0;
                for (std::size_t k = 0; k < b; ++k) {
                    acc += em[k * p + r] * em[k * p + c];
                }
                G[r * p + c] = acc;
            }
        }

        std::vector<double> mty(p);
        std::vector<double> a(p);
        std::vector<double> a_prev(p);
        std::vector<double> a_inner(p);
        std::vector<double> u(p);
        const double init_val = 1.0 / static_cast<double>(p);

        for (std::size_t i = 0; i < n; ++i) {
            const double* y = px + i * b;
            for (std::size_t r = 0; r < p; ++r) {
                double acc = 0.0;
                for (std::size_t k = 0; k < b; ++k) {
                    acc += em[k * p + r] * y[k];
                }
                mty[r] = acc;
                a[r] = init_val;
            }

            // Initialize psi from uniform abundance
            double s_dot_y = 0.0;
            double s_dot_s = 0.0;
            for (std::size_t r = 0; r < p; ++r) {
                s_dot_y += a[r] * mty[r];
                double ga = 0.0;
                const double* g_row = G.data() + r * p;
                for (std::size_t c = 0; c < p; ++c) {
                    ga += g_row[c] * a[c];
                }
                s_dot_s += a[r] * ga;
            }
            double psi = std::clamp(s_dot_y / (s_dot_s + 1e-12), psi_min, psi_max);

            for (int it = 0; it < max_iter; ++it) {
                a_prev = a;
                const double psi_prev = psi;
                const double inv_psi = 1.0 / std::max(psi, 1e-12);

                for (int pgd = 0; pgd < inner_pgd_steps; ++pgd) {
                    a_inner = a;
                    for (std::size_t r = 0; r < p; ++r) {
                        double ga = 0.0;
                        const double* g_row = G.data() + r * p;
                        for (std::size_t c = 0; c < p; ++c) {
                            ga += g_row[c] * a_inner[c];
                        }
                        a[r] = a_inner[r] - step_size * (ga - inv_psi * mty[r]);
                    }
                    project_simplex_duchi(a, u);
                }

                // Closed-form illumination scaling update
                s_dot_y = 0.0;
                s_dot_s = 0.0;
                for (std::size_t r = 0; r < p; ++r) {
                    s_dot_y += a[r] * mty[r];
                    double ga = 0.0;
                    const double* g_row = G.data() + r * p;
                    for (std::size_t c = 0; c < p; ++c) {
                        ga += g_row[c] * a[c];
                    }
                    s_dot_s += a[r] * ga;
                }
                psi = std::clamp(s_dot_y / (s_dot_s + 1e-12), psi_min, psi_max);

                double diff = std::abs(psi - psi_prev);
                for (std::size_t r = 0; r < p; ++r) {
                    diff = std::max(diff, std::abs(a[r] - a_prev[r]));
                }
                if (diff < tol) {
                    break;
                }
            }

            double* out_row = dst_a + i * p;
            for (std::size_t r = 0; r < p; ++r) {
                out_row[r] = a[r];
            }
            dst_psi[i] = psi;
        }
    }

    return {out_a, out_psi};
}

}  // namespace

PYBIND11_MODULE(varna_kernel, m) {
    m.doc() = "VARNA C++17 fast hyperspectral RX / Norm-ACE / FCLS / ELMM kernel";
    m.def("mahalanobis_batch", &mahalanobis_batch,
          "Compute exact Mahalanobis quadratic form (x-mu)^T Sigma^-1 (x-mu) in C++17");
    m.def("norm_ace_batch", &norm_ace_batch,
          "Compute L2-normalized shadow-invariant ACE scores in C++17");
    m.def("solve_fcls_batch", &solve_fcls_batch,
          "Solve Fully Constrained Least Squares (FCLS) unmixing in C++17");
    m.def("solve_elmm_batch", &solve_elmm_batch,
          "Solve illumination-invariant Extended Linear Mixing Model (ELMM) in C++17");
}
