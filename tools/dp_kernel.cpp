// Frozen Stage 5 DP. Only the binary Set Cover entity path is specialised.
// Compile without fast-math. The reduced-cost cutoff affects the selected set.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <vector>
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Indices = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Triple = std::array<double, 3>;
constexpr int H = 32, K = 48;
static void check(bool ok) {
  if (!ok)
    throw py::value_error("Invalid Stage 5 DP shape or index");
}

// Input rows 0..6 of W are transposed weights, row 7 is bias.
static void pool(const double *w, const double *z, double scale,
                 double *weighted, double *sum, double *incident = nullptr) {
  for (int t = 0; t < H; t++) {
    double a = 0;
    for (int j = 0; j < 7; j++)
      a += z[j] * w[j * H + t];
    a = std::max(0., a + w[7 * H + t]);
    weighted[t] += a * scale;
    sum[t] += a;
    if (incident)
      incident[t] += a;
  }
}

class Entities {
  int m, n;
  std::vector<int> ptr, col;
  std::vector<unsigned char> transpose;
  Array rhs, c, weights, norm;
  std::vector<double> x, y, r, s, cap;
  std::vector<Triple> dm, atd, q, inc;
  py::object partition;

public:
  Entities(Indices p, Indices a, Array b, Array cost, Array w, Array nz)
      : rhs(b), c(cost), weights(w), norm(nz) {
    check(b.ndim() == 1 && cost.ndim() == 1 && cost.size() > K && b.size() > 0);
    m = b.size();
    n = cost.size();
    check(p.ndim() == 1 && p.size() == m + 1 && a.ndim() == 1 &&
          w.size() == 2 * 8 * H && nz.size() == 24);
    ptr.assign(p.data(), p.data() + p.size());
    col.assign(a.data(), a.data() + a.size());
    check(ptr.front() == 0 && ptr.back() == a.size() &&
          std::is_sorted(ptr.begin(), ptr.end()));
    for (int j : col)
      check(j >= 0 && j < n);
    transpose.resize(size_t(n) * m);
    for (int i = 0; i < m; i++)
      for (int u = ptr[i]; u < ptr[i + 1]; u++)
        transpose[size_t(col[u]) * m + i] = 1;
    x.resize(n);
    y.resize(m);
    r.resize(n);
    s.resize(m);
    cap.resize(n);
    dm.resize(m);
    inc.resize(m);
    atd.resize(n);
    q.resize(n);
    partition = py::module_::import("numpy").attr("argpartition");
  }

  Array run(Array primal, Array dual, Array lb, Array ub, Indices top) {
    int k = top.size();
    check(k >= 2 && k <= 3 && primal.size() == n && dual.size() == m &&
          lb.size() == n && ub.size() == n);
    const int *js = top.data();
    for (int t = 0; t < k; t++)
      check(js[t] >= 0 && js[t] < n);
    for (int j = 0; j < n; j++)
      x[j] = float(primal.data()[j]);
    std::fill(r.begin(), r.end(), 0.);
    std::fill(atd.begin(), atd.end(), Triple{});
    int priced = 0;
    for (int i = 0; i < m; i++) {
      y[i] = float(dual.data()[i]);
      if (y[i] <= 1e-9)
        y[i] = 0;
      priced += y[i] > 1e-6;
      // Accumulate both A x and A^T y in ascending index order.
      double activity = 0;

      for (int u = ptr[i]; u < ptr[i + 1]; u++) {
        int j = col[u];
        activity += x[j];
        r[j] += y[i];
      }
      s[i] = activity - rhs.data()[i];
      // Scatter deficits only for rows affected by at least one fixing.
      bool any = false;
      for (int t = 0; t < k; t++) {
        inc[i][t] = transpose[size_t(js[t]) * m + i];
        dm[i][t] = std::max(0., inc[i][t] * x[js[t]] - s[i]);
        any |= dm[i][t] > 0;
      }
      if (any)
        for (int u = ptr[i]; u < ptr[i + 1]; u++) {
          auto &a = atd[col[u]];
          for (int t = 0; t < 3; t++)
            a[t] += dm[i][t];
        }
    }
    Array scores({k, n});
    for (int j = 0; j < n; j++) {
      r[j] = c.data()[j] - r[j];
      if (std::abs(r[j]) <= 1e-6)
        r[j] = 0;
      cap[j] = ub.data()[j] - x[j];
      bool free = lb.data()[j] < ub.data()[j];
      bool eligible = free && (r[j] > 0 || (x[j] > 1e-6 && x[j] < 1 - 1e-6));
      double factor = eligible ? cap[j] / (.01 + std::max(0., r[j])) : 0;
      double score = free && r[j] != 0 ? -1. / (std::abs(r[j]) + .001) : 1.;
      for (int t = 0; t < k; t++) {
        q[j][t] = j == js[t] ? 0. : atd[j][t] * factor;
        scores.mutable_data()[t * n + j] = j == js[t] ? 2. : score;
      }
    }
    // Same partition implementation as the reference, including boundary ties.
    Indices chosen = partition(scores, K).cast<Indices>();
    check(chosen.size() == k * n);
    Array out({k, 5 * H});
    std::fill_n(out.mutable_data(), out.size(), 0.);
    auto nz = norm.data();
    for (int i = 0; i < m; i++)
      if (y[i] > 1e-6) {
        Triple pressure{};
        for (int u = ptr[i]; u < ptr[i + 1]; u++)
          for (int t = 0; t < 3; t++)
            pressure[t] += q[col[u]][t];
        double z[7] = {y[i], std::log1p(std::max(0., s[i])),
                       double(ptr[i + 1] - ptr[i])};
        for (int j = 0; j < 3; j++)
          z[j] = (z[j] - nz[j]) / nz[j + 6];
        for (int t = 0; t < k; t++) {
          z[3] = inc[i][t];
          z[4] = std::log1p(std::max(0., pressure[t]));
          z[5] = dm[i][t];
          z[6] = x[js[t]];
          for (int j = 3; j < 6; j++)
            z[j] = (z[j] - nz[j]) / nz[j + 6];
          double *o = out.mutable_data() + t * 5 * H;
          pool(weights.data(), z, y[i], o, o + H,
               inc[i][t] ? o + 2 * H : nullptr);
        }
      }
    for (int t = 0; t < k; t++) {
      double *o = out.mutable_data() + t * 5 * H;
      for (int u = 0; u < K; u++) {
        int j = chosen.data()[t * n + u];
        check(j >= 0 && j < n);
        double z[7] = {r[j],
                       x[j],
                       std::log1p(std::max(0., q[j][t])),
                       std::log1p(std::max(0., atd[j][t])),
                       cap[j],
                       std::abs(r[j]),
                       x[js[t]]};
        for (int l = 0; l < 6; l++)
          z[l] = (z[l] - nz[12 + l]) / nz[18 + l];
        pool(weights.data() + 8 * H, z, std::abs(r[j]), o + 3 * H, o + 4 * H);
      }
      for (int j = 0; j < H; j++) {
        o[H + j] /= std::max(1, priced);
        o[4 * H + j] /= K;
      }
    }
    return out;
  }
};
PYBIND11_MODULE(_dp_kernel, mod) {
  py::class_<Entities>(mod, "Entities")
      .def(py::init<Indices, Indices, Array, Array, Array, Array>())
      .def("run", &Entities::run);
}
