#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <opencv2/core.hpp>
#include <vector>

// Translation only. Estimate a robust ground offset from half-metre cells.
class GroundPlane {
  using V = cv::Vec3d;
  std::array<std::vector<V>, 1024> cells;
  double value = NAN, last = 0;
  std::vector<double> pending;
  static double median(std::vector<double> a) {
    std::sort(a.begin(), a.end());
    return .5 * (a[(a.size() - 1) / 2] + a[a.size() / 2]);
  }
  static double error(const V &p, const V &h) {
    return std::abs(p[0] * h[0] + p[1] * h[1] + h[2] - p[2]);
  }
  static bool solve(const std::vector<V> &pts, V &plane, double tol) {
    cv::Matx33d m = cv::Matx33d::zeros();
    V b(0, 0, 0);
    int n = 0;
    for (auto &p : pts) {
      if (tol > 0 && error(p, plane) >= tol)
        continue;
      V u(p[0], p[1], 1);
      m += u * u.t();
      b += p[2] * u;
      ++n;
    }
    if (n < 18 || n < .33 * pts.size() || std::abs(cv::determinant(m)) < 1e-6)
      return false;
    plane = m.solve(b, cv::DECOMP_CHOLESKY);
    return cv::checkRange(plane);
  }
  double measure(const std::vector<float4> &pts, double shift) {
    for (auto &c : cells)
      c.clear();
    for (size_t i = 0; i < pts.size(); i += 3) {
      auto p = pts[i];
      float d = p.x * p.x + p.y * p.y;
      double z = p.z + shift;
      if (!(d >= 4.41f && d < 56.25f && z > -1.5 && z < .15))
        continue;
      int k =
          (int(std::floor(2 * p.x)) + 16) * 32 + int(std::floor(2 * p.y)) + 16;
      cells[k].emplace_back(p.x, p.y, z);
    }
    std::vector<V> samples;
    for (auto &c : cells)
      if (c.size() >= 3) {
        std::stable_sort(c.begin(), c.end(),
                         [](const V &a, const V &b) { return a[2] < b[2]; });
        samples.push_back(c[c.size() / 4]);
      }
    if (samples.size() < 22)
      return NAN;
    V plane(0, 0, 0);
    double best = 1e9;
    for (int k = 0; k < 240; k += 3) {
      auto pick = [&](int j) -> const V & {
        return samples[(uint64_t(seeds[k + j]) * samples.size()) >> 32];
      };
      const V &p = pick(0);
      const V &q = pick(1);
      const V &r = pick(2);
      V normal = (q - p).cross(r - p);
      if (std::abs(normal[2]) <= 5)
        continue;
      V h(-normal[0] / normal[2], -normal[1] / normal[2],
          normal.dot(p) / normal[2]);
      if (std::hypot(h[0], h[1]) >= .21 || h[2] <= -1.25 || h[2] >= -.08)
        continue;
      double cost = 0;
      for (auto &a : samples)
        cost += std::min(.08, error(a, h));
      if (cost < best) {
        best = cost;
        plane = h;
      }
    }
    if (best == 1e9)
      return NAN;
    for (double tol : {.09, .065, .05})
      if (!solve(samples, plane, tol))
        return NAN;
    samples.clear();
    for (auto &c : cells)
      if (c.size() >= 3) {
        auto end = std::remove_if(c.begin(), c.end(), [&](const V &p) {
          return error(p, plane) >= .06;
        });
        if (end - c.begin() >= 3)
          samples.push_back(c[(end - c.begin()) / 2]);
      }
    if (!solve(samples, plane, 0) || plane[2] < -.999 || plane[2] > -.1 ||
        std::hypot(plane[0], plane[1]) > .21)
      return NAN;
    int sectors = 0;
    double sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
    std::vector<double> residual;
    for (auto &p : samples) {
      sectors |=
          1 << (int(std::floor((std::atan2(p[1], p[0]) + M_PI) * 4 / M_PI)) %
                8);
      residual.push_back(error(p, plane));
      sx += p[0];
      sy += p[1];
      xx += p[0] * p[0];
      yy += p[1] * p[1];
      xy += p[0] * p[1];
    }
    double n = samples.size();
    xx -= sx * sx / n;
    yy -= sy * sy / n;
    xy -= sx * sy / n;
    if (__builtin_popcount(sectors) < 4 ||
        (xx + yy - std::hypot(xx - yy, 2 * xy)) * .5 < n ||
        median(residual) > .035)
      return NAN;
    return plane[2] - shift;
  }
  double shift = 0;

public:
  uint32_t seeds[240];
  float update(const std::vector<float4> &pts, double stamp, float fallback) {
    if (stamp <= last || stamp - last > 1.) {
      value = NAN;
      shift = 0;
      pending.clear();
    }
    last = stamp;
    double z = measure(pts, shift);
    if (!std::isfinite(z) && !std::isfinite(value) && shift == 0) {
      z = measure(pts, -.313);
      if (std::isfinite(z))
        shift = -.313;
    }
    if (!std::isfinite(z))
      pending.clear();
    else if (!std::isfinite(value))
      value = z;
    else if (std::abs(z - value) > .09) {
      if (!pending.empty() && std::abs(z - median(pending)) > .035)
        pending.clear();
      pending.push_back(z);
      if (pending.size() >= 3) {
        value = median(pending);
        pending.clear();
      }
    } else {
      pending.clear();
      value += std::max(-.012, std::min(.012, .25 * (z - value)));
    }
    return std::isfinite(value) ? float(-value) : fallback;
  }
};
