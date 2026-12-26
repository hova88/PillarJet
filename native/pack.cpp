// CPU training packer. One stable counting pass instead of sorting by pillar.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
constexpr int side = 288, plane = side * side;
struct Bin {
  int count, start;
  float x, y, z;
};
thread_local std::vector<Bin> grid;
thread_local std::vector<int> keys;
} // namespace
extern "C" int pj_pack(const float *p, int n, float *features, int64_t *indices,
                       int64_t *cells, int *rows) noexcept {
  try {
    grid.resize(plane);
    keys.resize(n);
    for (int inner = 0; inner <= 1; ++inner) {
      std::fill(grid.begin(), grid.end(), Bin{});
      for (int i = 0; i < n; ++i) {
        keys[i] = -1;
        const float x = p[4 * i], y = p[4 * i + 1], z = p[4 * i + 2],
                    ay = std::abs(y);
        if (!(std::abs(x) < 36 && ay < 26 && z >= -3 && z < 5))
          continue;
        if (inner && (x < -12 || x > 30 || ay > 20))
          continue;
        if ((x >= -1 && x <= 2 && ay <= 1) ||
            (x >= -1 && x <= 1.5f && ay <= 2 && z >= 1.86f) ||
            (x >= .5f && x <= 1 && ay <= 1.5f && z >= .76f && z <= 1.46f))
          continue;
        const int u = int(x / .16f + 224) - 128, v = int(y / .16f + 224) - 80;
        if (unsigned(u) >= side || unsigned(v) >= side)
          continue;
        int k = v * side + u;
        auto &b = grid[k];
        if (b.count == 32)
          continue;
        keys[i] = k;
        ++b.count;
        b.x += x;
        b.y += y;
        b.z += z;
      }
      int used = 0, num = 0;
      for (int k = 0; k < plane; ++k) {
        auto &b = grid[k];
        if (!b.count)
          continue;
        b.start = used;
        used += b.count;
        cells[num++] = k;
        b.x /= b.count;
        b.y /= b.count;
        b.z /= b.count;
      }
      if (num > 64000)
        continue;
      int pad = used;
      for (int j = 0; j < num; ++j) {
        auto &b = grid[cells[j]];
        std::fill_n(indices + b.start, b.count, j);
        if (b.count < 32) {
          indices[pad] = j;
          std::fill_n(features + 10 * pad++, 10, 0.f);
        }
      }
      for (int i = 0; i < n; ++i) {
        int k = keys[i];
        if (k < 0)
          continue;
        auto &b = grid[k];
        float *f = features + 10 * b.start++;
        const float x = p[4 * i], y = p[4 * i + 1], z = p[4 * i + 2];
        f[0] = x;
        f[1] = y;
        f[2] = z;
        f[3] = 0;
        f[4] = x - b.x;
        f[5] = y - b.y;
        f[6] = z - b.z;
        f[7] = x - float((k % side - 95.5) * .16);
        f[8] = y - float((k / side - 143.5) * .16);
        f[9] = z - 1;
      }
      *rows = pad;
      return num;
    }
    return -1;
  } catch (...) {
    return -2;
  }
}
