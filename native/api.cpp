#include "short_range.h"
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace {
std::unique_ptr<ShortRange> detector;
std::mutex lock;
thread_local std::string error;
} // namespace
extern "C" const char *pj_error() { return error.c_str(); }

extern "C" int pj_load(const char *dir) {
  std::lock_guard<std::mutex> guard(lock);
  try {
    if (detector)
      throw std::runtime_error("Use one model per process");
    detector.reset(new ShortRange(dir));
    return 0;
  } catch (const std::exception &e) {
    error = e.what();
    return -1;
  }
}

// Packed rows: x y z length width height yaw score class. Input may be
// unaligned.
extern "C" int pj_run(const float *input, int count, double stamp, int align,
                      float *dz, float *output, int capacity) {
  std::lock_guard<std::mutex> guard(lock);
  try {
    if (!detector || count < 1 || count > 4000000)
      throw std::runtime_error("Invalid input or unloaded model");
    std::vector<float4> cloud(count);
    std::memcpy(cloud.data(), input, count * sizeof(float4));
    if (align)
      *dz = detector->estimate(cloud, stamp, *dz);
    auto boxes = detector->infer(cloud, 0, *dz);
    if (int(boxes.size()) > capacity)
      throw std::runtime_error("Box buffer overflow");
    for (auto &b : boxes) {
      const int labels[] = {0, 1, -1, 2, -1, -1, -1, 3, 4};
      float row[] = {b.x,
                     b.y,
                     b.z,
                     b.l,
                     b.w,
                     b.h,
                     std::remainder(-b.rt - float(M_PI_2), float(2 * M_PI)),
                     b.score,
                     float(labels[b.id])};
      std::copy(row, row + 9, output);
      output += 9;
    }
    return int(boxes.size());
  } catch (const std::exception &e) {
    error = e.what();
    return -1;
  }
}
extern "C" void pj_close() {
  std::lock_guard<std::mutex> guard(lock);
  detector.reset();
}
