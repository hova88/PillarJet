#pragma once
#include "postprocess.h"
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>
class ShortRange {
public:
  explicit ShortRange(const std::string &models);
  ~ShortRange();
  float estimate(const std::vector<float4> &raw, double stamp, float fallback);
  std::vector<Bndbox> infer(const std::vector<float4> &raw, float published_z,
                            float dz);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
