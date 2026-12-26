#include "short_range.h"
#include "ground_plane.h"
#include <NvInfer.h>
#include <chrono>
#include <climits>
#include <fstream>
#include <map>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

extern "C" int setup(float *, int);
extern "C" int gpu_encode(const float4 *, int, void *, int, int, float);
extern "C" void *fast_init(const char *, int);
extern "C" void *fast_bev(void *);
extern "C" void fast_free(void *);
extern "C" int fast_run(void *, const float *, int, void *, void *, void *,
                        cudaStream_t);
// 288 pillars at 0.16 m, x [-15.36,30.72), y [-23.04,23.04).
// The output stays x [-12,30], y [-20,20]. Shift is a multiple of stride 16.
constexpr int side = 288;
constexpr int shift = 48;
struct SRBox {
  float x, y, z, w, l, h, yaw, score, cls;
};
struct SRResult {
  int count;
  SRBox boxes[4096];
};
extern "C" int extract(float *, float *, float *, float *, float *, int, float,
                       float, float, float, SRResult *);
namespace {
void need(bool ok, const std::string &s) {
  if (!ok)
    throw std::runtime_error("Short Range " + s);
}
struct Log final : nvinfer1::ILogger {
  void log(Severity s, const char *text) noexcept override {
    if (s <= Severity::kERROR)
      fprintf(stderr, "Short Range TRT %s\n", text);
  }
};
bool vehicle(int id) { return id == 0 || id == 1 || id == 3; }
cv::RotatedRect rect(const Bndbox &a) {
  return {{a.x, a.y}, {a.w, a.l}, float(-a.rt * 180. / M_PI)};
}
} // namespace
struct ShortRange::Impl {
  Log logger;
  GroundPlane plane;
  std::unique_ptr<nvinfer1::IRuntime> rt;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx;
  std::vector<void *> io;
  std::map<std::string, float *> bindings;
  SRResult result;
  void *backbone = nullptr;
  ~Impl() {
    if (backbone)
      fast_free(backbone);
    for (auto p : io)
      if (p)
        cudaFree(p);
  }
  void execute() {
    auto log_time = std::getenv("CP_DETAILED");
    auto start = std::chrono::steady_clock::now();
    need(fast_run(backbone, nullptr, shift, bindings.at("f2"),
                  bindings.at("f3"), bindings.at("f4"), nullptr) == 0,
         "backbone execution");
    if (log_time)
      need(cudaDeviceSynchronize() == cudaSuccess, "backbone sync");
    auto middle = std::chrono::steady_clock::now();
    need(ctx->executeV2(io.data()), "head execution");
    if (log_time)
      fprintf(stderr, "backbone %.3f head %.3f\n",
              std::chrono::duration<double, std::milli>(middle - start).count(),
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - middle)
                  .count());
  }
};
ShortRange::~ShortRange() = default;
ShortRange::ShortRange(const std::string &dir) : impl_(new Impl) {
  auto &m = *impl_;
  float pfn[1232];
  need(bool(std::ifstream(dir + "/short_range.pfn", std::ios::binary)
                .read((char *)pfn, sizeof(pfn))),
       "missing PFN");
  need(bool(std::ifstream(dir + "/plane_seeds.bin", std::ios::binary)
                .read((char *)m.plane.seeds, sizeof(m.plane.seeds))),
       "missing seeds");
  need(setup(pfn, 1232) == 0, "CUDA setup");
  m.backbone = fast_init((dir + "/convnext.bin").c_str(), side);
  need(m.backbone != nullptr, "backbone");
  std::ifstream file(dir + "/head_" + std::to_string(side) + ".engine",
                     std::ios::binary);
  need(file.good(), "engine file");
  std::vector<char> data((std::istreambuf_iterator<char>(file)), {});
  m.rt.reset(nvinfer1::createInferRuntime(m.logger));
  need(bool(m.rt), "runtime");
  m.engine.reset(m.rt->deserializeCudaEngine(data.data(), data.size()));
  need(bool(m.engine), "engine mismatch");
  m.ctx.reset(m.engine->createExecutionContext());
  need(bool(m.ctx), "context");
  m.io.resize(m.engine->getNbBindings(), nullptr);
  need(m.io.size() == 8, "input and output count");
  for (int i = 0; i < int(m.io.size()); ++i) {
    auto d = m.ctx->getBindingDimensions(i);
    std::string name = m.engine->getBindingName(i);
    bool input = m.engine->bindingIsInput(i);
    need(d.nbDims == 4 && d.d[0] == 1, "binding dimensions");
    int pixels = side / 4, channels = 0;
    if (input) {
      need(name == "f2" || name == "f3" || name == "f4", "feature name");
      pixels = side >> (name[1] - '0');
      channels = 192;
      need(m.engine->getBindingDataType(i) == nvinfer1::DataType::kHALF &&
               d.d[1] == pixels && d.d[2] == pixels && d.d[3] == channels,
           "feature shape");
    } else {
      need(name == "heatmap" || name == "reg" || name == "height" ||
               name == "dim" || name == "rot",
           "head tensor name");
      channels = name == "heatmap"  ? 5
                 : name == "height" ? 1
                 : name == "dim"    ? 3
                                    : 2;
      need(m.engine->getBindingDataType(i) == nvinfer1::DataType::kFLOAT &&
               d.d[1] == channels && d.d[2] == pixels && d.d[3] == pixels,
           "output shape");
    }
    need(cudaMalloc(&m.io[i], size_t(channels) * pixels * pixels *
                                  (input ? 2 : 4)) == cudaSuccess,
         "CUDA allocation");
    m.bindings[name] = static_cast<float *>(m.io[i]);
  }
  need(cudaMemset(fast_bev(m.backbone), 0, size_t(32) * side * side * 2) ==
           cudaSuccess,
       "warmup buffer");
  m.execute();
  need(cudaDeviceSynchronize() == cudaSuccess, "warmup");
}
float ShortRange::estimate(const std::vector<float4> &raw, double stamp,
                           float fallback) {
  return impl_->plane.update(raw, stamp, fallback);
}
std::vector<Bndbox> ShortRange::infer(const std::vector<float4> &pts,
                                      float published_z, float dz) {
  auto &m = *impl_;
  auto &b = m.bindings;
  need(!pts.empty() && pts.size() <= size_t(INT_MAX), "input size");
  auto start = std::chrono::steady_clock::now();
  int used = gpu_encode(pts.data(), static_cast<int>(pts.size()),
                        fast_bev(m.backbone), side, shift, dz);
  if (used == 0)
    return {};
  need(used > 0, "empty or invalid point cloud " + std::to_string(used));
  if (std::getenv("CP_DETAILED")) {
    need(cudaDeviceSynchronize() == cudaSuccess, "encoder sync");
    fprintf(stderr, "encoder %.3f n %d\n",
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start)
                .count(),
            used);
  }
  m.execute();
  int n =
      extract(b.at("heatmap"), b.at("reg"), b.at("height"), b.at("dim"),
              b.at("rot"), side / 4, .64f, dz, .10f, shift * .16f, &m.result);
  need(n >= 0 && n <= 4096, "decode");
  const int labels[] = {0, 1, 3, 7, 8};
  auto first = m.result.boxes;
  for (int i = 0; i < n; ++i) {
    auto &a = first[i];
    need(std::isfinite(a.score) && std::isfinite(a.x) && std::isfinite(a.y) &&
             std::isfinite(a.z) && std::isfinite(a.yaw) &&
             std::isfinite(a.w + a.l + a.h) && std::min({a.w, a.l, a.h}) > 0 &&
             a.cls >= 0 && a.cls < 5,
         "invalid output");
  }
  std::stable_sort(first, first + n, [](const SRBox &a, const SRBox &b) {
    return a.score > b.score;
  });
  std::vector<Bndbox> nms, out;
  for (int i = 0; i < n; ++i) {
    auto &r = first[i];
    // The legacy publisher negates rt. Keep its width/length order and Z
    // convention.
    Bndbox a(r.x, r.y, r.z + published_z, r.w, r.l, r.h, 0, 0, -r.yaw,
             labels[int(r.cls)], r.score);
    bool discard = false;
    for (auto &x : nms)
      if (std::hypot(a.x - x.x, a.y - x.y) <
          std::max(.5f, std::min(1.5f, .65f * std::min(a.w, x.w)))) {
        discard = true;
        break;
      }
    if (discard)
      continue;
    nms.push_back(a);
    if (vehicle(a.id))
      for (auto &x : out)
        if (vehicle(x.id)) {
          std::vector<cv::Point2f> poly;
          if (cv::rotatedRectangleIntersection(rect(a), rect(x), poly) &&
              poly.size() >= 3 &&
              std::abs(cv::contourArea(poly)) >
                  .8 * std::min(a.w * a.l, x.w * x.l)) {
            discard = true;
            break;
          }
        }
    if (!discard)
      out.push_back(a);
  }
  return out;
}
