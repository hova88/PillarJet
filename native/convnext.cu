// Native NHWC ConvNeXt front end. All 10 blocks and all five stages use the
// original learned weights. The pyramid, shared convolution and heads stay in
// TRT.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpfast {
static void check(int rc, int line) {
  if (rc)
    throw std::runtime_error("ConvNeXt status " + std::to_string(rc) +
                             " line " + std::to_string(line));
}
#define CC(expr) check((int)(expr), __LINE__)
constexpr size_t workspace_bytes = 16u << 20;

__global__ void crop(const float *__restrict__ bev, half *__restrict__ out,
                     int side, int shift) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= side * side)
    return;
  int i =
      (p / side + 224 - side / 2) * 448 + (p % side + 224 - side / 2 + shift);
#pragma unroll
  for (int c = 0; c < 32; c++)
    out[p * 32 + c] = __float2half(bev[c * 448 * 448 + i]);
}

template <int C, int R = 8>
__global__ void dw7(const half2 *__restrict__ x, half2 *__restrict__ y,
                    const half2 *__restrict__ w, int side) {
  constexpr int K = C / 2;
  int q = blockDim.x * blockIdx.x + threadIdx.x;
  if (q >= K * side)
    return;
  int col = q / K, ch = q % K, row = blockIdx.y * R;
  half2 a[R];
#pragma unroll
  for (int r = 0; r < R; r++)
    a[r] = w[49 * K + ch];
#pragma unroll 1
  for (int dx = 0; dx < 7; dx++) {
    int xx = col + dx - 3;
    if ((unsigned)xx >= (unsigned)side)
      continue;
    half2 v[R + 6], f[7];
#pragma unroll
    for (int j = 0; j < R + 6; j++) {
      int yy = row + j - 3;
      v[j] = ((unsigned)yy < (unsigned)side) ? x[(yy * side + xx) * K + ch]
                                             : __float2half2_rn(0.f);
    }
#pragma unroll
    for (int j = 0; j < 7; j++)
      f[j] = w[(j * 7 + dx) * K + ch];
#pragma unroll
    for (int j = 0; j < 7; j++)
#pragma unroll
      for (int r = 0; r < R; r++)
        a[r] = __hfma2(v[r + j], f[j], a[r]);
  }
#pragma unroll
  for (int r = 0; r < R; r++)
    if (row + r < side)
      y[((row + r) * side + col) * K + ch] = a[r];
}

template <int C, bool Down>
__global__ void normalize(const half2 *__restrict__ x, half2 *__restrict__ out,
                          const half2 *__restrict__ w, int side, float eps) {
  constexpr int N = C == 32 ? 16 : 32, groups = C / (2 * N), K = C / 2;
  const int t = blockDim.x * blockIdx.x + threadIdx.x;
  int p = t / N, lane = t % N;
  if (p >= side * side)
    return;
  float2 a[groups];
  float sum = 0, ss = 0;
#pragma unroll
  for (int i = 0; i < groups; i++) {
    a[i] = __half22float2(x[p * K + lane + i * N]);
    sum += a[i].x + a[i].y;
  }
#pragma unroll
  for (int j = N / 2; j; j >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, j, N);
  float mean = sum / C;
#pragma unroll
  for (int i = 0; i < groups; i++) {
    a[i].x -= mean;
    a[i].y -= mean;
    ss += a[i].x * a[i].x + a[i].y * a[i].y;
  }
#pragma unroll
  for (int j = N / 2; j; j >>= 1)
    ss += __shfl_xor_sync(0xffffffff, ss, j, N);
  const float inv = rsqrtf(ss / C + eps);
  if (Down) {
    int row = p / side, col = p % side;
    p = ((row / 2) * (side / 2) + col / 2) * 4 + (row % 2) * 2 + col % 2;
  }
#pragma unroll
  for (int i = 0; i < groups; i++) {
    int k = lane + i * N;
    float2 u = __half22float2(w[k]), b = __half22float2(w[k + K]);
    out[p * K + k] =
        __floats2half2_rn(a[i].x * inv * u.x + b.x, a[i].y * inv * u.y + b.y);
  }
}

struct Mat {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulHeuristicResult_t opt{};
  const half *weights = nullptr;
  bool skip = false;
  Mat(cublasLtHandle_t handle, int pixels, int in, int out, const half *w,
      bool gelu, bool residual)
      : weights(w), skip(residual) {
    CC(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans = CUBLAS_OP_T;
    CC(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                      sizeof(trans)));
    auto ep = gelu ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    CC(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep,
                                      sizeof(ep)));
    const half *bias = w + in * out;
    CC(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                      &bias, sizeof(bias)));
    CC(cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, in, out, in));
    CC(cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, in, pixels, in));
    CC(cublasLtMatrixLayoutCreate(&c, CUDA_R_16F, out, pixels, out));
    cublasLtMatmulPreference_t pref;
    CC(cublasLtMatmulPreferenceCreate(&pref));
    CC(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
        sizeof(workspace_bytes)));
    int n = 0;
    CC(cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, pref, 1, &opt,
                                      &n));
    CC(cublasLtMatmulPreferenceDestroy(pref));
    if (!n)
      throw std::runtime_error("no cuBLASLt algorithm for " +
                               std::to_string(pixels) + "x" +
                               std::to_string(in) + "x" + std::to_string(out));
  }
  void run(cublasLtHandle_t h, const half *input, half *output, void *workspace,
           cudaStream_t stream) {
    float alpha = 1.f, beta = skip ? 1.f : 0.f;
    CC(cublasLtMatmul(h, desc, &alpha, weights, a, input, b, &beta, output, c,
                      output, c, &opt.algo, workspace, workspace_bytes,
                      stream));
  }
  ~Mat() {
    cublasLtMatmulDescDestroy(desc);
    cublasLtMatrixLayoutDestroy(a);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(c);
  }
};

struct Block {
  const half *dw;
  const half *norm;
  std::unique_ptr<Mat> mlp, project;
};
struct Stage {
  std::vector<Block> blocks;
  std::unique_ptr<Mat> shrink;
  const half *down = nullptr;
  const half *readout = nullptr;
};
struct Backbone {
  Stage stages[5];
  int size;
  half *weights = nullptr, *x = nullptr, *tmp = nullptr, *wide = nullptr;
  void *workspace = nullptr;
  cublasLtHandle_t h = nullptr;
  ~Backbone() {
    if (h)
      cublasLtDestroy(h);
    cudaFree(weights);
    cudaFree(x);
    cudaFree(tmp);
    cudaFree(wide);
    cudaFree(workspace);
  }
  void init(const char *path, int side) {
    if (side % 16 || side < 272 || side > 448)
      throw std::runtime_error("invalid BEV shape");
    size = side;
    std::ifstream file(path, std::ios::binary);
    uint32_t header[2] = {};
    file.read((char *)header, 8);
    if (!file || header[0] != 0x43504e31 || header[1] != 2641120)
      throw std::runtime_error("invalid native weights");
    std::vector<half> data(header[1]);
    if (!file.read((char *)data.data(), 2 * data.size()))
      throw std::runtime_error("short read native weights");
    CC(cudaMalloc(&weights, 2 * data.size()));
    CC(cudaMemcpy(weights, data.data(), 2 * data.size(),
                  cudaMemcpyHostToDevice));
    size_t cap = size_t(side) * side * 48 * 2;
    CC(cudaMalloc(&x, cap));
    CC(cudaMalloc(&tmp, cap));
    CC(cudaMalloc(&wide, 4 * cap));
    CC(cudaMalloc(&workspace, workspace_bytes));
    CC(cublasLtCreate(&h));
    auto ptr = weights;
    auto take = [&](int n) {
      auto p = ptr;
      ptr += n;
      return p;
    };
    const int count[5] = {3, 3, 2, 1, 1};
    for (int i = 0; i < 5; i++) {
      auto &s = stages[i];
      int pixels = (side >> i) * (side >> i), c = i ? 192 : 32;
      if (i) {
        int old = i == 1 ? 32 : 192;
        s.down = take(2 * old);
        s.shrink.reset(new Mat(h, pixels, 4 * old, c, take((4 * old + 1) * c),
                               false, false));
      }
      for (int j = 0; j < count[i]; j++) {
        Block b;
        b.dw = take(50 * c);
        b.norm = take(2 * c);
        b.mlp.reset(
            new Mat(h, pixels, c, c * 4, take((c + 1) * 4 * c), true, false));
        b.project.reset(
            new Mat(h, pixels, 4 * c, c, take((4 * c + 1) * c), false, true));
        s.blocks.push_back(std::move(b));
      }
      if (i >= 2)
        s.readout = take(2 * c);
    }
    if (ptr != weights + data.size())
      throw std::runtime_error("invalid ConvNeXt weight count");
  }
  template <int C, bool Down = false>
  void norm(const half *src, half *dst, const half *w, int d,
            cudaStream_t stream) {
    const int n = d * d * (C == 32 ? 16 : 32);
    normalize<C, Down><<<(n + 127) / 128, 128, 0, stream>>>(
        (const half2 *)src, (half2 *)dst, (const half2 *)w, d,
        Down ? 1.e-5f : 1.e-6f);
  }
  template <int C> void blocks(Stage &s, int d, cudaStream_t stream) {
    for (auto &b : s.blocks) {
      dw7<C><<<dim3((d * C / 2 + 127) / 128, (d + 7) / 8), 128, 0, stream>>>(
          (const half2 *)x, (half2 *)wide, (const half2 *)b.dw, d);
      norm<C>(wide, tmp, b.norm, d, stream);
      b.mlp->run(h, tmp, wide, workspace, stream);
      b.project->run(h, wide, x, workspace, stream);
    }
  }
  void run(const float *bev, int shift, half **pyr, cudaStream_t stream) {
    if (std::abs(shift) + size / 2 > 224)
      throw std::runtime_error("BEV crop outside input");
    if (bev)
      crop<<<(size * size + 255) / 256, 256, 0, stream>>>(bev, x, size, shift);
    blocks<32>(stages[0], size, stream);
    for (int i = 1; i < 5; i++) {
      auto &s = stages[i];
      int d = size >> i;
      if (i == 1)
        norm<32, true>(x, tmp, s.down, d * 2, stream);
      else
        norm<192, true>(x, tmp, s.down, d * 2, stream);
      s.shrink->run(h, tmp, x, workspace, stream);
      blocks<192>(s, d, stream);
      if (i >= 2)
        norm<192>(x, pyr[i - 2], s.readout, d, stream);
    }
    CC(cudaGetLastError());
  }
};
} // namespace cpfast
extern "C" void *fast_init(const char *path, int size) {
  try {
    std::unique_ptr<cpfast::Backbone> b(new cpfast::Backbone);
    b->init(path, size);
    return b.release();
  } catch (const std::exception &e) {
    fprintf(stderr, "fast_init: %s\n", e.what());
    return nullptr;
  }
}
extern "C" void fast_free(void *ctx) {
  delete static_cast<cpfast::Backbone *>(ctx);
}
extern "C" void *fast_bev(void *ctx) {
  return static_cast<cpfast::Backbone *>(ctx)->x;
}
extern "C" int fast_run(void *ctx, const float *bev, int shift, void *x,
                        void *y, void *z, cudaStream_t stream) {
  try {
    half *f[3] = {(half *)x, (half *)y, (half *)z};
    static_cast<cpfast::Backbone *>(ctx)->run(bev, shift, f, stream);
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "fast_run: %s\n", e.what());
    return -1;
  }
}
