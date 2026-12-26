#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>
// A warp produces each 16 x 16 tile of the two original pillar layers.
// Inputs and learned matrices are FP16, sums and max pooling use FP32.
#include <mma.h>
namespace wm = nvcuda::wmma;
struct alignas(32) Folded {
  half first[16 * 16], second[32 * 32];
  float bias1[16 * 16], bias2[16 * 32];
};
__device__ Folded net;
template <int F, bool WithAge = false>
__global__ void encode(const float4 *pts, const int *keys, const int *ids,
                       const int *starts, int count, half *bev, int size,
                       float voxel, float dz, int shift) {
  __shared__ __align__(32) half mat[32 * 32];
  __shared__ __align__(32) float acc[32 * 32];
  const int p = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            first = starts[p], key = keys[first];
  if (!warp) {
    float4 q = make_float4(0, 0, 0, 0);
    int idx = first + lane;
    if (idx < count && keys[idx] == key) {
      q = pts[ids[idx]];
      q.w = 1;
      q.z += dz;
    }
    float x = q.x, y = q.y, z = q.z, n = q.w;
    for (int d = 16; d; d /= 2) {
      x += __shfl_xor_sync(0xffffffff, x, d);
      y += __shfl_xor_sync(0xffffffff, y, d);
      z += __shfl_xor_sync(0xffffffff, z, d);
      n += __shfl_xor_sync(0xffffffff, n, d);
    }
    const float a[16] = {q.x,
                         q.y,
                         q.z,
                         0,
                         q.x - x / n,
                         q.y - y / n,
                         q.z - z / n,
                         q.x - (key % size - size / 2 + shift + .5f) * voxel,
                         q.y - (key / size - size / 2 + .5f) * voxel,
                         q.z - 1.f};
#pragma unroll
    for (int k = 0; k < 16; k++)
      mat[16 * lane + k] = __float2half(q.w ? a[k] : 0.f);
  }
  __syncthreads();
  using A = wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major>;
  using B = wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major>;
  using C = wm::fragment<wm::accumulator, 16, 16, 16, float>;
  if (warp < 2) {
    A a;
    B b;
    C c;
    wm::load_matrix_sync(a, mat + warp * 256, 16);
    wm::load_matrix_sync(b, net.first, 16);
    wm::load_matrix_sync(c, net.bias1, 16, wm::mem_row_major);
    wm::mma_sync(c, a, b, c);
    wm::store_matrix_sync(acc + warp * 256, c, 16, wm::mem_row_major);
  }
  __syncthreads();
  // Each of 16 subgroups reduces one hidden channel over all 32 points.
  int col = threadIdx.x % 16, row = threadIdx.x / 16;
  float m = 0;
#pragma unroll
  for (int j = row; j < 32; j += 8) {
    float v = fmaxf(0.f, acc[16 * j + col]);
    mat[32 * j + col] = __float2half(v);
    m = fmaxf(v, m);
  }
  __syncthreads();
  acc[threadIdx.x] = m;
  __syncthreads();
  m = 0;
#pragma unroll
  for (int j = 0; j < 8; j++)
    m = fmaxf(m, acc[16 * j + col]);
#pragma unroll
  for (int j = row; j < 32; j += 8)
    mat[32 * j + 16 + col] = __float2half(m);
  __syncthreads();
  A a;
  B b;
  C c;
  wm::load_matrix_sync(c, net.bias2 + (warp % 2) * 16, 32, wm::mem_row_major);
#pragma unroll
  for (int k = 0; k < 32; k += 16) {
    wm::load_matrix_sync(a, mat + (warp / 2) * 512 + k, 32);
    wm::load_matrix_sync(b, net.second + k * 32 + (warp % 2) * 16, 32);
    wm::mma_sync(c, a, b, c);
  }
  wm::store_matrix_sync(acc + (warp / 2) * 512 + (warp % 2) * 16, c, 32,
                        wm::mem_row_major);
  __syncthreads();
  if (!warp) {
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 32; k++)
      v = fmaxf(v, acc[k * 32 + lane]);
    bev[key * 32 + lane] = __float2half(v);
  }
}
#define CHECK(x)                                                               \
  do {                                                                         \
    cudaError_t e = (x);                                                       \
    if (e != cudaSuccess)                                                      \
      return -int(e);                                                          \
  } while (0)
namespace {
struct Cloud {
  float4 *raw = nullptr;
  int *ka = nullptr, *kb = nullptr, *ia = nullptr, *ib = nullptr,
      *starts = nullptr, *used = nullptr;
  void *scratch = nullptr;
  size_t bytes = 0;
  int maxn = 0;
  void release() {
    cudaFree(raw);
    cudaFree(ka);
    cudaFree(kb);
    cudaFree(ia);
    cudaFree(ib);
    cudaFree(starts);
    cudaFree(used);
    cudaFree(scratch);
    raw = nullptr;
    ka = kb = ia = ib = starts = used = nullptr;
    scratch = nullptr;
    bytes = 0;
    maxn = 0;
  }
  ~Cloud() { release(); }
  int reserve(int n) {
    if (n <= maxn)
      return 0;
    release();
    CHECK(cudaMalloc(&raw, sizeof(float4) * n));
    CHECK(cudaMalloc(&ka, sizeof(int) * n));
    CHECK(cudaMalloc(&kb, sizeof(int) * n));
    CHECK(cudaMalloc(&ia, sizeof(int) * n));
    CHECK(cudaMalloc(&ib, sizeof(int) * n));
    CHECK(cudaMalloc(&starts, sizeof(int) * 64000));
    CHECK(cudaMalloc(&used, sizeof(int)));
    CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, ka, kb, ia, ib, n, 0,
                                          18));
    CHECK(cudaMalloc(&scratch, bytes));
    maxn = n;
    return 0;
  }
};
static Cloud cloud;
__global__ void keys_kernel(const float4 *pts, int n, int *keys, int *ids,
                            int size, int shift, float dz, bool context) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int key = 262143;
  float4 p = pts[i];
  bool inside = context ? (p.x >= -18 && p.x < 35.8f && fabsf(p.y) < 26.f)
                        : (p.x >= -12 && p.x <= 30 && fabsf(p.y) <= 20);
  bool self =
      (p.x >= -1.f && p.x <= 2.f && fabsf(p.y) <= 1.f) ||
      (p.x >= -1.f && p.x <= 1.5f && fabsf(p.y) <= 2.f && p.z >= 1.86f) ||
      (p.x >= .5f && p.x <= 1.f && fabsf(p.y) <= 1.5f && p.z >= .76f &&
       p.z <= 1.46f);
  if (inside && !self && p.z + dz >= -3.f && p.z + dz < 5.f) {
    // Quantize on the same global lattice, including boundary rounding.
    int x = int(p.x / .16f + 224.f) - 224 + size / 2 - shift;
    int y = int(p.y / .16f + 224.f) - 224 + size / 2;
    if ((unsigned)x < (unsigned)size && (unsigned)y < (unsigned)size)
      key = y * size + x;
  }
  keys[i] = key;
  ids[i] = i;
}
__global__ void find_runs(const int *keys, int n, int *starts, int *used) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || keys[i] == 262143 || (i && keys[i] == keys[i - 1]))
    return;
  int j = atomicAdd(used, 1);
  if (j < 64000)
    starts[j] = i;
}
} // namespace
extern "C" int setup(float *w, int len) {
  if (len != 1232)
    return -1;
  Folded f{};
  for (int i = 0; i < 160; i++)
    f.first[i] = __float2half(w[i]);
  for (int i = 0; i < 1024; i++)
    f.second[i] = __float2half(w[176 + i]);
  for (int i = 0; i < 256; i++)
    f.bias1[i] = w[160 + i % 16];
  for (int i = 0; i < 512; i++)
    f.bias2[i] = w[1200 + i % 32];
  CHECK(cudaMemcpyToSymbol(net, &f, sizeof(f)));
  return cloud.reserve(400000);
}
extern "C" int gpu_encode(const float4 *pts, int n, void *bev, int size,
                          int shift, float dz) {
  if (n <= 0)
    return 0;
  int rc = cloud.reserve(n);
  if (rc)
    return rc;
  auto &a = cloud;
  CHECK(cudaMemcpy(a.raw, pts, n * sizeof(float4), cudaMemcpyHostToDevice));
  int count = 0;
  for (int context = 1; context >= 0; --context) {
    keys_kernel<<<(n + 255) / 256, 256>>>(a.raw, n, a.ka, a.ia, size, shift, dz,
                                          context != 0);
    CHECK(cudaGetLastError());
    size_t available = a.bytes;
    // CUB's stable radix sort preserves sensor and return order for capped
    // pillars.
    CHECK(cub::DeviceRadixSort::SortPairs(a.scratch, available, a.ka, a.kb,
                                          a.ia, a.ib, n, 0, 18));
    CHECK(cudaMemset(a.used, 0, sizeof(int)));
    find_runs<<<(n + 255) / 256, 256>>>(a.kb, n, a.starts, a.used);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&count, a.used, sizeof(int), cudaMemcpyDeviceToHost));
    if (count <= 64000)
      break;
  }
  if (count > 64000)
    return -999;
  if (!count)
    return 0;
  CHECK(cudaMemset(bev, 0, size_t(size) * size * 32 * sizeof(half)));
  encode<10, true><<<count, 128>>>(a.raw, a.kb, a.ib, a.starts, n, (half *)bev,
                                   size, .16f, dz, shift);
  CHECK(cudaGetLastError());
  return count;
}
struct Box {
  float x, y, z, w, l, h, yaw, score, cls;
};
struct Output {
  int count;
  Box boxes[4096];
};
__device__ Output result;
__global__ void decode(const float *hm, const float *reg, const float *z,
                       const float *dim, const float *rot, int side, float step,
                       float dz, float cut, float shift) {
  int i = blockDim.x * blockIdx.x + threadIdx.x, n = side * side;
  if (i >= n)
    return;
  int cls = 0;
  for (int c = 1; c < 5; c++)
    if (hm[c * n + i] > hm[cls * n + i])
      cls = c;
  float score = 1.f / (1.f + expf(-hm[cls * n + i]));
  if (!(score >= cut))
    return;
  float x = (i % side + reg[i] - side * .5f) * step + shift,
        y = (i / side + reg[n + i] - side * .5f) * step;
  if (!(x >= -12 && x <= 30 && fabsf(y) <= 20) ||
      (fabsf(y) < 1 && x > -1 && x < 2))
    return;
  if (cls != 4 && hypotf(rot[i], rot[n + i]) < .3f)
    return;
  int k = atomicAdd(&result.count, 1);
  if (k < 4096)
    result.boxes[k] = {x,
                       y,
                       z[i] - dz,
                       expf(dim[i]),
                       expf(dim[n + i]),
                       expf(dim[2 * n + i]),
                       -atan2f(rot[i], rot[n + i]),
                       score,
                       float(cls)};
}
extern "C" int extract(float *hm, float *reg, float *z, float *dim, float *rot,
                       int side, float step, float dz, float cut, float shift,
                       Output *out) {
  int zero = 0;
  CHECK(cudaMemcpyToSymbol(result, &zero, sizeof(int)));
  decode<<<(side * side + 255) / 256, 256>>>(hm, reg, z, dim, rot, side, step,
                                             dz, cut, shift);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpyFromSymbol(out, result, sizeof(Output)));
  return out->count;
}
