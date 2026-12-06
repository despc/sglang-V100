// Zero-copy mapped host-SHM 1-shot collectives for heterogeneous TP4
// (2x V100 SM70 + 2x Blackwell SM120) without PCIe P2P.
//
// Every rank stores its slice into a POSIX shared-memory region registered
// with cudaHostRegister(Portable|Mapped) and reads its peers' slices back
// with plain SM loads (no copy engine: CE DMA on registered host memory is
// unstable under nvidia_rs on V100).  One PCIe write + one PCIe read per
// call replaces NCCL's 3-hop RING_LL (6 PCIe round trips) for small tensors.
//
// CUDA-graph safe: per-CTA monotonic step counters live in device memory,
// flags are monotonic, and data uses a multi-slot ring so no reset is needed.
// The reduction order is fixed (rank 0,1,2,3) on every rank so replicated
// activations stay bit-identical across ranks.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace shm_custom_ar {

constexpr int kNumGPU = 4;
constexpr int kThreads = 256;

constexpr int kArSlots = 8;
constexpr int kArCTAs = 8;
constexpr size_t kArMaxBytes = 512ull * 1024;

constexpr int kAgSlots = 4;
constexpr int kAgCTAs = 16;
constexpr size_t kAgMaxRankBytes = 1024ull * 1024;

struct alignas(64) Flag {
  uint64_t val;
};

struct ShmLayout {
  Flag ar_flags[kArSlots][kArCTAs][kNumGPU];
  Flag ag_flags[kAgSlots][kAgCTAs][kNumGPU];
  alignas(256) uint8_t ar_data[kArSlots][kNumGPU][kArMaxBytes];
  alignas(256) uint8_t ag_data[kAgSlots][kNumGPU][kAgMaxRankBytes];
};

class Context {
 public:
  Context() = default;
  Context(const Context&) = delete;
  ~Context();

  void init(const std::string& path, int rank, bool create, int device);
  void all_reduce_f16(torch::Tensor inp);
  void all_gather(torch::Tensor out, torch::Tensor inp);

 private:
  int rank_ = -1;
  int device_ = -1;
  void* host_ptr_ = nullptr;
  bool registered_ = false;
  ShmLayout* dev_ptr_ = nullptr;
  torch::Tensor ar_step_;
  torch::Tensor ag_step_;
};

__device__ __forceinline__ uint4 ld_vol_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_vol_u4(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr) : "memory");
}

__device__ __forceinline__ uint64_t load_flag(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void publish_flag(uint64_t* ptr, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%1], %0;"
               : : "l"(v), "l"(ptr) : "memory");
}

// Fixed rank-order FP32 sum -> identical bits on every rank.
__device__ __forceinline__ uint4 add4_ordered(const uint4 (&v)[kNumGPU]) {
  uint4 out;
  __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 acc = __half22float2(reinterpret_cast<const __half2*>(&v[0])[i]);
#pragma unroll
    for (int r = 1; r < kNumGPU; ++r) {
      const float2 f = __half22float2(reinterpret_cast<const __half2*>(&v[r])[i]);
      acc.x += f.x;
      acc.y += f.y;
    }
    ho[i] = __floats2half2_rn(acc.x, acc.y);
  }
  return out;
}

// All writers fence their own stores before the CTA publishes readiness.
// A rank cannot get more than one step ahead of its peers: publishing step
// N+1 requires observing their publications for N. With at least two slots,
// a peer has finished reading the old slot before anyone can reuse it.
__device__ __forceinline__ void cta_exchange(Flag (*flags)[kNumGPU], int b,
                                             int rank, uint64_t step) {
  __syncthreads();
  if (threadIdx.x == 0) {
    publish_flag(&flags[b][rank].val, step);
  }
  if (threadIdx.x < kNumGPU && (int)threadIdx.x != rank) {
    while (load_flag(&flags[b][threadIdx.x].val) < step) {
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(kThreads)
all_reduce_f16_kernel(uint4* __restrict__ data,
                      ShmLayout* __restrict__ shm, uint64_t* __restrict__ d_step,
                      int rank, uint32_t total_u4) {
  const int b = blockIdx.x;
  const uint64_t step = d_step[b];
  const uint32_t slot = step % kArSlots;
  const uint32_t chunk = (total_u4 + kArCTAs - 1) / kArCTAs;
  const uint32_t start = min(b * chunk, total_u4);
  const uint32_t end = min(start + chunk, total_u4);

  uint4* mine = reinterpret_cast<uint4*>(shm->ar_data[slot][rank]);
  for (uint32_t i = start + threadIdx.x; i < end; i += kThreads) {
    st_vol_u4(mine + i, data[i]);
  }
  if (start + threadIdx.x < end) __threadfence_system();
  cta_exchange(shm->ar_flags[slot], b, rank, step);

  for (uint32_t i = start + threadIdx.x; i < end; i += kThreads) {
    uint4 v[kNumGPU];
#pragma unroll
    for (int r = 0; r < kNumGPU; ++r) {
      v[r] = (r == rank) ? data[i]
                         : ld_vol_u4(reinterpret_cast<const uint4*>(
                                         shm->ar_data[slot][r]) + i);
    }
    data[i] = add4_ordered(v);
  }
  if (threadIdx.x == 0) d_step[b] = step + 1u;
}

__global__ void __launch_bounds__(kThreads)
all_gather_kernel(const uint4* src, uint4* dst,
                  ShmLayout* __restrict__ shm, uint64_t* __restrict__ d_step,
                  int rank, uint32_t shard_u4) {
  const int b = blockIdx.x;
  const uint64_t step = d_step[b];
  const uint32_t slot = step % kAgSlots;
  const uint32_t chunk = (shard_u4 + kAgCTAs - 1) / kAgCTAs;
  const uint32_t start = min(b * chunk, shard_u4);
  const uint32_t end = min(start + chunk, shard_u4);

  uint4* mine = reinterpret_cast<uint4*>(shm->ag_data[slot][rank]);
  uint4* dst_self = dst + (size_t)rank * shard_u4;
  for (uint32_t i = start + threadIdx.x; i < end; i += kThreads) {
    const uint4 v = src[i];
    st_vol_u4(mine + i, v);
    dst_self[i] = v;
  }
  if (start + threadIdx.x < end) __threadfence_system();
  cta_exchange(shm->ag_flags[slot], b, rank, step);

#pragma unroll
  for (int r = 0; r < kNumGPU; ++r) {
    if (r == rank) continue;
    const uint4* peer = reinterpret_cast<const uint4*>(shm->ag_data[slot][r]);
    uint4* d = dst + (size_t)r * shard_u4;
    for (uint32_t i = start + threadIdx.x; i < end; i += kThreads) {
      d[i] = ld_vol_u4(peer + i);
    }
  }
  if (threadIdx.x == 0) d_step[b] = step + 1u;
}

int64_t shm_bytes() {
  return (int64_t)((sizeof(ShmLayout) + 4095ull) & ~4095ull);
}

int64_t max_ar_bytes() { return (int64_t)kArMaxBytes; }
int64_t max_ag_rank_bytes() { return (int64_t)kAgMaxRankBytes; }

Context::~Context() {
  if (registered_) {
    c10::cuda::CUDAGuard guard(device_);
    // The coordinator owns this context until its streams are finished.
    cudaDeviceSynchronize();
    cudaHostUnregister(host_ptr_);
  }
  if (host_ptr_) ::munmap(host_ptr_, shm_bytes());
}

void Context::init(const std::string& path, int rank, bool create, int device) {
  TORCH_CHECK(!host_ptr_ && rank >= 0 && rank < kNumGPU);
  c10::cuda::CUDAGuard guard(device);
  device_ = device;
  rank_ = rank;
  const auto options = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kInt64);
  ar_step_ = torch::ones({kArCTAs}, options);
  ag_step_ = torch::ones({kAgCTAs}, options);

  const size_t sz = shm_bytes();
  const int fd = ::open(path.c_str(), create ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR, 0600);
  TORCH_CHECK(fd >= 0, "shm_custom_ar: cannot open ", path);
  // Reserve tmpfs pages up front so exhausting /dev/shm fails with ENOSPC
  // instead of delivering SIGBUS while initializing the mapping.
  const int allocation_error = create ? ::posix_fallocate(fd, 0, sz) : 0;
  void* ptr = allocation_error ? MAP_FAILED :
      ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  TORCH_CHECK(!allocation_error, "shm_custom_ar: ", std::strerror(allocation_error));
  TORCH_CHECK(ptr != MAP_FAILED, "shm_custom_ar: mmap failed");
  host_ptr_ = ptr;

  C10_CUDA_CHECK(cudaHostRegister(ptr, sz, cudaHostRegisterPortable | cudaHostRegisterMapped));
  registered_ = true;
  void* dptr = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&dptr, ptr, 0));
  dev_ptr_ = reinterpret_cast<ShmLayout*>(dptr);
  C10_CUDA_CHECK(cudaDeviceSynchronize());
}

void Context::all_reduce_f16(torch::Tensor inp) {
  TORCH_CHECK(dev_ptr_ && inp.get_device() == device_);
  c10::cuda::CUDAGuard guard(inp.device());
  const size_t nbytes = (size_t)inp.numel() * 2;
  TORCH_CHECK(nbytes && nbytes % 16 == 0 && nbytes <= kArMaxBytes, "shm_custom_ar: bad AR size");
  all_reduce_f16_kernel<<<kArCTAs, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint4*>(inp.data_ptr()), dev_ptr_,
      reinterpret_cast<uint64_t*>(ar_step_.data_ptr<int64_t>()), rank_, nbytes / 16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void Context::all_gather(torch::Tensor out, torch::Tensor inp) {
  TORCH_CHECK(dev_ptr_ && inp.get_device() == device_ && out.device() == inp.device());
  c10::cuda::CUDAGuard guard(inp.device());
  const size_t nbytes = (size_t)inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes && nbytes % 16 == 0 && nbytes <= kAgMaxRankBytes, "shm_custom_ar: bad AG size");
  all_gather_kernel<<<kAgCTAs, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(inp.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()),
      dev_ptr_, reinterpret_cast<uint64_t*>(ag_step_.data_ptr<int64_t>()), rank_, nbytes / 16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace shm_custom_ar

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("shm_bytes", &shm_custom_ar::shm_bytes);
  m.def("max_ar_bytes", &shm_custom_ar::max_ar_bytes);
  m.def("max_ag_rank_bytes", &shm_custom_ar::max_ag_rank_bytes);
  pybind11::class_<shm_custom_ar::Context>(m, "Context")
      .def(pybind11::init<>())
      .def("init", &shm_custom_ar::Context::init)
      .def("all_reduce_f16", &shm_custom_ar::Context::all_reduce_f16)
      .def("all_gather", &shm_custom_ar::Context::all_gather);
}
