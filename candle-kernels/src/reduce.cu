#include "cuda_utils.cuh"
#include <cmath>
#include <stdint.h>
#include <cuda/std/limits>

#define WARP_SIZE 32
const int BLOCK_SIZE = 1024;

// Helpers to initialize reduction identities for both floating-point and
// integer types. For floats we keep using +/-INFINITY, while for integers
// we use well-defined numeric_limits values instead of relying on casting
// +/-INFINITY to an integer type (which is undefined behaviour and has been
// observed to break on newer GPU architectures such as Blackwell).
template <typename T>
__device__ __forceinline__ T reduce_init_lowest() {
  // Default implementation is used for floating-point types (__half,
  // __nv_bfloat16, float, double). The conversion from -INFINITY (double)
  // to these types is well-defined and produces -inf.
  return -INFINITY;
}

template <typename T>
__device__ __forceinline__ T reduce_init_highest() {
  // Default implementation is used for floating-point types (__half,
  // __nv_bfloat16, float, double). The conversion from INFINITY (double)
  // to these types is well-defined and produces +inf.
  return INFINITY;
}

// Integer specializations – use numeric_limits instead of +/-INFINITY.
template <>
__device__ __forceinline__ int64_t reduce_init_lowest<int64_t>() {
  return ::cuda::std::numeric_limits<int64_t>::lowest();
}

template <>
__device__ __forceinline__ uint32_t reduce_init_lowest<uint32_t>() {
  return ::cuda::std::numeric_limits<uint32_t>::lowest();
}

template <>
__device__ __forceinline__ uint8_t reduce_init_lowest<uint8_t>() {
  return ::cuda::std::numeric_limits<uint8_t>::lowest();
}

template <>
__device__ __forceinline__ int64_t reduce_init_highest<int64_t>() {
  return ::cuda::std::numeric_limits<int64_t>::max();
}

template <>
__device__ __forceinline__ uint32_t reduce_init_highest<uint32_t>() {
  return ::cuda::std::numeric_limits<uint32_t>::max();
}

template <>
__device__ __forceinline__ uint8_t reduce_init_highest<uint8_t>() {
  return ::cuda::std::numeric_limits<uint8_t>::max();
}

// TODO: Maybe add some fast_sum_f16_f32 variant that not only accumulate in f32
// but also expect a f32 output so that this can be used for normalization e.g.
// in softmax.

// Fast reduce sum kernel, this assumes that the dimensions to loop over are at
// the end, each block is responsible for populating one value in the output
// array. There are at most 1024 threads per block.
template <typename T>
__device__ void
fast_sum(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  shr[tid] = 0;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] += src[strided_i];
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] += shr[tid + s];
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

// Specialized vectorized fast_sum for bf16: 8 elements per float4 load
#if __CUDA_ARCH__ >= 800
__device__ void
fast_sum_bf16_vec(const size_t src_numel, const size_t el_to_sum_per_block,
                  const size_t num_dims, const size_t *info,
                  const __nv_bfloat16 *src, __nv_bfloat16 *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);

  float local_sum = 0.0f;

  if (is_contiguous(num_dims, dims, strides)) {
    // Round start up and stop down to float4-aligned boundaries
    const size_t vec_start = (start_idx + 7) / 8;
    const size_t vec_stop = stop_idx / 8;

    // Scalar head: elements before the first aligned float4
    size_t head_end = min(vec_start * 8, stop_idx);
    for (size_t i = start_idx + tid; i < head_end; i += blockDim.x) {
      local_sum += __bfloat162float(src[i]);
    }

    if (vec_start < vec_stop && is_aligned_16(src)) {
      const float4 *src4 = reinterpret_cast<const float4*>(src);
      for (size_t vi = vec_start + tid; vi < vec_stop; vi += blockDim.x) {
        float4 v = src4[vi];
        const __nv_bfloat16 *bp = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
          local_sum += __bfloat162float(bp[j]);
        }
      }
    } else {
      for (size_t i = head_end + tid; i < vec_stop * 8; i += blockDim.x) {
        local_sum += __bfloat162float(src[i]);
      }
    }

    // Scalar tail: elements after the last aligned float4
    size_t tail_start = vec_stop * 8;
    for (size_t i = tail_start + tid; i < stop_idx; i += blockDim.x) {
      local_sum += __bfloat162float(src[i]);
    }
  } else {
    size_t idx = start_idx + tid;
    while (idx < stop_idx) {
      size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
      local_sum += __bfloat162float(src[strided_i]);
      idx += blockDim.x;
    }
  }

  // Warp-level reduction
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);

  __shared__ float shr[32];
  int warp_id = tid / WARP_SIZE;
  int lane_id = tid % WARP_SIZE;
  if (lane_id == 0) shr[warp_id] = local_sum;
  __syncthreads();

  int num_warps = blockDim.x / WARP_SIZE;
  if (tid < WARP_SIZE) {
    local_sum = (tid < num_warps) ? shr[tid] : 0.0f;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
      local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
    if (tid == 0) dst[dst_id] = __float2bfloat16(local_sum);
  }
}
#endif

static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        a.x += __shfl_xor_sync(0xffffffff, a.x, mask, 32);
        a.y += __shfl_xor_sync(0xffffffff, a.y, mask, 32);
    }
    return a;
}

static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}

// LayerNorm implementation adapted from ggml, accumulation is made using f32.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L477
// `mean_out` / `rstd_out`, when not null, receive each row's mean and 1/sqrt(var + eps): the
// statistics ATen's forward saves for its backward (vectorized_layer_norm_kernel_impl, thread 0
// writing mean[i1] and rstd[i1]), so the backward does not recompute them.
template <typename T>
__device__ void layernorm(const T * x, T * dst, const T * alpha, const T * beta, const int ncols, const int block_size, const float eps,
                          float * mean_out = nullptr, float * rstd_out = nullptr) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float2 mean_var = make_float2(0.f, 0.f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[row*ncols + col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var);
    if (block_size > WARP_SIZE) {
        __shared__ float2 s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = mean_var;
        }
        __syncthreads();
        mean_var = s_sum[lane_id];
        mean_var = warp_reduce_sum(mean_var);
    }

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);
    if (mean_out != nullptr && tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = inv_std;
    }

    if (alpha == nullptr && beta == nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs);
      }
    }
    else if (alpha == nullptr && beta != nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          float b = static_cast<float>(beta[col]);
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs + b);
      }
    }
    else if (alpha != nullptr && beta == nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          float a = static_cast<float>(alpha[col]);
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs * a);
      }
    }
    else {
      for (int col = tid; col < ncols; col += block_size) {
          float a = static_cast<float>(alpha[col]);
          float b = static_cast<float>(beta[col]);
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs * a + b);
      }
    }
}

// RmsNorm implementation adapted from ggml, accumulation is made using f32.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L523
template <typename T>
__device__ void rmsnorm(const T * x, T * dst, const T * alpha, const int ncols, const int block_size, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = static_cast<float>(x[row*ncols + col]);
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if (alpha == nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          dst[row*ncols + col] = static_cast<T>(scale * static_cast<float>(x[row*ncols + col]));
      }
    }
    else {
      for (int col = tid; col < ncols; col += block_size) {
          float a = static_cast<float>(alpha[col]);
          dst[row*ncols + col] = static_cast<T>(scale * static_cast<float>(x[row*ncols + col]) * a);
      }
    }
}

// Softmax implementation adapted from ggml.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L4159
template <typename T, typename ACC>
__device__ void softmax(const T * x, T * dst, const int ncols) {
    const int row = blockDim.x*blockIdx.x + threadIdx.x;
    const int block_size = blockDim.y;
    const int tid = threadIdx.y;

    T max_val = -INFINITY;

    for (int col = tid; col < ncols; col += block_size) {
        const int i = row*ncols + col;
        max_val = maxg(max_val, x[i]);
    }

    // find the max value in the block
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        max_val = maxg(max_val, __shfl_xor_sync(0xffffffff, max_val, mask, 32));
    }

    ACC tmp = 0.;

    for (int col = tid; col < ncols; col += block_size) {
        const int i = row*ncols + col;
        const T val = expg(x[i] - max_val);
        tmp += static_cast<ACC>(val);
        dst[i] = val;
    }

    // sum up partial sums
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 32);
    }

    const ACC inv_tmp = 1. / tmp;

    for (int col = tid; col < ncols; col += block_size) {
        const int i = row*ncols + col;
        dst[i] *= inv_tmp;
    }
}

template <typename T>
__device__ void ropei(const T * src, const T * cos, const T * sin, T * dst, const uint32_t bh, const uint32_t td, const uint32_t stride_b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * idx >= bh * td) return;

    uint32_t rope_idx = idx % (td / 2);
    if (stride_b > 0) {
      uint32_t b_idx = (2 * idx) / stride_b;
      rope_idx += b_idx * (td / 2);
    }
    T c = cos[rope_idx];
    T s = sin[rope_idx];

    dst[2 * idx] = src[2 * idx] * c - src[2 * idx + 1] * s;
    dst[2 * idx + 1] = src[2 * idx] * s + src[2 * idx + 1] * c;
}

template <typename T>
__device__ void rope(const T * src, const T * cos, const T * sin, T * dst, const uint32_t bh, const uint32_t td, const uint32_t d, const uint32_t stride_b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * idx >= bh * td) return;

    uint32_t i_bh = idx / (td / 2);
    uint32_t i_td = idx - (td / 2) * i_bh;
    uint32_t i_t = i_td / (d / 2);
    uint32_t i_d = i_td - (d / 2) * i_t;
    uint32_t i1 = i_bh * td + i_t * d + i_d;
    uint32_t i2 = i1 + d / 2;
    uint32_t i_cs = i_t * (d / 2) + i_d;
    if (stride_b > 0) {
      uint32_t b_idx = (2 * idx) / stride_b;
      i_cs += b_idx * (td / 2);
    }
    T c = cos[i_cs];
    T s = sin[i_cs];

    dst[i1] = src[i1] * c - src[i2] * s;
    dst[i2] = src[i1] * s + src[i2] * c;
}

template <typename T>
__device__ void rope_thd(
    const T * src,
    const T * cos,
    const T * sin,
    T * dst,
    const uint32_t b,
    const uint32_t t,
    const uint32_t h,
    const uint32_t d,
    const uint32_t stride_b
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * idx >= b * t * h * d) return;

    uint32_t i_bth = idx / (d / 2);
    uint32_t i_d = idx - (d / 2) * i_bth;
    uint32_t i_t = (i_bth / h) % t;
    uint32_t i1 = i_bth * d + i_d;
    uint32_t i2 = i1 + d / 2;
    uint32_t i_cs = i_t * (d / 2) + i_d;
    if (stride_b > 0) {
      uint32_t b_idx = (2 * idx) / stride_b;
      i_cs += b_idx * ((t * d) / 2);
    }
    T c = cos[i_cs];
    T s = sin[i_cs];

    dst[i1] = src[i1] * c - src[i2] * s;
    dst[i2] = src[i1] * s + src[i2] * c;
}

template <typename T>
__device__ void
fast_max(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // Initialize with the lowest representable value for T so that the first
  // comparison in the reduction always picks a real element.
  shr[tid] = reduce_init_lowest<T>();
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] = maxg(shr[tid], src[strided_i]);
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] = maxg(shr[tid], shr[tid + s]);
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

template <typename T>
__device__ void
fast_min(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // Initialize with the highest representable value for T so that the first
  // comparison in the reduction always picks a real element.
  shr[tid] = reduce_init_highest<T>();
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] = ming(shr[tid], src[strided_i]);
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] = ming(shr[tid], shr[tid + s]);
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

template <typename T>
__device__ void
fast_argmin(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, uint32_t *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  __shared__ uint32_t shr_index[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // For floating types this uses +inf; for integer types we use the largest
  // representable value instead of casting INFINITY to an integer.
  shr[tid] = reduce_init_highest<T>();
  shr_index[tid] = 0xFFFFFFFF;
  bool not_set = true;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    if (not_set || src[strided_i] < shr[tid]) {
      shr[tid] = src[strided_i];
      // Assume that the reduction takes place over the last dimension which is contiguous.
      shr_index[tid] = idx % dims[num_dims - 1];
      not_set = false;
    }
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s && shr[tid + s] < shr[tid]) {
      shr[tid] = shr[tid + s];
      shr_index[tid] = shr_index[tid + s];
    }
  }

  if (tid == 0)
    dst[dst_id] = shr_index[0];
}

template <typename T>
__device__ void
fast_argmax(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, uint32_t *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  __shared__ uint32_t shr_index[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // For floating types this uses -inf; for integer types we use the lowest
  // representable value instead of casting -INFINITY to an integer.
  shr[tid] = reduce_init_lowest<T>();
  shr_index[tid] = 0xFFFFFFFF;
  bool not_set = true;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    if (not_set || src[strided_i] > shr[tid]) {
      shr[tid] = src[strided_i];
      // Assume that the reduction takes place over the last dimension which is contiguous.
      shr_index[tid] = idx % dims[num_dims - 1];
      not_set = false;
    }
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s && shr[tid + s] > shr[tid]) {
      shr[tid] = shr[tid + s];
      shr_index[tid] = shr_index[tid + s];
    }
  }

  if (tid == 0)
    dst[dst_id] = shr_index[0];
}

#define FAST_OP(TYPENAME, MIN_NAME, MAX_NAME, ARGMIN_NAME, ARGMAX_NAME, SUM_NAME) \
  extern "C" __global__ void ARGMIN_NAME(                                      \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      uint32_t *dst) {                                                         \
    fast_argmin(src_numel, el_to_sum_per_block, num_dims, info, src, dst);     \
  }                                                                            \
  extern "C" __global__ void ARGMAX_NAME(                                     \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      uint32_t *dst) {                                                         \
    fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst);     \
  }                                                                            \
  extern "C" __global__ void MIN_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }                                                                            \
  extern "C" __global__ void MAX_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }                                                                            \
  extern "C" __global__ void SUM_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_sum(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }

#define SUM_OP(TYPENAME, FN_NAME)                                              \
  extern "C" __global__ void FN_NAME(                                          \
      const size_t numel, const size_t num_dims, const size_t num_sum_dims,    \
      const size_t *info, const TYPENAME *inp, TYPENAME *out) {                \
    const size_t *dims = info;                                                 \
    const size_t *strides = info + num_dims;                                   \
    const size_t *sum_dims_l = info + 2 * num_dims;                            \
    const size_t *sum_dims_s = info + 2 * num_dims + num_sum_dims;             \
    if (is_contiguous(num_dims, dims, strides)) {                              \
      for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel;  \
           i += blockDim.x * gridDim.x) {                                      \
        size_t dst_index = i;                                                  \
        for (unsigned int nd = 0; nd < num_sum_dims; ++nd) {                   \
          size_t stride = sum_dims_s[nd];                                      \
          size_t pre = dst_index / stride;                                     \
          size_t post = dst_index % stride;                                    \
          dst_index = (pre / sum_dims_l[nd]) * stride + post;                  \
        }                                                                      \
        atomicAdd(out + dst_index, inp[i]);                                    \
      }                                                                        \
    } else {                                                                   \
      for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel;  \
           i += blockDim.x * gridDim.x) {                                      \
        unsigned strided_i = get_strided_index(i, num_dims, dims, strides);    \
        size_t dst_index = i;                                                  \
        for (unsigned int nd = 0; nd < num_sum_dims; ++nd) {                   \
          size_t stride = sum_dims_s[nd];                                      \
          size_t pre = dst_index / stride;                                     \
          size_t post = dst_index % stride;                                    \
          dst_index = (pre / sum_dims_l[nd]) * stride + post;                  \
        }                                                                      \
        atomicAdd(out + dst_index, inp[strided_i]);                            \
      }                                                                        \
    }                                                                          \
  }

#define SOFTMAX_OP(TYPENAME, ACC_TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, TYPENAME *dst,                                      \
      const int n_cols) {                                                      \
    softmax<TYPENAME, ACC_TYPENAME>(src, dst, n_cols);                         \
  }                                                                            \


// Backward of layernorm with respect to its INPUT, following ATen's
// layer_norm_grad_input_kernel structure (aten/src/ATen/native/cuda/
// layer_norm_kernel.cu): two block reductions -- stats_x1 = sum(g) and
// stats_x2 = sum(g * x_hat) with g = dy * gamma -- then one elementwise pass
// computing dx = (g - s1/N - x_hat * s2/N) * rstd. ATen consumes the mean and
// rstd SAVED by its multi-output forward; candle's forward has a single
// output, so they are recomputed here with the same Welford-free two-moment
// pass the forward uses. dgamma/dbeta reduce over ROWS, a different memory
// pattern (ATen ships a separate GammaBetaBackwardCUDAKernel), and stay
// composed at the call site.
template <typename T>
__device__ void layernorm_bwd_dx(const T * x, const T * alpha, const T * dy, T * dst, const int ncols, const int block_size, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    __shared__ float2 s_sum[32];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    float2 mean_var = make_float2(0.f, 0.f);
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[row*ncols + col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }
    mean_var = warp_reduce_sum(mean_var);
    if (block_size > WARP_SIZE) {
        if (lane_id == 0) {
            s_sum[warp_id] = mean_var;
        }
        __syncthreads();
        mean_var = s_sum[lane_id];
        mean_var = warp_reduce_sum(mean_var);
    }
    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    float2 s = make_float2(0.f, 0.f);
    for (int col = tid; col < ncols; col += block_size) {
        const float a = alpha == nullptr ? 1.f : static_cast<float>(alpha[col]);
        const float g = static_cast<float>(dy[row*ncols + col]) * a;
        const float xhat = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
        s.x += g;
        s.y += g * xhat;
    }
    s = warp_reduce_sum(s);
    if (block_size > WARP_SIZE) {
        __syncthreads();
        if (lane_id == 0) {
            s_sum[warp_id] = s;
        }
        __syncthreads();
        s = s_sum[lane_id];
        s = warp_reduce_sum(s);
    }
    const float k1 = s.x / ncols;
    const float k2 = s.y / ncols;

    for (int col = tid; col < ncols; col += block_size) {
        const float a = alpha == nullptr ? 1.f : static_cast<float>(alpha[col]);
        const float g = static_cast<float>(dy[row*ncols + col]) * a;
        const float xhat = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
        dst[row*ncols + col] = static_cast<T>((g - k1 - xhat * k2) * inv_std);
    }
}

// The input gradient again, from the row statistics SAVED by the forward (`layernorm` with
// mean_out / rstd_out): ATen's layer_norm_grad_input_kernel_vectorized consumes them the same
// way. The forward and `layernorm_bwd_dx` compute mean and inv_std with the same reduction in
// the same order, so this kernel's output is bit-identical to `layernorm_bwd_dx`'s; it only
// skips the first pass over the row.
template <typename T>
__device__ void layernorm_bwd_dx_stats(const T * x, const T * alpha, const T * dy, const float * mean_in, const float * rstd_in, T * dst, const int ncols, const int block_size) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    __shared__ float2 s_sum[32];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    const float mean = mean_in[row];
    const float inv_std = rstd_in[row];

    float2 s = make_float2(0.f, 0.f);
    for (int col = tid; col < ncols; col += block_size) {
        const float a = alpha == nullptr ? 1.f : static_cast<float>(alpha[col]);
        const float g = static_cast<float>(dy[row*ncols + col]) * a;
        const float xhat = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
        s.x += g;
        s.y += g * xhat;
    }
    s = warp_reduce_sum(s);
    if (block_size > WARP_SIZE) {
        __syncthreads();
        if (lane_id == 0) {
            s_sum[warp_id] = s;
        }
        __syncthreads();
        s = s_sum[lane_id];
        s = warp_reduce_sum(s);
    }
    const float k1 = s.x / ncols;
    const float k2 = s.y / ncols;

    for (int col = tid; col < ncols; col += block_size) {
        const float a = alpha == nullptr ? 1.f : static_cast<float>(alpha[col]);
        const float g = static_cast<float>(dy[row*ncols + col]) * a;
        const float xhat = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
        dst[row*ncols + col] = static_cast<T>((g - k1 - xhat * k2) * inv_std);
    }
}

// dgamma[c] = sum_r dy[r][c] * (x[r][c] - mean[r]) * rstd[r] and dbeta[c] = sum_r dy[r][c]: the
// column reductions of the layer-norm backward, in ONE launch. A port of ATen's
// GammaBetaBackwardCUDAKernelTemplate (aten/src/ATen/native/cuda/layer_norm_kernel.cu, v2.10) at
// the configuration its launcher picks for 256 <= rows < 64K: block (32, 32), 256-row tiles,
// grid ceil(cols / 32). Thread (tx, ty) owns column 32 bx + tx and rows ty*8 .. +8 of every
// tile, with the 8 rows' mean / rstd broadcast by warp shuffle; at the end the block transposes
// its partial sums through shared memory and each warp reduces one column over ty with
// shuffles. Fixed order, no atomics: deterministic. Output packed [2, cols]: dgamma in row 0,
// dbeta in row 1 (a candle CustomOp returns one buffer).
//
// SPLIT ALONG THE ROWS (gridDim.y = S > 1): ATen's large-M variant (its launcher, for rows > 64K,
// gives each y-block a slice of the rows and reduces the partials with a .sum(0)). Block
// (bx, by) takes tiles by, by + S, by + 2S, ... -- the stride ATen's helper loop already uses --
// and writes its partial sums to dgb + by * 2 * cols; `layernorm_bwd_gamma_beta_sum_f32` then adds
// the S partials of each column in index order. Still deterministic, and S depends on the row
// count only, never on the card. With 12 blocks (384 columns) an RTX 5090's 170 SMs measured
// this kernel -- ours and ATen's alike -- at 2x the bandwidth bound; S = 1 is the single-pass
// kernel exactly.
#define GB_BX 32
#define GB_BY 32
#define GB_ROWS 256
#define GB_RPT (GB_ROWS / GB_BY)
extern "C" __global__ void __launch_bounds__(GB_BX * GB_BY) layernorm_bwd_gamma_beta_f32(
    const float * __restrict__ dy, const float * __restrict__ x, const float * __restrict__ mean,
    const float * __restrict__ rstd, float * __restrict__ dgb, const int n_rows, const int n_cols) {
    float * dgamma = dgb + (size_t)blockIdx.y * 2 * n_cols;
    float * dbeta = dgamma + n_cols;
    const int col = blockIdx.x * GB_BX + threadIdx.x;
    const int lane = threadIdx.x;  // GB_BX == WARP_SIZE: a warp is one ty, all 32 columns
    float dg_sum = 0.f, db_sum = 0.f;
    for (int m0 = blockIdx.y * GB_ROWS; m0 < n_rows; m0 += GB_ROWS * gridDim.y) {
        const int r0 = m0 + threadIdx.y * GB_RPT;
        float warp_mean = 0.f, warp_rstd = 0.f;
        if (lane < GB_RPT && r0 + lane < n_rows) {
            warp_mean = mean[r0 + lane];
            warp_rstd = rstd[r0 + lane];
        }
        __syncwarp();
        float dy_regs[GB_RPT], x_regs[GB_RPT];
#pragma unroll
        for (int i = 0; i < GB_RPT; ++i) {
            const int r = r0 + i;
            const bool active = col < n_cols && r < n_rows;
            dy_regs[i] = active ? dy[(int64_t)r * n_cols + col] : 0.f;
            x_regs[i] = active ? x[(int64_t)r * n_cols + col] : 0.f;
        }
#pragma unroll
        for (int i = 0; i < GB_RPT; ++i) {
            const float rstd_reg = __shfl_sync(0xffffffffu, warp_rstd, i);
            const float mean_reg = __shfl_sync(0xffffffffu, warp_mean, i);
            dg_sum += dy_regs[i] * (x_regs[i] - mean_reg) * rstd_reg;
            db_sum += dy_regs[i];
        }
    }

    __shared__ float s_dg[GB_BY][GB_BX + 1];
    __shared__ float s_db[GB_BY][GB_BX + 1];
    s_dg[threadIdx.y][threadIdx.x] = dg_sum;
    s_db[threadIdx.y][threadIdx.x] = db_sum;
    __syncthreads();
    // Warp w (= ty) reduces column w of the tile: lane l holds row-group l's partial sum.
    const int w = threadIdx.y;
    float reg_dg = s_dg[lane][w], reg_db = s_db[lane][w];
#pragma unroll
    for (int delta = GB_BY >> 1; delta >= 1; delta >>= 1) {
        reg_dg += __shfl_xor_sync(0xffffffffu, reg_dg, delta);
        reg_db += __shfl_xor_sync(0xffffffffu, reg_db, delta);
    }
    const int out = blockIdx.x * GB_BX + w;
    if (lane == 0 && out < n_cols) {
        dgamma[out] = reg_dg;
        dbeta[out] = reg_db;
    }
}

// The second pass of the row-split dgamma/dbeta: out[c] = sum over s of part[s][c], s in order,
// for the 2 * cols entries of the packed [2, cols] gradient. One thread per entry.
extern "C" __global__ void layernorm_bwd_gamma_beta_sum_f32(
    const float * __restrict__ part, float * __restrict__ out, const int splits, const int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float acc = 0.f;
    for (int s = 0; s < splits; ++s) {
        acc += part[(size_t)s * n + c];
    }
    out[c] = acc;
}

// Backward of softmax over the last dimension: dx = y * (dy - sum(dy * y)),
// PyTorch's _softmax_backward_data. One row reduction and one elementwise
// pass, in one launch; only the saved OUTPUT y is needed.
template <typename T>
__device__ void softmax_bwd_dx(const T * y, const T * dy, T * dst, const int ncols, const int block_size) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float acc = 0.f;
    for (int col = tid; col < ncols; col += block_size) {
        acc += static_cast<float>(y[row*ncols + col]) * static_cast<float>(dy[row*ncols + col]);
    }
    acc = warp_reduce_sum(acc);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sumf[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sumf[warp_id] = acc;
        }
        __syncthreads();
        acc = s_sumf[lane_id];
        acc = warp_reduce_sum(acc);
    }

    for (int col = tid; col < ncols; col += block_size) {
        const float yi = y[row*ncols + col];
        dst[row*ncols + col] = static_cast<T>(yi * (static_cast<float>(dy[row*ncols + col]) - acc));
    }
}

#define RMSNORM_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, TYPENAME *dst, const TYPENAME *alpha,               \
      const int n_cols, const int block_size, const float eps) {               \
    rmsnorm<TYPENAME>(src, dst, alpha, n_cols, block_size, eps);               \
  }                                                                            \

#define LAYERNORM_BWD_DX_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, const TYPENAME *alpha, const TYPENAME *dy,          \
      TYPENAME *dst, const int n_cols, const int block_size, const float eps) { \
    layernorm_bwd_dx<TYPENAME>(src, alpha, dy, dst, n_cols, block_size, eps);  \
  }                                                                            \

#define LAYERNORM_BWD_DX_STATS_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, const TYPENAME *alpha, const TYPENAME *dy,          \
      const float *mean, const float *rstd, TYPENAME *dst,                     \
      const int n_cols, const int block_size) {                                \
    layernorm_bwd_dx_stats<TYPENAME>(src, alpha, dy, mean, rstd, dst, n_cols, block_size); \
  }                                                                            \

#define LAYERNORM_STATS_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, TYPENAME *dst, const TYPENAME *alpha,               \
      const TYPENAME *beta, float *mean, float *rstd,                          \
      const int n_cols, const int block_size, const float eps) {               \
    layernorm<TYPENAME>(src, dst, alpha, beta, n_cols, block_size, eps, mean, rstd); \
  }                                                                            \

#define SOFTMAX_BWD_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *y, const TYPENAME *dy, TYPENAME *dst,                    \
      const int n_cols, const int block_size) {                                \
    softmax_bwd_dx<TYPENAME>(y, dy, dst, n_cols, block_size);                  \
  }                                                                            \

#define LAYERNORM_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, TYPENAME *dst, const TYPENAME *alpha,               \
      const TYPENAME *beta, const int n_cols, const int block_size, const float eps) { \
    layernorm<TYPENAME>(src, dst, alpha, beta, n_cols, block_size, eps);       \
  }                                                                            \

#define ROPE_OP(TYPENAME, FN_NAME, FN_NAME_I, FN_NAME_THD) \
  extern "C" __global__ void FN_NAME_I( \
      const TYPENAME *src, \
      const TYPENAME *cos, \
      const TYPENAME *sin, \
      TYPENAME *dst, \
      const uint32_t bh, \
      const uint32_t td, \
      const uint32_t stride_b) { \
    ropei<TYPENAME>(src, cos, sin, dst, bh, td, stride_b); \
  } \
  extern "C" __global__ void FN_NAME( \
      const TYPENAME *src, \
      const TYPENAME *cos, \
      const TYPENAME *sin, \
      TYPENAME *dst, \
      const uint32_t bh, \
      const uint32_t td, \
      const uint32_t d, \
      const uint32_t stride_b) { \
    rope<TYPENAME>(src, cos, sin, dst, bh, td, d, stride_b); \
  } \
  extern "C" __global__ void FN_NAME_THD( \
      const TYPENAME *src, \
      const TYPENAME *cos, \
      const TYPENAME *sin, \
      TYPENAME *dst, \
      const uint32_t b, \
      const uint32_t t, \
      const uint32_t h, \
      const uint32_t d, \
      const uint32_t stride_b) { \
    rope_thd<TYPENAME>(src, cos, sin, dst, b, t, h, d, stride_b); \
  } \

// Small-reduce kernel: one thread per output element, for el_to_sum <= 32.
// Eliminates massive block-count overhead when reducing over tiny dimensions (e.g., MoE topk=8).
template <typename T>
__device__ void
fast_sum_small_impl(const size_t dst_el, const size_t el_to_sum_per_block,
                    const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_el) return;

  T sum = 0;
  if (el_to_sum_per_block == 0) {
    dst[gid] = sum;
    return;
  }

  if (is_contiguous(num_dims, dims, strides)) {
    size_t start = gid * el_to_sum_per_block;
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      sum += src[start + i];
    }
  } else {
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      size_t strided_i = get_strided_index(gid * el_to_sum_per_block + i, num_dims, dims, strides);
      sum += src[strided_i];
    }
  }
  dst[gid] = sum;
}

#if __CUDA_ARCH__ >= 800
extern "C" __global__ void fast_sum_small_bf16(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_el) return;

  float sum = 0.0f;
  if (el_to_sum_per_block == 0) {
    dst[gid] = __float2bfloat16(sum);
    return;
  }

  if (is_contiguous(num_dims, dims, strides)) {
    size_t start = gid * el_to_sum_per_block;
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      sum += __bfloat162float(src[start + i]);
    }
  } else {
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      size_t strided_i = get_strided_index(gid * el_to_sum_per_block + i, num_dims, dims, strides);
      sum += __bfloat162float(src[strided_i]);
    }
  }

  dst[gid] = __float2bfloat16(sum);
}
#endif

extern "C" __global__ void fast_sum_small_f32(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const float *src,
    float *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_f64(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const double *src,
    double *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_u32(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const uint32_t *src,
    uint32_t *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_i64(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const int64_t *src,
    int64_t *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_u8(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const uint8_t *src,
    uint8_t *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

#if __CUDA_ARCH__ >= 530
extern "C" __global__ void fast_sum_small_f16(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __half *src,
    __half *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_el) return;

  float sum = 0.0f;
  if (el_to_sum_per_block == 0) {
    dst[gid] = __float2half(sum);
    return;
  }

  if (is_contiguous(num_dims, dims, strides)) {
    size_t start = gid * el_to_sum_per_block;
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      sum += __half2float(src[start + i]);
    }
  } else {
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      size_t strided_i = get_strided_index(gid * el_to_sum_per_block + i, num_dims, dims, strides);
      sum += __half2float(src[strided_i]);
    }
  }
  dst[gid] = __float2half(sum);
}
#endif

#if __CUDA_ARCH__ >= 800
SOFTMAX_OP(__nv_bfloat16, float, softmax_bf16)
RMSNORM_OP(__nv_bfloat16, rmsnorm_bf16)
LAYERNORM_OP(__nv_bfloat16, layernorm_bf16)
ROPE_OP(__nv_bfloat16, rope_bf16, rope_i_bf16, rope_thd_bf16)
SUM_OP(__nv_bfloat16, sum_bf16)

// Use vectorized fast_sum for bf16, original for other ops
extern "C" __global__ void fast_sum_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  fast_sum_bf16_vec(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_min_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_max_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_argmin_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    uint32_t *dst) {
  fast_argmin(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_argmax_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    uint32_t *dst) {
  fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}

// NOTE: No reduce ops for f8
// SUM_OP(__nv_fp8_e4m3, sum_fp8_e4m3)
// SOFTMAX_OP(__nv_fp8_e4m3, float, softmax_fp8_e4m3)
// RMSNORM_OP(__nv_fp8_e4m3, rmsnorm_fp8_e4m3)
// LAYERNORM_OP(__nv_fp8_e4m3, layernorm_fp8_e4m3)
// ROPE_OP(__nv_fp8_e4m3, rope_fp8_e4m3, rope_i_fp8_e4m3, rope_thd_fp8_e4m3)
// FAST_OP(__nv_fp8_e4m3, fast_min_fp8_e4m3, fast_max_fp8_e4m3, fast_argmin_fp8_e4m3, fast_argmax_fp8_e4m3, fast_sum_fp8_e4m3)
#endif

#if __CUDA_ARCH__ >= 530
SOFTMAX_OP(__half, float, softmax_f16)
RMSNORM_OP(__half, rmsnorm_f16)
LAYERNORM_OP(__half, layernorm_f16)
ROPE_OP(__half, rope_f16, rope_i_f16, rope_thd_f16)
SUM_OP(__half, sum_f16)
FAST_OP(__half, fast_min_f16, fast_max_f16, fast_argmin_f16, fast_argmax_f16, fast_sum_f16)
#endif

SUM_OP(float, sum_f32)
SUM_OP(double, sum_f64)
SUM_OP(uint32_t, sum_u32)
SOFTMAX_OP(float, float, softmax_f32)
SOFTMAX_OP(double, double, softmax_f64)
RMSNORM_OP(float, rmsnorm_f32)
RMSNORM_OP(double, rmsnorm_f64)
LAYERNORM_OP(float, layernorm_f32)
LAYERNORM_OP(double, layernorm_f64)
LAYERNORM_BWD_DX_OP(float, layernorm_bwd_dx_f32)
LAYERNORM_STATS_OP(float, layernorm_stats_f32)
LAYERNORM_BWD_DX_STATS_OP(float, layernorm_bwd_dx_stats_f32)
LAYERNORM_BWD_DX_OP(double, layernorm_bwd_dx_f64)
SOFTMAX_BWD_OP(float, softmax_bwd_dx_f32)
SOFTMAX_BWD_OP(double, softmax_bwd_dx_f64)
ROPE_OP(float, rope_f32, rope_i_f32, rope_thd_f32)
ROPE_OP(double, rope_f64, rope_i_f64, rope_thd_f64)

// Vectorized fast_sum for f32: 4 elements per float4 load
extern "C" __global__ void fast_sum_f32(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const float *src, float *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  float local_sum = 0.0f;
  if (is_contiguous(num_dims, dims, strides)) {
    const size_t vec_start = (start_idx + 3) / 4;
    const size_t vec_stop = stop_idx / 4;

    // Scalar head
    size_t head_end = min(vec_start * 4, stop_idx);
    for (size_t i = start_idx + tid; i < head_end; i += blockDim.x)
      local_sum += src[i];

    if (vec_start < vec_stop && is_aligned_16(src)) {
      const float4 *src4 = reinterpret_cast<const float4*>(src);
      for (size_t vi = vec_start + tid; vi < vec_stop; vi += blockDim.x) {
        float4 v = src4[vi];
        local_sum += v.x + v.y + v.z + v.w;
      }
    } else {
      for (size_t i = head_end + tid; i < vec_stop * 4; i += blockDim.x)
        local_sum += src[i];
    }

    // Scalar tail
    size_t tail_start = vec_stop * 4;
    for (size_t i = tail_start + tid; i < stop_idx; i += blockDim.x)
      local_sum += src[i];
  } else {
    size_t idx = start_idx + tid;
    while (idx < stop_idx) {
      size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
      local_sum += src[strided_i];
      idx += blockDim.x;
    }
  }
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
  __shared__ float shr[32];
  int warp_id = tid / WARP_SIZE;
  int lane_id = tid % WARP_SIZE;
  if (lane_id == 0) shr[warp_id] = local_sum;
  __syncthreads();
  int num_warps = blockDim.x / WARP_SIZE;
  if (tid < WARP_SIZE) {
    local_sum = (tid < num_warps) ? shr[tid] : 0.0f;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
      local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
    if (tid == 0) dst[dst_id] = local_sum;
  }
}
extern "C" __global__ void fast_min_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, float *dst) { fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
extern "C" __global__ void fast_max_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, float *dst) { fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
extern "C" __global__ void fast_argmin_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, uint32_t *dst) { fast_argmin(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
extern "C" __global__ void fast_argmax_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, uint32_t *dst) { fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
FAST_OP(double, fast_min_f64, fast_max_f64, fast_argmin_f64, fast_argmax_f64, fast_sum_f64)
FAST_OP(uint32_t, fast_min_u32, fast_max_u32, fast_argmin_u32, fast_argmax_u32, fast_sum_u32)
FAST_OP(int64_t, fast_min_i64, fast_max_i64, fast_argmin_i64, fast_argmax_i64, fast_sum_i64)

// The multi-tensor AdamW step: every parameter of a model updated by ONE launch, the shape of
// PyTorch's foreach/fused optimizers (ForeachFunctors.cuh walks a TensorListMetadata of raw
// pointers; here the table lives in device memory instead of kernel arguments, trading a
// ~30 KB h2d copy per step for not chunking the launch by argument-space).
//
// `table` holds `n_chunks` quintuples of u64: the param, grad, first-moment and second-moment
// pointers (each PRE-OFFSET to the chunk's start) and the chunk's element count. One block
// walks one chunk; blocks grid-stride over chunks.
//
// Every operation is written with explicitly-rounded intrinsics so the compiler cannot
// contract mul+add into FMA: each candle tensor op in the composed update rounds to f32
// between operations, and this kernel must be bit-identical to that sequence, not merely
// close — the parity band downstream is 2e-7 and the optimizer feeds back into itself.
extern "C" __global__ void adamw_mt_f32(
    const size_t n_chunks, const unsigned long long *table,
    const float beta1, const float one_minus_beta1,
    const float beta2, const float one_minus_beta2,
    const float scale_m, const float scale_v,
    const float one_minus_lr_lambda, const float eps, const float lr) {
  for (size_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
    const unsigned long long *e = table + c * 5;
    float *p = (float *)(uintptr_t)e[0];
    const float *g = (const float *)(uintptr_t)e[1];
    float *m = (float *)(uintptr_t)e[2];
    float *v = (float *)(uintptr_t)e[3];
    const size_t len = (size_t)e[4];
    for (size_t i = threadIdx.x; i < len; i += blockDim.x) {
      const float gi = g[i];
      const float mi = __fadd_rn(__fmul_rn(m[i], beta1), __fmul_rn(gi, one_minus_beta1));
      const float g2 = __fmul_rn(gi, gi);
      const float vi = __fadd_rn(__fmul_rn(v[i], beta2), __fmul_rn(g2, one_minus_beta2));
      const float m_hat = __fmul_rn(mi, scale_m);
      const float v_hat = __fmul_rn(vi, scale_v);
      const float denom = __fadd_rn(sqrtf(v_hat), eps);
      const float adjusted = __fdiv_rn(m_hat, denom);
      const float decayed = __fmul_rn(p[i], one_minus_lr_lambda);
      p[i] = __fsub_rn(decayed, __fmul_rn(adjusted, lr));
      m[i] = mi;
      v[i] = vi;
    }
  }
}

// The multi-tensor EMA fold: every shadow parameter advanced by ONE launch.
//
// Same chunk-table shape as `adamw_mt_f32`, at depth two: `table` holds
// `n_chunks` triples of u64 — the shadow and parameter pointers, PRE-OFFSET to
// the chunk's start, and the chunk's element count.
//
// The rounded intrinsics are load-bearing for the same reason as in the
// optimizer: the composed form is two scalar multiplies and an add, each of
// which rounds to f32, so a contracted FMA here would move the trajectory.
extern "C" __global__ void ema_mt_f32(
    const size_t n_chunks, const unsigned long long *table,
    const float decay, const float one_minus_decay) {
  for (size_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
    const unsigned long long *e = table + c * 3;
    float *s = (float *)(uintptr_t)e[0];
    const float *p = (const float *)(uintptr_t)e[1];
    const size_t len = (size_t)e[2];
    for (size_t i = threadIdx.x; i < len; i += blockDim.x) {
      s[i] = __fadd_rn(__fmul_rn(s[i], decay), __fmul_rn(p[i], one_minus_decay));
    }
  }
}
FAST_OP(uint8_t, fast_min_u8, fast_max_u8, fast_argmin_u8, fast_argmax_u8, fast_sum_u8)
