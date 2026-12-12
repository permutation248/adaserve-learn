#pragma once

#include "flexflow/ops/inc_multihead_self_attention.h"
#include "flexflow/utils/cuda_helper.h"

namespace FlexFlow {
namespace Kernels {
namespace QKHeadNorm {

inline void check_stage(char const *stage) {
  cudaError_t const status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    fprintf(stderr, "Native attention CUDA error at %s: %s\n",
            stage, cudaGetErrorString(status));
  }
  checkCUDA(status);
}

// Qwen3 normalizes each Q/K head independently and shares one learned scale
// vector across heads. QKV is token-major; V must remain unchanged. As in HF,
// accumulate in FP32, cast the normalized value back, then multiply the scale.
template <typename DT>
__global__ void normalize_heads(DT *qkv,
                                DT const *q_scale,
                                DT const *k_scale,
                                int q_heads,
                                int kv_heads,
                                int head_dim,
                                float epsilon) {
  __shared__ float squared[256];
  int const head = blockIdx.x % (q_heads + kv_heads);
  int const token = blockIdx.x / (q_heads + kv_heads);
  int const element = threadIdx.x;
  size_t const offset =
      (size_t(token) * (q_heads + 2 * kv_heads) + head) * head_dim;
  float const value = element < head_dim ? float(qkv[offset + element]) : 0.0f;
  squared[element] = value * value;
  __syncthreads();
  for (int stride = 128; stride > 0; stride /= 2) {
    if (element < stride) {
      squared[element] += squared[element + stride];
    }
    __syncthreads();
  }
  if (element < head_dim) {
    DT const normalized = DT(value * rsqrtf(squared[0] / head_dim + epsilon));
    DT const *scale = head < q_heads ? q_scale : k_scale;
    qkv[offset + element] = DT(float(normalized) * float(scale[element]));
  }
}

template <typename DT>
inline void apply(IncMultiHeadSelfAttentionMeta const *m,
                   BatchConfig const *bc,
                   DT const *packed_weights,
                   cudaStream_t stream) {
  if (m->qk_norm_eps <= 0.0f || bc->num_active_tokens() == 0) {
    return;
  }
  assert(m->qk_dim > 0 && m->qk_dim <= 256);
  cudaError_t const prior_status = cudaPeekAtLastError();
  if (prior_status != cudaSuccess) {
    fprintf(stderr, "QK norm prior CUDA error: %s\n", cudaGetErrorString(prior_status));
  }
  checkCUDA(prior_status);
  DT const *q_scale = packed_weights + m->qk_norm_weight_offset;
  DT const *k_scale = q_scale + m->qk_dim;
  normalize_heads<<<bc->num_active_tokens() * (m->num_q_heads + m->num_kv_heads),
                    256,
                    0,
                    stream>>>(static_cast<DT *>(m->devQKVProjArray),
                              q_scale,
                              k_scale,
                              m->num_q_heads,
                              m->num_kv_heads,
                              m->qk_dim,
                              m->qk_norm_eps);
  cudaError_t const launch_status = cudaGetLastError();
  if (launch_status != cudaSuccess) {
    fprintf(stderr, "QK norm launch CUDA error: %s; tokens=%d q=%d kv=%d dim=%d\n",
            cudaGetErrorString(launch_status), bc->num_active_tokens(),
            m->num_q_heads, m->num_kv_heads, m->qk_dim);
  }
  checkCUDA(launch_status);
}

} // namespace QKHeadNorm
} // namespace Kernels
} // namespace FlexFlow
