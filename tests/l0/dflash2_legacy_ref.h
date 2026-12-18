#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::test::dflash2_legacy {

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const uint32_t* qwords, const uint16_t* scales,
                    int rows, int cols, int group_elems, __nv_bfloat16* out, bool add_to_out,
                    cudaStream_t stream);

void q4_topk_mma(int m, const void* q4_tiles, int prefix_vocab, int top_k, const int32_t* q8_qs,
                 const float* q8_d, float* stage_vals, int32_t* stage_ids, int total_chunks,
                 cudaStream_t stream);

std::size_t block_attention_scratch_bytes(int block_size, int q_heads, int kv_heads,
                                        int head_dim) noexcept;

void block_attention_impl(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                          const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size,
                          int q_heads, int kv_heads, int head_dim, const int64_t* prefix_len_dev,
                          int64_t prefix_len, int ring_slots, int sliding_window, bool is_causal,
                          cudaStream_t stream, float* split_scratch, std::size_t split_scratch_bytes);

}  // namespace seppia::test::dflash2_legacy
