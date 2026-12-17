#include "core/convert.h"
#include "core/os.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/cpu/pool.h"
#include "kernels/cpu/quant.h"
#include "test_support.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using kernels::ExpertFormat;
using kernels::ExpertLayout;
using kernels::cpu::BlockQ8K;
using kernels::cpu::k_block_elems;

struct AlignedBytes {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;
    explicit AlignedBytes(std::size_t n) : ptr(static_cast<std::byte*>(os::alloc_aligned(n, 64))), bytes(n) {}
    ~AlignedBytes() { os::free_aligned(ptr); }
    AlignedBytes(const AlignedBytes&) = delete;
    AlignedBytes& operator=(const AlignedBytes&) = delete;
};

std::size_t block_bytes(ExpertFormat fmt) { return kernels::cpu::row_bytes(fmt, k_block_elems); }

void fill_rows(ExpertFormat fmt, std::byte* p, std::size_t blocks, std::mt19937_64& rng) {
    const std::size_t bb = block_bytes(fmt);
    std::uniform_real_distribution<float> scale(0.0005f, 0.004f);
    for (std::size_t b = 0; b < blocks; ++b) {
        std::byte* xb = p + b * bb;
        for (std::size_t i = 0; i < bb; ++i) xb[i] = static_cast<std::byte>(rng() & 0xFFu);
        const uint16_t d = f32_to_f16(scale(rng));
        const uint16_t m = f32_to_f16(scale(rng));
        if (fmt == ExpertFormat::q6_k) {
            std::memcpy(xb + 208, &d, 2);
        } else if (fmt == ExpertFormat::iq4_xs) {
            std::memcpy(xb, &d, 2);
        } else {
            std::memcpy(xb, &d, 2);
            std::memcpy(xb + 2, &m, 2);
        }
    }
}

double oracle_weight(ExpertFormat fmt, const std::byte* row, int col) {
    const std::size_t bb = block_bytes(fmt);
    const auto* xb = reinterpret_cast<const uint8_t*>(row + static_cast<std::size_t>(col / k_block_elems) * bb);
    const int e = col % k_block_elems;
    auto f16 = [&](int off) {
        uint16_t v = 0;
        std::memcpy(&v, xb + off, 2);
        return static_cast<double>(f16_to_f32(v));
    };
    if (fmt == ExpertFormat::q6_k) {
        const int n = e / 128;
        const int l = e % 32;
        const int quarter = (e % 128) / 32;
        const uint8_t lo_byte = xb[64 * n + l + ((quarter & 1) ? 32 : 0)];
        const int lo = (quarter >= 2) ? (lo_byte >> 4) : (lo_byte & 0xF);
        const int hi = (xb[128 + 32 * n + l] >> (2 * quarter)) & 3;
        const auto sc = static_cast<int8_t>(xb[192 + 8 * n + l / 16 + 2 * quarter]);
        return f16(208) * sc * ((lo | (hi << 4)) - 32);
    }
    if (fmt == ExpertFormat::iq4_xs) {
        const int ib = e / 32;
        const int j = e % 32;
        uint16_t sh = 0;
        std::memcpy(&sh, xb + 2, 2);
        const int ls = ((xb[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t q = xb[8 + 16 * ib + (j & 15)];
        return f16(0) * (ls - 32) * kernels::cpu::k_iq4nl_values[j < 16 ? (q & 0xF) : (q >> 4)];
    }
    const int sub = e / 32;
    const int l = e % 32;
    const uint8_t* s = xb + 4;
    int scale = 0;
    int mn = 0;
    if (sub < 4) {
        scale = s[sub] & 63;
        mn = s[sub + 4] & 63;
    } else {
        scale = (s[sub + 4] & 0xF) | ((s[sub - 4] >> 6) << 4);
        mn = (s[sub + 4] >> 4) | ((s[sub] >> 6) << 4);
    }
    const bool high = fmt == ExpertFormat::q5_k;
    const uint8_t byte = xb[(high ? 48 : 16) + 32 * (sub / 2) + l];
    int q = (sub & 1) ? (byte >> 4) : (byte & 0xF);
    if (high) q |= ((xb[16 + l] >> sub) & 1) << 4;
    return f16(0) * scale * q - f16(2) * mn;
}

std::vector<double> oracle_dequant_act(const BlockQ8K* y, int n) {
    std::vector<double> out(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const BlockQ8K& b = y[i / k_block_elems];
        out[static_cast<std::size_t>(i)] = static_cast<double>(b.d) * b.qs[i % k_block_elems];
    }
    return out;
}

std::vector<BlockQ8K> oracle_quantize(const std::vector<double>& x) {
    const int n = static_cast<int>(x.size());
    std::vector<BlockQ8K> y(static_cast<std::size_t>(n / k_block_elems));
    for (int b = 0; b < n / k_block_elems; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < k_block_elems; ++j) {
            amax = std::max(amax, std::fabs(static_cast<float>(x[static_cast<std::size_t>(b * k_block_elems + j)])));
        }
        BlockQ8K& o = y[static_cast<std::size_t>(b)];
        std::memset(&o, 0, sizeof(o));
        if (amax == 0.0f) continue;
        const float iscale = 127.0f / amax;
        for (int j = 0; j < k_block_elems; ++j) {
            const float v = static_cast<float>(x[static_cast<std::size_t>(b * k_block_elems + j)]);
            o.qs[j] = static_cast<int8_t>(std::lround(std::nearbyint(iscale * v)));
        }
        o.d = amax / 127.0f;
    }
    return y;
}

void test_quantize() {
    std::mt19937_64 rng(3);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x(4 * k_block_elems);
    for (float& v : x) v = nd(rng);
    for (int j = 0; j < k_block_elems; ++j) x[static_cast<std::size_t>(2 * k_block_elems + j)] = 0.0f;
    std::vector<BlockQ8K> a(4);
    std::vector<BlockQ8K> b(4);
    kernels::cpu::detail::quantize_scalar(x.data(), static_cast<int>(x.size()), a.data());
    if (kernels::cpu::has_avx2()) {
        kernels::cpu::detail::quantize_avx2(x.data(), static_cast<int>(x.size()), b.data());
        SEPPIA_TEST_CHECK(std::memcmp(a.data(), b.data(), sizeof(BlockQ8K) * a.size()) == 0);
    }
    SEPPIA_TEST_EQ(a[2].d, 0.0f);
    for (const BlockQ8K& blk : a) {
        for (int8_t q : blk.qs) SEPPIA_TEST_CHECK(q != -128);
    }
    if (kernels::cpu::has_avx2()) {
        for (const BlockQ8K& blk : b) {
            for (int8_t q : blk.qs) SEPPIA_TEST_CHECK(q != -128);
        }
    }
    for (int blk = 0; blk < 4; ++blk) {
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int i = 0; i < 16; ++i) s += a[static_cast<std::size_t>(blk)].qs[16 * g + i];
            SEPPIA_TEST_EQ(static_cast<int>(a[static_cast<std::size_t>(blk)].bsums[g]), s);
        }
    }
}

void test_dot() {
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int cols = 2048;
    for (ExpertFormat fmt : {ExpertFormat::q4_k, ExpertFormat::q5_k, ExpertFormat::q6_k, ExpertFormat::iq4_xs}) {
        SEPPIA_TEST_CHECK(kernels::cpu::supports(fmt));
        std::vector<std::byte> row(kernels::cpu::row_bytes(fmt, cols));
        fill_rows(fmt, row.data(), static_cast<std::size_t>(cols / k_block_elems), rng);
        std::vector<BlockQ8K> act(static_cast<std::size_t>(8 * cols / k_block_elems));
        std::vector<const BlockQ8K*> ptr(8);
        for (int t = 0; t < 8; ++t) {
            std::vector<float> x(static_cast<std::size_t>(cols));
            for (float& v : x) v = nd(rng);
            ptr[static_cast<std::size_t>(t)] = act.data() + static_cast<std::size_t>(t) * (cols / k_block_elems);
            kernels::cpu::quantize(x.data(), cols, act.data() + static_cast<std::size_t>(t) * (cols / k_block_elems));
        }
        for (int tokens = 1; tokens <= 8; ++tokens) {
            float simd[8];
            float scalar[8];
            kernels::cpu::dot(fmt, row.data(), cols, ptr.data(), tokens, simd);
            kernels::cpu::detail::dot_scalar(fmt, row.data(), cols, ptr.data(), tokens, scalar);
            for (int t = 0; t < tokens; ++t) {
                const std::vector<double> a = oracle_dequant_act(ptr[static_cast<std::size_t>(t)], cols);
                double ref = 0.0;
                double mag = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const double term = oracle_weight(fmt, row.data(), c) * a[static_cast<std::size_t>(c)];
                    ref += term;
                    mag += std::fabs(term);
                }
                SEPPIA_TEST_NEAR(simd[t], ref, 1e-5 * mag);
                SEPPIA_TEST_NEAR(scalar[t], ref, 1e-5 * mag);
                float single = 0.0f;
                kernels::cpu::dot(fmt, row.data(), cols, ptr.data() + t, 1, &single);
                SEPPIA_TEST_NEAR(single, simd[t], 1e-6 * mag);
            }
        }
    }
}

void test_dot_group() {
    std::mt19937_64 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (ExpertFormat fmt : {ExpertFormat::q4_k, ExpertFormat::q5_k, ExpertFormat::q6_k, ExpertFormat::iq4_xs}) {
        for (int cols : {256, 512, 2048}) {
            const std::size_t rb = kernels::cpu::row_bytes(fmt, cols);
            const std::size_t stride = rb * 3;
            std::vector<std::byte> rows(stride * kernels::cpu::k_row_group);
            fill_rows(fmt, rows.data(), rows.size() / block_bytes(fmt), rng);
            std::vector<BlockQ8K> act(static_cast<std::size_t>(8 * cols / k_block_elems));
            std::vector<const BlockQ8K*> ptr(8);
            for (int t = 0; t < 8; ++t) {
                std::vector<float> x(static_cast<std::size_t>(cols));
                for (float& v : x) v = nd(rng);
                ptr[static_cast<std::size_t>(t)] = act.data() + static_cast<std::size_t>(t) * (cols / k_block_elems);
                kernels::cpu::quantize(x.data(), cols, act.data() + static_cast<std::size_t>(t) * (cols / k_block_elems));
            }
            for (int tokens = 1; tokens <= 8; ++tokens) {
                float fast[kernels::cpu::k_row_group * 8];
                float slow[kernels::cpu::k_row_group * 8];
                kernels::cpu::dot_group(fmt, rows.data(), stride, cols, ptr.data(), tokens, fast);
                kernels::cpu::detail::dot_group_scalar(fmt, rows.data(), stride, cols, ptr.data(), tokens, slow);
                for (int r = 0; r < kernels::cpu::k_row_group; ++r) {
                    float ref[8];
                    kernels::cpu::dot(fmt, rows.data() + static_cast<std::size_t>(r) * stride, cols, ptr.data(), tokens, ref);
                    for (int t = 0; t < tokens; ++t) {
                        const double tol = 1e-5 * (std::fabs(ref[t]) + 1.0);
                        SEPPIA_TEST_NEAR(fast[r * tokens + t], ref[t], tol);
                        SEPPIA_TEST_NEAR(slow[r * tokens + t], ref[t], 1e-4 * (std::fabs(ref[t]) + 1.0));
                    }
                }
            }
        }
    }
}

template <ExpertFormat k_fmt>
void tile_rows(const std::byte* rows, std::byte* tiled, int n_rows, int cols) {
    using Tile = kernels::MoeS8tcTile<k_fmt>;
    const int n_sb = cols / k_block_elems;
    const std::size_t rb = kernels::cpu::row_bytes(k_fmt, cols);
    const std::size_t bb = kernels::moe_s8tc_block_bytes(k_fmt);
    for (int strip = 0; strip < n_rows / 16; ++strip) {
        for (int sb = 0; sb < n_sb; ++sb) {
            auto* tile = reinterpret_cast<Tile*>(tiled + (static_cast<std::size_t>(strip) * n_sb + sb) * sizeof(Tile));
            for (int lane = 0; lane < 32; ++lane) {
                const int gid = lane >> 2;
                const int gth = lane & 3;
                const auto* b0 = reinterpret_cast<const uint8_t*>(rows + static_cast<std::size_t>(strip * 16 + gid) * rb + sb * bb);
                const auto* b1 = reinterpret_cast<const uint8_t*>(rows + static_cast<std::size_t>(strip * 16 + gid + 8) * rb + sb * bb);
                for (int g = 0; g < 4; ++g) {
                    const kernels::S8tcU32x2 q0 = kernels::s8tc_pack_ql<k_fmt>(b0, b1, 2 * g, gth);
                    const kernels::S8tcU32x2 q1 = kernels::s8tc_pack_ql<k_fmt>(b0, b1, 2 * g + 1, gth);
                    tile->ql[g][lane] = kernels::S8tcU32x4{q0.x, q0.y, q1.x, q1.y};
                }
            }
            for (int r = 0; r < 16; ++r) {
                const auto* bh = reinterpret_cast<const uint8_t*>(rows + static_cast<std::size_t>(strip * 16 + r) * rb + sb * bb);
                tile->hdr[r] = kernels::s8tc_pack_hdr<k_fmt>(bh);
            }
        }
    }
}

void tile_q4k(const std::byte* rows, std::byte* tiled, int n_rows, int cols) {
    tile_rows<ExpertFormat::q4_k>(rows, tiled, n_rows, cols);
}

template <ExpertFormat k_fmt>
void test_tiled_fmt(int cols) {
    std::mt19937_64 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int n_rows = 32;
    const std::size_t rb = kernels::cpu::row_bytes(k_fmt, cols);
    std::vector<std::byte> rows(rb * n_rows);
    fill_rows(k_fmt, rows.data(), rows.size() / block_bytes(k_fmt), rng);
    std::vector<std::byte> tiled(rows.size());
    tile_rows<k_fmt>(rows.data(), tiled.data(), n_rows, cols);
    std::vector<BlockQ8K> act(static_cast<std::size_t>(5 * cols / k_block_elems));
    std::vector<const BlockQ8K*> ptr(5);
    for (int t = 0; t < 5; ++t) {
        std::vector<float> x(static_cast<std::size_t>(cols));
        for (float& v : x) v = nd(rng);
        ptr[static_cast<std::size_t>(t)] = act.data() + static_cast<std::size_t>(t) * (cols / k_block_elems);
        kernels::cpu::quantize(x.data(), cols, act.data() + static_cast<std::size_t>(t) * (cols / k_block_elems));
    }
    SEPPIA_TEST_CHECK(kernels::cpu::supports_tiled(k_fmt));
    SEPPIA_TEST_EQ(kernels::cpu::tile_bytes(k_fmt), sizeof(kernels::MoeS8tcTile<k_fmt>));
    for (int tokens = 1; tokens <= 5; ++tokens) {
        for (int strip = 0; strip < n_rows / 16; ++strip) {
            float fast[16 * 5];
            float slow[16 * 5];
            const std::byte* sp = tiled.data() + static_cast<std::size_t>(strip) * 16 * rb;
            kernels::cpu::dot_tile(k_fmt, sp, cols, ptr.data(), tokens, fast);
            kernels::cpu::detail::dot_tile_scalar(k_fmt, sp, cols, ptr.data(), tokens, slow);
            for (int r = 0; r < 16; ++r) {
                float ref[8];
                kernels::cpu::detail::dot_scalar(k_fmt, rows.data() + static_cast<std::size_t>(strip * 16 + r) * rb,
                                                 cols, ptr.data(), tokens, ref);
                for (int t = 0; t < tokens; ++t) {
                    const double tol = 1e-5 * (std::fabs(ref[t]) + 1.0) * std::max(1.0, cols / 2048.0);
                    SEPPIA_TEST_NEAR(fast[r * tokens + t], ref[t], tol);
                    SEPPIA_TEST_NEAR(slow[r * tokens + t], ref[t], tol);
                }
            }
        }
    }
}

void test_tiled() {
    for (int cols : {256, 2048, 4096}) {
        test_tiled_fmt<ExpertFormat::q4_k>(cols);
        test_tiled_fmt<ExpertFormat::iq4_xs>(cols);
    }
}

struct Model {
    kernels::cpu::PoolShape shape{512, 256, 6};
    std::vector<std::unique_ptr<AlignedBytes>> planes;
    std::vector<kernels::cpu::LayerExperts> layers;

    explicit Model(std::mt19937_64& rng) {
        const ExpertFormat formats[3][2] = {{ExpertFormat::q4_k, ExpertFormat::q5_k},
                                            {ExpertFormat::q5_k, ExpertFormat::q6_k},
                                            {ExpertFormat::q4_k, ExpertFormat::q6_k}};
        for (const auto& f : formats) {
            kernels::cpu::LayerExperts l{};
            l.gate_up = f[0];
            l.down = f[1];
            l.w13_stride_bytes = 2 * static_cast<std::size_t>(shape.inter) * kernels::cpu::row_bytes(f[0], shape.hidden);
            l.w2_stride_bytes = static_cast<std::size_t>(shape.hidden) * kernels::cpu::row_bytes(f[1], shape.inter);
            planes.push_back(std::make_unique<AlignedBytes>(l.w13_stride_bytes * static_cast<std::size_t>(shape.experts)));
            fill_rows(f[0], planes.back()->ptr, planes.back()->bytes / block_bytes(f[0]), rng);
            l.w13 = planes.back()->ptr;
            planes.push_back(std::make_unique<AlignedBytes>(l.w2_stride_bytes * static_cast<std::size_t>(shape.experts)));
            fill_rows(f[1], planes.back()->ptr, planes.back()->bytes / block_bytes(f[1]), rng);
            l.w2 = planes.back()->ptr;
            layers.push_back(l);
        }
        kernels::cpu::LayerExperts tiled_layer = layers.back();
        planes.push_back(std::make_unique<AlignedBytes>(tiled_layer.w13_stride_bytes * static_cast<std::size_t>(shape.experts)));
        tile_q4k(tiled_layer.w13, planes.back()->ptr, 2 * shape.inter * shape.experts, shape.hidden);
        tiled_layer.w13 = planes.back()->ptr;
        tiled_layer.gate_up_layout = ExpertLayout::s8tc_16x256;
        tiled = tiled_layer;

        kernels::cpu::LayerExperts l{};
        l.gate_up = ExpertFormat::iq4_xs;
        l.down = ExpertFormat::q4_k;
        l.w13_stride_bytes = 2 * static_cast<std::size_t>(shape.inter) * kernels::cpu::row_bytes(l.gate_up, shape.hidden);
        l.w2_stride_bytes = static_cast<std::size_t>(shape.hidden) * kernels::cpu::row_bytes(l.down, shape.inter);
        planes.push_back(std::make_unique<AlignedBytes>(l.w13_stride_bytes * static_cast<std::size_t>(shape.experts)));
        fill_rows(l.gate_up, planes.back()->ptr, planes.back()->bytes / block_bytes(l.gate_up), rng);
        l.w13 = planes.back()->ptr;
        planes.push_back(std::make_unique<AlignedBytes>(l.w2_stride_bytes * static_cast<std::size_t>(shape.experts)));
        fill_rows(l.down, planes.back()->ptr, planes.back()->bytes / block_bytes(l.down), rng);
        l.w2 = planes.back()->ptr;
        iq4 = l;
        planes.push_back(std::make_unique<AlignedBytes>(l.w13_stride_bytes * static_cast<std::size_t>(shape.experts)));
        tile_rows<ExpertFormat::iq4_xs>(l.w13, planes.back()->ptr, 2 * shape.inter * shape.experts, shape.hidden);
        iq4_tiled = l;
        iq4_tiled.w13 = planes.back()->ptr;
        iq4_tiled.gate_up_layout = ExpertLayout::s8tc_16x256;
        planes.push_back(std::make_unique<AlignedBytes>(l.w2_stride_bytes * static_cast<std::size_t>(shape.experts)));
        tile_rows<ExpertFormat::q4_k>(l.w2, planes.back()->ptr, shape.hidden * shape.experts, shape.inter);
        iq4_tiled.w2 = planes.back()->ptr;
        iq4_tiled.down_layout = ExpertLayout::s8tc_16x256;
    }

    kernels::cpu::LayerExperts tiled{};
    kernels::cpu::LayerExperts iq4{};
    kernels::cpu::LayerExperts iq4_tiled{};

    std::vector<kernels::cpu::LayerExperts> pool_layers() const {
        std::vector<kernels::cpu::LayerExperts> out = layers;
        out.push_back(tiled);
        out.push_back(iq4);
        out.push_back(iq4_tiled);
        return out;
    }

    std::vector<double> oracle(int layer, const kernels::cpu::Job& job, const BlockQ8K* act) const {
        const kernels::cpu::LayerExperts& l = layer >= 4 ? iq4 : layers[static_cast<std::size_t>(layer)];
        const std::vector<double> x = oracle_dequant_act(act, shape.hidden);
        const std::byte* w13 = l.w13 + static_cast<std::size_t>(job.expert) * l.w13_stride_bytes;
        const std::size_t gu_rb = kernels::cpu::row_bytes(l.gate_up, shape.hidden);
        std::vector<double> h(static_cast<std::size_t>(shape.inter));
        for (int i = 0; i < shape.inter; ++i) {
            double g = 0.0;
            double u = 0.0;
            for (int c = 0; c < shape.hidden; ++c) {
                g += oracle_weight(l.gate_up, w13 + static_cast<std::size_t>(i) * gu_rb, c) * x[static_cast<std::size_t>(c)];
                u += oracle_weight(l.gate_up, w13 + static_cast<std::size_t>(shape.inter + i) * gu_rb, c) * x[static_cast<std::size_t>(c)];
            }
            h[static_cast<std::size_t>(i)] = g / (1.0 + std::exp(-g)) * u;
        }
        const std::vector<BlockQ8K> hq = oracle_quantize(h);
        const std::vector<double> hd = oracle_dequant_act(hq.data(), shape.inter);
        const std::byte* w2 = l.w2 + static_cast<std::size_t>(job.expert) * l.w2_stride_bytes;
        const std::size_t d_rb = kernels::cpu::row_bytes(l.down, shape.inter);
        std::vector<double> out(static_cast<std::size_t>(shape.hidden));
        for (int r = 0; r < shape.hidden; ++r) {
            double s = 0.0;
            for (int c = 0; c < shape.inter; ++c) {
                s += oracle_weight(l.down, w2 + static_cast<std::size_t>(r) * d_rb, c) * hd[static_cast<std::size_t>(c)];
            }
            out[static_cast<std::size_t>(r)] = s;
        }
        return out;
    }
};

struct Producer {
    std::byte* base;
    kernels::cpu::MailboxLayout layout;

    kernels::cpu::Request& request() const { return *reinterpret_cast<kernels::cpu::Request*>(base + layout.request); }
    kernels::cpu::Response& response() const { return *reinterpret_cast<kernels::cpu::Response*>(base + layout.response); }
    kernels::cpu::Job* jobs() const { return reinterpret_cast<kernels::cpu::Job*>(base + layout.jobs); }
    BlockQ8K* act(int t) const {
        return reinterpret_cast<BlockQ8K*>(base + layout.act) + static_cast<std::size_t>(t) * layout.act_blocks;
    }
    const float* out(int t) const {
        return reinterpret_cast<const float*>(base + layout.out) + static_cast<std::size_t>(t) * layout.hidden;
    }

    void ring(uint32_t seq) const {
        std::atomic_ref(request().seq).store(seq, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (std::atomic_ref(response().done).load(std::memory_order_acquire) != seq) {
            if (std::chrono::steady_clock::now() > deadline) throw test::Failure("pool did not answer");
        }
    }
};

void check_against_oracle(const Model& m, const Producer& p, int layer, int tokens, int jobs) {
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> ref(static_cast<std::size_t>(m.shape.hidden), 0.0);
        for (int j = 0; j < jobs; ++j) {
            const kernels::cpu::Job& job = p.jobs()[j];
            if (((job.token_mask >> t) & 1u) == 0) continue;
            const std::vector<double> e = m.oracle(layer, job, p.act(t));
            for (std::size_t r = 0; r < ref.size(); ++r) ref[r] += job.weight[t] * e[r];
        }
        double err = 0.0;
        double norm = 0.0;
        for (int r = 0; r < m.shape.hidden; ++r) {
            const double d = p.out(t)[r] - ref[static_cast<std::size_t>(r)];
            err += d * d;
            norm += ref[static_cast<std::size_t>(r)] * ref[static_cast<std::size_t>(r)];
        }
        SEPPIA_TEST_CHECK(norm > 0.0);
        SEPPIA_TEST_CHECK(std::sqrt(err / norm) < 1e-3);
    }
}

void test_pool_iq4() {
    std::mt19937_64 rng(13);
    const Model m(rng);
    const kernels::cpu::MailboxLayout layout = kernels::cpu::mailbox_layout(m.shape.hidden);
    AlignedBytes mailbox(layout.total_bytes);
    const int cpus[2] = {0, 1};
    kernels::cpu::Pool pool(m.shape, m.pool_layers(), cpus, mailbox.ptr);
    pool.arm();
    const Producer p{mailbox.ptr, layout};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<std::size_t>(m.shape.hidden));
    for (int t = 0; t < 2; ++t) {
        for (float& v : x) v = nd(rng);
        kernels::cpu::quantize(x.data(), m.shape.hidden, p.act(t));
    }
    uint32_t seq = 0;
    for (int layer : {4, 5}) {
        p.request().layer = layer;
        p.request().tokens = 2;
        p.request().jobs = 2;
        p.jobs()[0] = {1, 0b11u, {0.3f, 0.6f}};
        p.jobs()[1] = {4, 0b01u, {0.7f, 0.0f}};
        p.ring(++seq);
        SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);
        check_against_oracle(m, p, layer, 2, 2);
    }
    pool.disarm();
}

void test_pool() {
    std::mt19937_64 rng(11);
    const Model m(rng);
    const kernels::cpu::MailboxLayout layout = kernels::cpu::mailbox_layout(m.shape.hidden);
    AlignedBytes mailbox(layout.total_bytes);
    const int cpus[3] = {0, 1, 2};
    kernels::cpu::Pool pool(m.shape, m.pool_layers(), cpus, mailbox.ptr);
    SEPPIA_TEST_EQ(pool.threads(), 3);
    pool.arm();
    const Producer p{mailbox.ptr, layout};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<std::size_t>(m.shape.hidden));
    for (int t = 0; t < 3; ++t) {
        for (float& v : x) v = nd(rng);
        kernels::cpu::quantize(x.data(), m.shape.hidden, p.act(t));
    }

    p.request().layer = 0;
    p.request().tokens = 3;
    p.request().jobs = 3;
    p.jobs()[0] = {2, 0b011u, {0.5f, 0.25f, 0.0f}};
    p.jobs()[1] = {5, 0b110u, {0.0f, 0.75f, 0.125f}};
    p.jobs()[2] = {0, 0b100u, {0.0f, 0.0f, 0.875f}};
    p.ring(1);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);
    check_against_oracle(m, p, 0, 3, 3);

    p.request().layer = 1;
    p.request().tokens = 1;
    p.request().jobs = 2;
    p.jobs()[0] = {4, 0b1u, {0.6f}};
    p.jobs()[1] = {1, 0b1u, {0.4f}};
    p.ring(2);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);
    check_against_oracle(m, p, 1, 1, 2);

    p.request().jobs = 0;
    p.ring(3);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);

    p.request().jobs = 1;
    p.jobs()[0] = {m.shape.experts, 0b1u, {1.0f}};
    p.ring(4);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::bad_request);
    SEPPIA_TEST_EQ(p.out(0)[0], 0.0f);
    p.jobs()[0] = {1, 0b10u, {1.0f}};
    p.ring(5);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::bad_request);

    p.request().layer = 3;
    p.request().tokens = 2;
    p.request().jobs = 2;
    p.jobs()[0] = {1, 0b11u, {0.3f, 0.6f}};
    p.jobs()[1] = {4, 0b01u, {0.7f, 0.0f}};
    p.ring(6);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);
    check_against_oracle(m, p, 2, 2, 2);

    pool.rebase(100);
    SEPPIA_TEST_EQ(pool.served(), 100u);
    pool.arm();
    p.request().layer = 1;
    p.request().tokens = 1;
    p.request().jobs = 1;
    p.jobs()[0] = {3, 0b1u, {1.0f}};
    p.ring(101);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);
    check_against_oracle(m, p, 1, 1, 1);

    const kernels::cpu::PoolStats st = pool.stats();
    SEPPIA_TEST_EQ(st.requests, uint64_t{5});
    SEPPIA_TEST_EQ(st.rejected, uint64_t{2});
    SEPPIA_TEST_EQ(st.jobs, uint64_t{8});
    pool.disarm();
}

void ring_one(const Model& m, const Producer& p, std::mt19937_64& rng, uint32_t seq) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<std::size_t>(m.shape.hidden));
    for (float& v : x) v = nd(rng);
    kernels::cpu::quantize(x.data(), m.shape.hidden, p.act(0));
    p.request().layer = 0;
    p.request().tokens = 1;
    p.request().jobs = 2;
    p.jobs()[0] = {2, 0b1u, {0.7f}};
    p.jobs()[1] = {4, 0b1u, {0.3f}};
    p.ring(seq);
    SEPPIA_TEST_CHECK(p.response().status == kernels::cpu::Status::ok);
    check_against_oracle(m, p, 0, 1, 2);
}

void test_pool_idle_timing() {
    std::mt19937_64 rng(23);
    const Model m(rng);
    const kernels::cpu::MailboxLayout layout = kernels::cpu::mailbox_layout(m.shape.hidden);
    const int cpus[2] = {0, 1};
    {
        AlignedBytes mailbox(layout.total_bytes);
        const kernels::cpu::PoolTiming dozy{2'000'000, 5'000'000, 200'000};
        kernels::cpu::Pool pool(m.shape, m.pool_layers(), cpus, mailbox.ptr, dozy);
        const Producer p{mailbox.ptr, layout};
        pool.arm();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        ring_one(m, p, rng, 1);
        SEPPIA_TEST_EQ(pool.stats().late_wakes, uint64_t{1});
        ring_one(m, p, rng, 2);
        SEPPIA_TEST_EQ(pool.stats().requests, uint64_t{2});
        pool.disarm();
    }
    {
        AlignedBytes mailbox(layout.total_bytes);
        const kernels::cpu::PoolTiming graced{2'000'000, 10'000'000'000, 200'000};
        kernels::cpu::Pool pool(m.shape, m.pool_layers(), cpus, mailbox.ptr, graced);
        const Producer p{mailbox.ptr, layout};
        pool.arm();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        ring_one(m, p, rng, 1);
        SEPPIA_TEST_EQ(pool.stats().late_wakes, uint64_t{0});
        pool.disarm();
    }
}

void test_rejects_bad_shape() {
    const kernels::cpu::MailboxLayout layout = kernels::cpu::mailbox_layout(512);
    AlignedBytes mailbox(layout.total_bytes);
    const int cpus[1] = {0};
    SEPPIA_TEST_THROWS(kernels::cpu::Pool({500, 256, 4}, {}, cpus, mailbox.ptr), std::runtime_error);
    SEPPIA_TEST_THROWS(kernels::cpu::Pool({512, 256, 4}, {}, cpus, nullptr), std::runtime_error);
}

}  // namespace

int main() {
    return test::run("kernels_cpu_moe", [] {
        test_quantize();
        test_dot();
        test_dot_group();
        test_tiled();
        test_pool();
        test_pool_iq4();
        test_pool_idle_timing();
        test_rejects_bad_shape();
    });
}
