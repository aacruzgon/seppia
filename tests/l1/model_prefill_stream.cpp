#include "engine/validate.h"
#include "l1_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

struct Logits {
    std::vector<std::vector<float>> prefill;
    std::vector<float> decode;
};

Options stream_options(const std::filesystem::path& model_path, std::size_t ring_bytes,
                       bool fused_combine) {
    Options opt = make_base_options(model_path, 4096, true, false);
    opt.overrides.prefill_chunk_tokens = 2048;
    opt.prefill_ring_bytes = ring_bytes;
    opt.prefill_fused_combine = fused_combine;
    if (const std::string mb = os::env_var("SEPPIA_TEST_MOE_HOST_MB"); !mb.empty()) {
        opt.moe_host_bytes = static_cast<std::size_t>(std::stoull(mb)) << 20;
    }
    return opt;
}

Logits run_session(const Options& opt, const std::vector<std::vector<int32_t>>& prompts) {
    validate::LogitsSession session(opt);
    Logits out;
    for (const auto& p : prompts) out.prefill.push_back(session.prefill_logits(p));
    const std::vector<float>& last = out.prefill.back();
    const auto next = static_cast<int32_t>(std::max_element(last.begin(), last.end()) - last.begin());
    out.decode = session.decode_logits(next, static_cast<int>(prompts.back().size()));
    return out;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return m;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_prefill_stream", [&] {
        const std::vector<std::vector<int32_t>> prompts = {make_random_ids(907, 300),
                                                           make_random_ids(911, 1500)};
        constexpr std::size_t k_ring_bytes = std::size_t{128} << 20;

        const Logits off = run_session(stream_options(*model_path, 0, true), prompts);
        const Logits on = run_session(stream_options(*model_path, k_ring_bytes, true), prompts);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            SEPPIA_TEST_CHECK(bit_equal(off.prefill[i], on.prefill[i]));
        }
        SEPPIA_TEST_CHECK(bit_equal(off.decode, on.decode));
        std::printf("PASS ring on vs off: %zu prompts + 1 decode step bit-identical\n",
                    prompts.size());

        const Logits unfused = run_session(stream_options(*model_path, k_ring_bytes, false), prompts);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const double d = max_abs_diff(unfused.prefill[i], on.prefill[i]);
            const double cs = cosine(unfused.prefill[i], on.prefill[i]);
            std::printf("fused vs unfused combine, prompt %zu: max |dlogit| %.4f, cos %.6f\n", i,
                        d, cs);
            SEPPIA_TEST_CHECK(cs > 0.99);
        }
    });
}
