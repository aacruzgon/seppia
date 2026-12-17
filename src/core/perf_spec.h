#pragma once

#include <string>

namespace seppia::perf {

enum class SpecSource : int { drafter, suffix_override, host_suffix, wide, count };

void record_spec_source(SpecSource source, int proposed_tokens, int accepted_tokens) noexcept;
std::string format_spec_sources();
std::string format_spec_shape();
void record_spec_wide(int proposed_tokens, int accepted_tokens, double ms) noexcept;
std::string format_spec_wide();

}
