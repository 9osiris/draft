#pragma once

#include "model.h"

#include <vector>

namespace draft {

struct Stats {
    int target_forwards = 0;  // one per round, the parallel verify pass
    int target_positions = 0; // dist calls inside those passes
    int draft_forwards = 0;   // one per proposed token
    int proposed = 0;
    int accepted = 0;
    int tokens = 0;

    double acceptance_rate() const;
    double tokens_per_forward() const;
    // speedup vs plain greedy, assuming a draft forward costs
    // draft_cost of a target forward (0.1 by default)
    double speedup(double draft_cost = 0.1) const;
};

struct Result {
    std::vector<int> tokens; // generated tokens, prompt not included
    Stats stats;
};

// speculative decoding: a small draft model proposes k tokens, the
// target model checks them all in one parallel pass, the longest
// matching prefix is kept and one extra token comes from the target
struct SpecDecoder {
    const Model& target;
    const Model& draft;
    int k; // draft tokens proposed per round

    SpecDecoder(const Model& target, const Model& draft, int k);

    // greedy: output is exactly what greedy target decoding gives
    Result decode_greedy(const std::vector<int>& prompt, int max_tokens);
    // sampled: output distribution matches the target exactly
    Result decode_sample(const std::vector<int>& prompt, int max_tokens, Rng& rng);

    // plain baselines, for comparison and tests
    static std::vector<int> greedy_only(const Model& target,
                                        const std::vector<int>& prompt,
                                        int max_tokens);
    static std::vector<int> sample_only(const Model& target,
                                        const std::vector<int>& prompt,
                                        int max_tokens, Rng& rng);
};

} // namespace draft
