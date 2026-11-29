#pragma once

#include <cstdint>
#include <vector>

namespace draft {

// token 0 is end of sequence, never generated as normal text
inline constexpr int kEos = 0;

// splitmix64 rng, deterministic per seed
struct Rng {
    uint64_t state;
    std::vector<double> fixed;
    size_t fixed_at = 0;

    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64();
    double uniform(); // [0, 1)
    // fixed uniforms are consumed first, then splitmix takes over
    void fix(const std::vector<double>& values);
};

// a model is just a next-token distribution over a prefix
struct Model {
    virtual ~Model() = default;
    virtual int vocab_size() const = 0;
    // probabilities, sums to 1, index is the token id
    virtual std::vector<double> dist(const std::vector<int>& prefix) const = 0;

    int greedy(const std::vector<int>& prefix) const;
    int sample(const std::vector<int>& prefix, Rng& rng) const;
    // n highest-probability tokens, prob desc, id asc on ties
    std::vector<int> topk(const std::vector<int>& prefix, int n) const;
};

// deterministic fake model: scores come from a hash of the last few
// tokens, so the same prefix always gives the same distribution
struct FakeModel : Model {
    uint64_t seed;
    int vocab;
    double temperature;

    FakeModel(uint64_t seed, int vocab = 64, double temperature = 1.0);
    int vocab_size() const override { return vocab; }
    std::vector<double> dist(const std::vector<int>& prefix) const override;
};

// wraps another model and swaps its top two tokens on a fraction of
// prefixes, so it agrees with the base most of the time but not always
struct PerturbedModel : Model {
    const Model& base;
    double agree; // 0 to 1, fraction of prefixes left untouched
    uint64_t seed;

    PerturbedModel(const Model& base, double agree, uint64_t seed);
    int vocab_size() const override { return base.vocab_size(); }
    std::vector<double> dist(const std::vector<int>& prefix) const override;
};

// sample one token from a distribution with an rng
int sample_from(const std::vector<double>& dist, Rng& rng);

} // namespace draft
