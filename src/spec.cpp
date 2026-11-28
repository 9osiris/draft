#include "spec.h"

#include <algorithm>

namespace draft {

double Stats::acceptance_rate() const {
    if (proposed == 0) return 0.0;
    return (double)accepted / proposed;
}

double Stats::tokens_per_forward() const {
    if (target_forwards == 0) return 0.0;
    return (double)tokens / target_forwards;
}

double Stats::speedup(double draft_cost) const {
    if (tokens == 0) return 0.0;
    double cost = target_forwards + draft_cost * draft_forwards;
    if (cost == 0) return 0.0;
    return tokens / cost; // plain greedy gets 1 token per target forward
}

SpecDecoder::SpecDecoder(const Model& target_, const Model& draft_, int k_)
    : target(target_), draft(draft_), k(k_) {}

std::vector<int> SpecDecoder::greedy_only(const Model& target,
                                          const std::vector<int>& prompt,
                                          int max_tokens) {
    std::vector<int> tokens = prompt;
    std::vector<int> out;
    for (int i = 0; i < max_tokens; i++) {
        int t = target.greedy(tokens);
        if (t == kEos) break;
        tokens.push_back(t);
        out.push_back(t);
    }
    return out;
}

std::vector<int> SpecDecoder::sample_only(const Model& target,
                                          const std::vector<int>& prompt,
                                          int max_tokens, Rng& rng) {
    std::vector<int> tokens = prompt;
    std::vector<int> out;
    for (int i = 0; i < max_tokens; i++) {
        int t = target.sample(tokens, rng);
        if (t == kEos) break;
        tokens.push_back(t);
        out.push_back(t);
    }
    return out;
}

Result SpecDecoder::decode_greedy(const std::vector<int>& prompt, int max_tokens) {
    std::vector<int> tokens = prompt;
    std::vector<int> out;
    Stats stats;

    while ((int)out.size() < max_tokens) {
        // draft phase: propose k tokens, one draft forward each
        std::vector<int> draft_tokens;
        std::vector<int> ctx = tokens;
        for (int i = 0; i < k; i++) {
            int t = draft.greedy(ctx);
            draft_tokens.push_back(t);
            stats.draft_forwards++;
            if (t == kEos) break;
            ctx.push_back(t);
        }

        // verify phase: one target forward scores every position
        stats.target_forwards++;
        bool done = false;
        int accepted = 0;
        std::vector<int> round_base = tokens;
        for (int i = 0; i < (int)draft_tokens.size(); i++) {
            std::vector<int> prefix = round_base;
            for (int j = 0; j < i; j++) prefix.push_back(draft_tokens[j]);
            stats.target_positions++;
            int expected = target.greedy(prefix);
            if (expected != draft_tokens[i]) break;
            accepted++;
            if (draft_tokens[i] == kEos) {
                done = true;
                break;
            }
            tokens.push_back(draft_tokens[i]);
            out.push_back(draft_tokens[i]);
        }
        stats.proposed += (int)draft_tokens.size();
        stats.accepted += accepted;

        if (!done && (int)out.size() < max_tokens) {
            // bonus token from the target at the first mismatch,
            // or after the whole draft when everything matched
            stats.target_positions++;
            int bonus = target.greedy(tokens);
            if (bonus == kEos) {
                done = true;
            } else {
                tokens.push_back(bonus);
                out.push_back(bonus);
            }
        }
        if ((int)out.size() >= max_tokens) {
            // a round can overshoot the cap, keep the first max_tokens
            out.resize(max_tokens);
            tokens.resize(prompt.size() + max_tokens);
            break;
        }
        if (done) break;
    }

    stats.tokens = (int)out.size();
    return {out, stats};
}

Result SpecDecoder::decode_sample(const std::vector<int>& prompt, int max_tokens,
                                  Rng& rng) {
    std::vector<int> tokens = prompt;
    std::vector<int> out;
    Stats stats;

    while ((int)out.size() < max_tokens) {
        // draft phase: sample k tokens, keep each full distribution
        // for the residual math on rejection
        std::vector<int> draft_tokens;
        std::vector<std::vector<double>> draft_dists;
        std::vector<int> ctx = tokens;
        for (int i = 0; i < k; i++) {
            std::vector<double> d = draft.dist(ctx);
            int t = sample_from(d, rng);
            draft_tokens.push_back(t);
            draft_dists.push_back(d);
            stats.draft_forwards++;
            if (t == kEos) break;
            ctx.push_back(t);
        }

        // verify phase: accept each token with prob min(1, p/q)
        stats.target_forwards++;
        bool done = false;
        bool rejected = false;
        int accepted = 0;
        std::vector<int> round_base = tokens;
        for (int i = 0; i < (int)draft_tokens.size(); i++) {
            std::vector<int> prefix = round_base;
            for (int j = 0; j < i; j++) prefix.push_back(draft_tokens[j]);
            stats.target_positions++;
            std::vector<double> p = target.dist(prefix);
            double q = draft_dists[i][draft_tokens[i]];
            double accept_prob = std::min(1.0, p[draft_tokens[i]] / q);
            if (rng.uniform() < accept_prob) {
                accepted++;
                if (draft_tokens[i] == kEos) {
                    done = true;
                    break;
                }
                tokens.push_back(draft_tokens[i]);
                out.push_back(draft_tokens[i]);
            } else {
                // rejection: sample from the residual norm(max(0, p - q))
                std::vector<double> residual(p.size());
                double sum = 0;
                for (size_t t = 0; t < p.size(); t++) {
                    residual[t] = std::max(0.0, p[t] - draft_dists[i][t]);
                    sum += residual[t];
                }
                int bonus;
                if (sum <= 0) {
                    bonus = target.greedy(prefix);
                } else {
                    for (double& v : residual) v /= sum;
                    bonus = sample_from(residual, rng);
                }
                if (bonus == kEos) {
                    done = true;
                } else {
                    tokens.push_back(bonus);
                    out.push_back(bonus);
                }
                rejected = true;
                break;
            }
        }
        stats.proposed += (int)draft_tokens.size();
        stats.accepted += accepted;

        if (!rejected && !done && (int)out.size() < max_tokens) {
            // everything matched, one bonus token from the target
            stats.target_positions++;
            int bonus = target.sample(tokens, rng);
            if (bonus == kEos) {
                done = true;
            } else {
                tokens.push_back(bonus);
                out.push_back(bonus);
            }
        }
        if ((int)out.size() >= max_tokens) {
            // a round can overshoot the cap, keep the first max_tokens
            out.resize(max_tokens);
            tokens.resize(prompt.size() + max_tokens);
            break;
        }
        if (done) break;
    }

    stats.tokens = (int)out.size();
    return {out, stats};
}

} // namespace draft
