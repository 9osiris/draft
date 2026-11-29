#include "model.h"

#include <algorithm>
#include <cmath>

namespace draft {

static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t Rng::next_u64() {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double Rng::uniform() {
    if (fixed_at < fixed.size()) return fixed[fixed_at++];
    // top 53 bits into [0, 1)
    return (double)(next_u64() >> 11) / 9007199254740992.0;
}

void Rng::fix(const std::vector<double>& values) {
    fixed = values;
    fixed_at = 0;
}

int Model::greedy(const std::vector<int>& prefix) const {
    std::vector<double> d = dist(prefix);
    int best = 0;
    for (int i = 1; i < (int)d.size(); i++)
        if (d[i] > d[best]) best = i;
    return best;
}

int Model::sample(const std::vector<int>& prefix, Rng& rng) const {
    return sample_from(dist(prefix), rng);
}

std::vector<int> Model::topk(const std::vector<int>& prefix, int n) const {
    std::vector<double> d = dist(prefix);
    std::vector<int> idx(d.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (d[a] != d[b]) return d[a] > d[b];
        return a < b;
    });
    if (n < (int)idx.size()) idx.resize(n);
    return idx;
}

int sample_from(const std::vector<double>& dist, Rng& rng) {
    double total = 0;
    for (double p : dist) total += p;
    double r = rng.uniform() * total;
    double acc = 0;
    for (int i = 0; i < (int)dist.size(); i++) {
        acc += dist[i];
        if (r < acc) return i;
    }
    return (int)dist.size() - 1;
}

FakeModel::FakeModel(uint64_t seed_, int vocab_, double temperature_)
    : seed(seed_), vocab(vocab_), temperature(temperature_) {}

std::vector<double> FakeModel::dist(const std::vector<int>& prefix) const {
    // hash the last few tokens, the model only looks back 4
    uint64_t h = seed;
    size_t start = prefix.size() > 4 ? prefix.size() - 4 : 0;
    for (size_t i = start; i < prefix.size(); i++)
        h = mix64(h ^ (uint64_t)(prefix[i] + 1) * 0x9e3779b97f4a7c15ULL);

    std::vector<double> out(vocab);
    double sum = 0;
    for (int t = 0; t < vocab; t++) {
        double score;
        if (t == kEos) {
            score = -8.0; // eos is possible, almost never the argmax
        } else {
            uint64_t th = mix64(h ^ (uint64_t)(t + 1) * 0xbf58476d1ce4e5b9ULL);
            // full 53-bit fraction, so two tokens basically never tie
            score = ((double)(th >> 11) / 9007199254740992.0) * 4.0 - 2.0; // [-2, 2)
        }
        out[t] = std::exp(score / temperature);
        sum += out[t];
    }
    for (double& p : out) p /= sum;
    return out;
}

PerturbedModel::PerturbedModel(const Model& base_, double agree_, uint64_t seed_)
    : base(base_), agree(agree_), seed(seed_) {}

std::vector<double> PerturbedModel::dist(const std::vector<int>& prefix) const {
    std::vector<double> d = base.dist(prefix);
    if (agree >= 1.0) return d;
    // hash the prefix to decide if this one gets perturbed
    uint64_t h = seed;
    for (int t : prefix) h = mix64(h ^ (uint64_t)(t + 1) * 0x9e3779b97f4a7c15ULL);
    double roll = (double)(h % 1000) / 1000.0;
    if (roll < agree) return d;
    // swap the top two tokens, so greedy picks the wrong one
    int top = 0, second = 1;
    if (d[second] > d[top]) std::swap(top, second);
    for (int i = 2; i < (int)d.size(); i++) {
        if (d[i] > d[top]) {
            second = top;
            top = i;
        } else if (d[i] > d[second]) {
            second = i;
        }
    }
    std::swap(d[top], d[second]);
    return d;
}

} // namespace draft
