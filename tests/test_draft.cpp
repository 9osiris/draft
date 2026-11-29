#include "../src/model.h"
#include "../src/spec.h"
#include "../src/tree.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace draft;

static int passed = 0;
static int failed = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        passed++;
    } else {
        failed++;
        printf("FAIL: %s\n", name);
    }
}

// a model that always returns the same distribution, for exact tests
struct FixedModel : Model {
    std::vector<double> fixed;
    explicit FixedModel(std::vector<double> d) : fixed(d) {}
    int vocab_size() const override { return (int)fixed.size(); }
    std::vector<double> dist(const std::vector<int>&) const override { return fixed; }
};

int main() {
    // rng: same seed, same stream; uniforms stay in [0, 1)
    {
        Rng a(42), b(42);
        bool same = true, in_range = true;
        for (int i = 0; i < 1000; i++) {
            double x = a.uniform(), y = b.uniform();
            if (x != y) same = false;
            if (x < 0 || x >= 1) in_range = false;
        }
        check(same, "rng deterministic per seed");
        check(in_range, "rng uniforms in range");
        Rng c(43), d(42);
        check(c.uniform() != d.uniform(), "rng varies by seed");
    }

    // fake model: distributions sum to 1, deterministic, eos never greedy
    {
        FakeModel m(42);
        std::vector<int> prefix = {5, 12, 7};
        std::vector<double> d = m.dist(prefix);
        double sum = 0;
        for (double p : d) sum += p;
        check(std::abs(sum - 1.0) < 1e-9, "fake dist sums to 1");
        check(m.dist(prefix) == d, "fake dist deterministic");
        check(m.greedy(prefix) != kEos, "fake greedy never eos");
        FakeModel other(43);
        check(other.dist(prefix) != d, "fake dist varies by seed");
        check(m.dist({5, 12, 7, 3}) != d, "fake dist varies by prefix");
    }

    // perturbed model: agree 1.0 is the base, agree 0.0 always differs greedily
    {
        FakeModel base(42);
        PerturbedModel same(base, 1.0, 7);
        PerturbedModel diff(base, 0.0, 7);
        bool all_same = true, all_diff = true;
        for (int i = 0; i < 200; i++) {
            std::vector<int> prefix = {i % 64, (i * 7) % 64};
            if (same.dist(prefix) != base.dist(prefix)) all_same = false;
            if (diff.greedy(prefix) == base.greedy(prefix)) all_diff = false;
        }
        check(all_same, "perturbed agree 1.0 equals base");
        check(all_diff, "perturbed agree 0.0 always flips greedy");
    }

    // greedy spec decoding matches plain greedy, every k and agreement
    {
        std::vector<std::vector<int>> prompts = {{5, 12, 7}, {1}, {9, 3, 3, 20, 44}};
        int ks[] = {0, 1, 2, 4, 8};
        double agrees[] = {0.0, 0.5, 1.0};
        bool ok = true;
        for (auto& prompt : prompts)
            for (int k : ks)
                for (double agree : agrees) {
                    FakeModel target(42);
                    PerturbedModel draft(target, agree, 7);
                    SpecDecoder dec(target, draft, k);
                    Result r = dec.decode_greedy(prompt, 30);
                    if (r.tokens != SpecDecoder::greedy_only(target, prompt, 30)) ok = false;
                    if ((int)r.tokens.size() > 30) ok = false;
                }
        check(ok, "greedy spec matches plain greedy everywhere");
    }

    // agree 1.0: everything accepted, k+1 tokens per target forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 1.0, 7);
        SpecDecoder dec(target, draft, 4);
        Result r = dec.decode_greedy({5, 12, 7}, 20);
        check(r.stats.accepted == r.stats.proposed, "agree 1.0 accepts all");
        check(r.stats.target_forwards == 4, "agree 1.0 four forwards for 20 tokens");
        check(r.stats.tokens_per_forward() == 5.0, "agree 1.0 five tokens per forward");
        check(r.stats.draft_forwards == 16, "agree 1.0 sixteen draft forwards");
    }

    // agree 0.0: nothing accepted, one token per target forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.0, 7);
        SpecDecoder dec(target, draft, 4);
        Result r = dec.decode_greedy({5, 12, 7}, 20);
        check(r.stats.accepted == 0, "agree 0.0 accepts none");
        check(r.stats.target_forwards == 20, "agree 0.0 twenty forwards for 20 tokens");
        check(r.stats.tokens_per_forward() == 1.0, "agree 0.0 one token per forward");
        check(std::abs(r.stats.speedup() - 1.0 / 1.4) < 1e-9, "agree 0.0 speedup below 1");
    }

    // k=0 is plain greedy, one forward per token
    {
        FakeModel target(42);
        PerturbedModel draft(target, 1.0, 7);
        SpecDecoder dec(target, draft, 0);
        Result r = dec.decode_greedy({5, 12, 7}, 10);
        check(r.tokens == SpecDecoder::greedy_only(target, {5, 12, 7}, 10), "k=0 matches plain");
        check(r.stats.target_forwards == 10, "k=0 ten forwards for 10 tokens");
        check(r.stats.proposed == 0, "k=0 proposes nothing");
    }

    // eos handling: a model that only ever says eos stops at once
    {
        FixedModel eos_only({1.0, 0.0, 0.0});
        SpecDecoder dec(eos_only, eos_only, 4);
        Result r = dec.decode_greedy({5}, 10);
        check(r.tokens.empty(), "eos only model generates nothing");
        check(r.stats.target_forwards == 1, "eos only model takes one round");
        Rng eos_rng(1);
        Result s = dec.decode_sample({5}, 10, eos_rng);
        check(s.tokens.empty(), "eos only model samples nothing");
    }

    // sampled accept path, exact numbers: target splits 1/2, draft always
    // proposes token 1, accept prob is 0.5, fixed uniform 0.3 accepts
    {
        FixedModel target({0.0, 0.5, 0.5});
        FixedModel draftm({0.0, 1.0, 0.0});
        Rng rng(1);
        rng.fix({0.1, 0.3}); // draft samples token 1, accept draw 0.3 < 0.5
        SpecDecoder dec(target, draftm, 1);
        Result r = dec.decode_sample({5}, 1, rng);
        check(r.tokens.size() == 1 && r.tokens[0] == 1, "sampled accept keeps draft token");
        check(r.stats.accepted == 1, "sampled accept counts one");
    }

    // sampled reject path: fixed uniform 0.7 rejects, residual is all token 2
    {
        FixedModel target({0.0, 0.5, 0.5});
        FixedModel draftm({0.0, 1.0, 0.0});
        Rng rng(1);
        rng.fix({0.1, 0.7, 0.4}); // draft token 1, reject, residual picks token 2
        SpecDecoder dec(target, draftm, 1);
        Result r = dec.decode_sample({5}, 1, rng);
        check(r.tokens.size() == 1 && r.tokens[0] == 2, "sampled reject takes residual token");
        check(r.stats.accepted == 0, "sampled reject counts zero");
    }

    // sampled with draft == target keeps the target distribution:
    // first-token frequencies over many runs match the target dist
    {
        FakeModel target(1234);
        std::vector<double> p = target.dist({5, 12, 7});
        std::vector<int> counts(target.vocab_size(), 0);
        int runs = 4000;
        for (int i = 0; i < runs; i++) {
            Rng rng(1000 + i);
            SpecDecoder dec(target, target, 4);
            Result r = dec.decode_sample({5, 12, 7}, 1, rng);
            if (!r.tokens.empty()) counts[r.tokens[0]]++;
        }
        double tv = 0;
        for (int t = 0; t < target.vocab_size(); t++)
            tv += std::abs((double)counts[t] / runs - p[t]);
        tv /= 2;
        printf("    sampled tv distance %.4f over %d runs\n", tv, runs);
        check(tv < 0.06, "sampled first token matches target distribution");
    }

    // sampled with draft == target: acceptance is always 1, every token
    // comes from the draft, so the bonus is the only target sample
    {
        FakeModel target(42);
        Rng rng(9);
        SpecDecoder dec(target, target, 4);
        Result r = dec.decode_sample({5, 12, 7}, 20, rng);
        check(r.stats.accepted == r.stats.proposed, "identical draft accepts all sampled");
        check(r.stats.target_forwards == 4, "identical draft four forwards for 20 tokens");
    }

    // stats stay consistent: accepted never exceeds proposed, tokens match
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.5, 7);
        SpecDecoder dec(target, draft, 8);
        Result r = dec.decode_greedy({5, 12, 7}, 50);
        check(r.stats.accepted <= r.stats.proposed, "accepted within proposed");
        check(r.stats.tokens == (int)r.tokens.size(), "stats tokens match output");
        check(r.stats.draft_forwards == r.stats.proposed, "draft forwards match proposed");
        check(r.stats.tokens_per_forward() > 1.0, "agree 0.5 beats one token per forward");
    }

    // topk: prob desc, id asc on ties
    {
        FixedModel m({0.1, 0.5, 0.3, 0.1});
        check(m.topk({5}, 2) == std::vector<int>({1, 2}), "topk takes the top two");
        check(m.topk({5}, 10) == std::vector<int>({1, 2, 0, 3}), "topk caps at vocab");
        check(m.topk({5}, 0).empty(), "topk zero is empty");
    }

    // tree build: branch 2 depth 3 is a full tree, 15 nodes, 7 expansions
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.8, 7);
        TreeDecoder dec(target, draft, 2, 3);
        Tree tree = dec.build({5, 12, 7});
        check(tree.nodes.size() == 15, "tree branch 2 depth 3 has 15 nodes");
        check(tree.draft_tokens() == 14, "tree branch 2 depth 3 proposes 14");
        check(tree.draft_forwards == 7, "tree branch 2 depth 3 expands 7 nodes");
        check(tree.nodes[0].token == -1 && tree.nodes[0].parent == -1, "tree root is empty");
        bool parents_ok = true;
        for (size_t i = 1; i < tree.nodes.size(); i++)
            if (tree.nodes[i].parent < 0 || tree.nodes[i].parent >= (int)i) parents_ok = false;
        check(parents_ok, "tree parents always precede children");
    }

    // tree build respects the node cap
    {
        FakeModel target(42);
        TreeDecoder dec(target, target, 4, 5);
        dec.max_nodes = 40;
        Tree tree = dec.build({5, 12, 7});
        check((int)tree.nodes.size() <= 40, "tree build respects max_nodes");
    }

    // greedy tree decoding matches plain greedy, every shape and agreement
    {
        std::vector<std::vector<int>> prompts = {{5, 12, 7}, {1}, {9, 3, 3, 20, 44}};
        int branches[] = {1, 2, 4};
        int depths[] = {1, 2, 3, 4};
        double agrees[] = {0.0, 0.5, 1.0};
        bool ok = true;
        for (auto& prompt : prompts)
            for (int b : branches)
                for (int d : depths)
                    for (double agree : agrees) {
                        FakeModel target(42);
                        PerturbedModel draft(target, agree, 7);
                        TreeDecoder dec(target, draft, b, d);
                        Result r = dec.decode_tree_greedy(prompt, 30);
                        if (r.tokens != SpecDecoder::greedy_only(target, prompt, 30)) ok = false;
                        if ((int)r.tokens.size() > 30) ok = false;
                    }
        check(ok, "greedy tree matches plain greedy everywhere");
    }

    // branch 1 is just the chain: same tokens, same forwards as k=depth
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.5, 7);
        TreeDecoder tree_dec(target, draft, 1, 4);
        SpecDecoder chain_dec(target, draft, 4);
        Result t = tree_dec.decode_tree_greedy({5, 12, 7}, 20);
        Result c = chain_dec.decode_greedy({5, 12, 7}, 20);
        check(t.tokens == c.tokens, "branch 1 tree matches chain tokens");
        check(t.stats.target_forwards == c.stats.target_forwards, "branch 1 tree matches chain forwards");
    }

    // agree 1.0 tree: depth 4 gives 5 tokens per target forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 1.0, 7);
        TreeDecoder dec(target, draft, 2, 4);
        Result r = dec.decode_tree_greedy({5, 12, 7}, 20);
        check(r.stats.target_forwards == 4, "agree 1.0 tree four forwards for 20 tokens");
        check(r.stats.tokens_per_forward() == 5.0, "agree 1.0 tree five tokens per forward");
        check(r.stats.accepted == 16, "agree 1.0 tree accepts 16 over 4 rounds");
    }

    // agree 0.0 tree with branch 2: the swap puts the target token second,
    // so the tree still catches it and gets 5 tokens per forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.0, 7);
        TreeDecoder dec(target, draft, 2, 4);
        Result r = dec.decode_tree_greedy({5, 12, 7}, 20);
        check(r.stats.target_forwards == 4, "agree 0.0 branch 2 four forwards for 20 tokens");
        check(r.stats.tokens_per_forward() == 5.0, "agree 0.0 branch 2 five tokens per forward");
        check(r.stats.accepted == 16, "agree 0.0 branch 2 accepts 16");
    }

    // agree 0.0 tree with branch 1: nothing to catch it, one per forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.0, 7);
        TreeDecoder dec(target, draft, 1, 4);
        Result r = dec.decode_tree_greedy({5, 12, 7}, 20);
        check(r.stats.target_forwards == 20, "agree 0.0 branch 1 twenty forwards");
        check(r.stats.tokens_per_forward() == 1.0, "agree 0.0 branch 1 one token per forward");
    }

    // eos only model with a tree still stops at once
    {
        FixedModel eos_only({1.0, 0.0, 0.0});
        TreeDecoder dec(eos_only, eos_only, 2, 3);
        Result r = dec.decode_tree_greedy({5}, 10);
        check(r.tokens.empty(), "eos only tree generates nothing");
        check(r.stats.target_forwards == 1, "eos only tree takes one round");
    }

    // tree stats stay consistent
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.5, 7);
        TreeDecoder dec(target, draft, 4, 3);
        Result r = dec.decode_tree_greedy({5, 12, 7}, 50);
        check(r.stats.accepted <= r.stats.proposed, "tree accepted within proposed");
        check(r.stats.tokens == (int)r.tokens.size(), "tree stats tokens match output");
        check(r.stats.tokens_per_forward() > 1.0, "tree agree 0.5 beats one token per forward");
    }

    printf("%d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
