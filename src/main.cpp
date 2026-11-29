#include "../src/model.h"
#include "../src/spec.h"
#include "../src/tree.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace draft;

static void usage() {
    printf("draft - speculative decoding for llm inference\n");
    printf("usage:\n");
    printf("  draft demo [--k N] [--agree F] [--tokens N] [--seed N] [--prompt 1,2,3]\n");
    printf("  draft demo --branch B --depth D [--agree F] [--tokens N] [--seed N]\n");
    printf("  draft verify\n");
    printf("  draft bench [--tokens N] [--seed N]\n");
    printf("  draft bench --tree [--agree F] [--tokens N] [--seed N]\n");
}

static int flag_int(int argc, char** argv, const char* name, int def) {
    for (int i = 0; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0) return atoi(argv[i + 1]);
    return def;
}

static double flag_double(int argc, char** argv, const char* name, double def) {
    for (int i = 0; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0) return atof(argv[i + 1]);
    return def;
}

static std::vector<int> flag_prompt(int argc, char** argv) {
    for (int i = 0; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--prompt") != 0) continue;
        std::vector<int> out;
        std::string s = argv[i + 1];
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            out.push_back(atoi(s.substr(pos, comma - pos).c_str()));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return out;
    }
    return {5, 12, 7};
}

static void print_tokens(const std::vector<int>& tokens) {
    printf("[");
    for (size_t i = 0; i < tokens.size(); i++)
        printf("%s%d", i ? " " : "", tokens[i]);
    printf("]");
}

static int cmd_demo(int argc, char** argv) {
    int k = flag_int(argc, argv, "--k", 4);
    int branch = flag_int(argc, argv, "--branch", 0);
    int depth = flag_int(argc, argv, "--depth", 3);
    double agree = flag_double(argc, argv, "--agree", 0.8);
    int max_tokens = flag_int(argc, argv, "--tokens", 24);
    uint64_t seed = (uint64_t)flag_int(argc, argv, "--seed", 42);
    std::vector<int> prompt = flag_prompt(argc, argv);

    FakeModel target(seed);
    PerturbedModel draft(target, agree, seed + 1);

    printf("prompt ");
    print_tokens(prompt);
    if (branch > 0) {
        TreeDecoder dec(target, draft, branch, depth);
        Tree tree = dec.build(prompt);
        printf(", tree branch=%d depth=%d (%d draft tokens per round), draft agreement %.2f\n",
               branch, depth, tree.draft_tokens(), agree);
        Result r = dec.decode_tree_greedy(prompt, max_tokens);
        printf("generated ");
        print_tokens(r.tokens);
        printf("\n");
        printf("target forwards: %d (plain greedy would need %d)\n",
               r.stats.target_forwards, r.stats.tokens);
        printf("draft forwards: %d, proposed %d, accepted %d (%.0f%%)\n",
               r.stats.draft_forwards, r.stats.proposed, r.stats.accepted,
               r.stats.acceptance_rate() * 100);
        printf("tokens per target forward: %.2f, speedup at draft cost 0.1x: %.2fx\n",
               r.stats.tokens_per_forward(), r.stats.speedup());
        return 0;
    }

    SpecDecoder dec(target, draft, k);
    printf(", k=%d, draft agreement %.2f\n", k, agree);

    Result r = dec.decode_greedy(prompt, max_tokens);
    printf("generated ");
    print_tokens(r.tokens);
    printf("\n");
    printf("target forwards: %d (plain greedy would need %d)\n",
           r.stats.target_forwards, r.stats.tokens);
    printf("draft forwards: %d, proposed %d, accepted %d (%.0f%%)\n",
           r.stats.draft_forwards, r.stats.proposed, r.stats.accepted,
           r.stats.acceptance_rate() * 100);
    printf("tokens per target forward: %.2f, speedup at draft cost 0.1x: %.2fx\n",
           r.stats.tokens_per_forward(), r.stats.speedup());
    return 0;
}

static bool check(bool cond, const char* name, int& fails) {
    printf("%s %s\n", cond ? "ok  " : "FAIL", name);
    if (!cond) fails++;
    return cond;
}

static int cmd_verify() {
    int fails = 0;
    std::vector<std::vector<int>> prompts = {{5, 12, 7}, {1}, {9, 3, 3, 20, 44}};
    int ks[] = {0, 1, 2, 4, 8};
    double agrees[] = {0.0, 0.5, 1.0};

    // greedy speculative decoding must match plain greedy exactly
    for (auto& prompt : prompts) {
        for (int k : ks) {
            for (double agree : agrees) {
                FakeModel target(42);
                PerturbedModel draft(target, agree, 7);
                SpecDecoder dec(target, draft, k);
                Result r = dec.decode_greedy(prompt, 30);
                std::vector<int> plain = SpecDecoder::greedy_only(target, prompt, 30);
                char name[128];
                snprintf(name, sizeof(name), "greedy matches plain (k=%d agree=%.1f prompt %d)",
                         k, agree, prompt[0]);
                check(r.tokens == plain, name, fails);
            }
        }
    }

    // draft that agrees everywhere accepts everything: k+1 tokens per forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 1.0, 7);
        SpecDecoder dec(target, draft, 4);
        Result r = dec.decode_greedy({5, 12, 7}, 20);
        check(r.stats.accepted == r.stats.proposed, "agree 1.0 accepts all", fails);
        check(r.stats.target_forwards == 4, "agree 1.0 takes 4 forwards for 20 tokens", fails);
        check(r.stats.tokens_per_forward() == 5.0, "agree 1.0 gets 5 tokens per forward", fails);
    }

    // draft that never agrees accepts nothing: 1 token per forward
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.0, 7);
        SpecDecoder dec(target, draft, 4);
        Result r = dec.decode_greedy({5, 12, 7}, 20);
        check(r.stats.accepted == 0, "agree 0.0 accepts none", fails);
        check(r.stats.target_forwards == 20, "agree 0.0 takes 20 forwards for 20 tokens", fails);
        check(r.stats.tokens_per_forward() == 1.0, "agree 0.0 gets 1 token per forward", fails);
    }

    // sampled decoding with draft == target keeps the target distribution:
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
        printf("    sampled tv distance %.4f (4000 runs)\n", tv);
        check(tv < 0.06, "sampled first token matches target distribution", fails);
    }

    // greedy tree decoding must match plain greedy exactly
    for (auto& prompt : prompts) {
        int branches[] = {1, 2, 4};
        int depths[] = {1, 2, 3, 4};
        for (int b : branches) {
            for (int d : depths) {
                for (double agree : agrees) {
                    FakeModel target(42);
                    PerturbedModel draft(target, agree, 7);
                    TreeDecoder dec(target, draft, b, d);
                    Result r = dec.decode_tree_greedy(prompt, 30);
                    std::vector<int> plain = SpecDecoder::greedy_only(target, prompt, 30);
                    char name[128];
                    snprintf(name, sizeof(name), "greedy tree matches plain (b=%d d=%d agree=%.1f prompt %d)",
                             b, d, agree, prompt[0]);
                    check(r.tokens == plain, name, fails);
                }
            }
        }
    }

    // a tree catches the draft being almost right: at agree 0.0 the
    // target token is the draft's second choice, so branch 2 still
    // gets depth+1 tokens per forward where the chain gets one
    {
        FakeModel target(42);
        PerturbedModel draft(target, 0.0, 7);
        TreeDecoder tree_dec(target, draft, 2, 4);
        Result t = tree_dec.decode_tree_greedy({5, 12, 7}, 20);
        check(t.stats.tokens_per_forward() == 5.0, "agree 0.0 branch 2 gets 5 tokens per forward", fails);
        SpecDecoder chain_dec(target, draft, 4);
        Result c = chain_dec.decode_greedy({5, 12, 7}, 20);
        check(c.stats.tokens_per_forward() == 1.0, "agree 0.0 chain gets 1 token per forward", fails);
        check(t.tokens == c.tokens, "tree and chain agree on the tokens", fails);
    }

    printf(fails ? "verify: %d failures\n" : "verify: ok\n", fails);
    return fails ? 1 : 0;
}

static int cmd_bench(int argc, char** argv) {
    int max_tokens = flag_int(argc, argv, "--tokens", 200);
    uint64_t seed = (uint64_t)flag_int(argc, argv, "--seed", 42);
    bool tree = false;
    for (int i = 0; i < argc; i++)
        if (strcmp(argv[i], "--tree") == 0) tree = true;
    double agree = flag_double(argc, argv, "--agree", 0.8);

    if (tree) {
        int shapes[][2] = {{1, 4}, {2, 2}, {2, 3}, {2, 4}, {4, 2}, {4, 3}};
        printf("tree speculation, agree %.2f, %d tokens\n", agree, max_tokens);
        printf("%6s %5s %6s %8s %10s %8s\n", "branch", "depth", "nodes", "accept%", "tok/fwd", "speedup");
        for (auto& shape : shapes) {
            int b = shape[0], d = shape[1];
            FakeModel target(seed);
            PerturbedModel draft(target, agree, seed + 1);
            TreeDecoder dec(target, draft, b, d);
            Tree built = dec.build({5, 12, 7});
            Result r = dec.decode_tree_greedy({5, 12, 7}, max_tokens);
            printf("%6d %5d %6d %7.0f%% %10.2f %8.2fx\n", b, d, built.draft_tokens(),
                   r.stats.acceptance_rate() * 100,
                   r.stats.tokens_per_forward(), r.stats.speedup());
        }
        printf("nodes is draft tokens per round, speedup assumes one draft forward costs 0.1 of a target forward.\n");
        return 0;
    }

    int ks[] = {0, 1, 2, 4, 8, 16};
    double agrees[] = {0.5, 0.8, 0.95};

    printf("%4s %6s %8s %10s %8s\n", "k", "agree", "accept%", "tok/fwd", "speedup");
    for (double agree : agrees) {
        for (int k : ks) {
            FakeModel target(seed);
            PerturbedModel draft(target, agree, seed + 1);
            SpecDecoder dec(target, draft, k);
            Result r = dec.decode_greedy({5, 12, 7}, max_tokens);
            printf("%4d %6.2f %7.0f%% %10.2f %8.2fx\n", k, agree,
                   r.stats.acceptance_rate() * 100,
                   r.stats.tokens_per_forward(), r.stats.speedup());
        }
        printf("\n");
    }
    printf("speedup assumes one draft forward costs 0.1 of a target forward.\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    if (strcmp(argv[1], "demo") == 0) return cmd_demo(argc, argv);
    if (strcmp(argv[1], "verify") == 0) return cmd_verify();
    if (strcmp(argv[1], "bench") == 0) return cmd_bench(argc, argv);
    usage();
    return 1;
}
