#include "tree.h"

namespace draft {

TreeDecoder::TreeDecoder(const Model& target_, const Model& draft_,
                         int branch_, int depth_)
    : target(target_), draft(draft_), branch(branch_), depth(depth_) {}

// prefix for a node: the context plus the tokens on the path from
// the root down to it, root contributes nothing
static std::vector<int> node_prefix(const Tree& tree, const std::vector<int>& ctx,
                                    int idx) {
    std::vector<int> path;
    for (int n = idx; n != 0; n = tree.nodes[n].parent)
        path.push_back(tree.nodes[n].token);
    std::vector<int> prefix = ctx;
    for (int i = (int)path.size() - 1; i >= 0; i--) prefix.push_back(path[i]);
    return prefix;
}

Tree TreeDecoder::build(const std::vector<int>& ctx) const {
    Tree tree;
    tree.nodes.push_back(TreeNode()); // root
    std::vector<int> frontier = {0};
    for (int d = 1; d <= depth; d++) {
        if ((int)tree.nodes.size() >= max_nodes) break;
        std::vector<int> next;
        for (int idx : frontier) {
            if ((int)tree.nodes.size() >= max_nodes) break;
            std::vector<int> prefix = node_prefix(tree, ctx, idx);
            std::vector<int> top = draft.topk(prefix, branch);
            tree.draft_forwards++;
            for (int t : top) {
                if ((int)tree.nodes.size() >= max_nodes) break;
                TreeNode node;
                node.token = t;
                node.parent = idx;
                tree.nodes.push_back(node);
                int child = (int)tree.nodes.size() - 1;
                tree.nodes[idx].children.push_back(child);
                // no point drafting past eos, the walk stops there anyway
                if (t != kEos) next.push_back(child);
            }
        }
        frontier = next;
        if (frontier.empty()) break;
    }
    return tree;
}

Result TreeDecoder::decode_tree_greedy(const std::vector<int>& prompt,
                                       int max_tokens) {
    std::vector<int> ctx = prompt;
    std::vector<int> out;
    Stats stats;

    while ((int)out.size() < max_tokens) {
        Tree tree = build(ctx);
        stats.draft_forwards += tree.draft_forwards;
        stats.proposed += tree.draft_tokens();

        // one target forward verifies the whole tree, positions are
        // counted one by one as the walk calls greedy down the path
        stats.target_forwards++;
        bool done = false;
        int node = 0;
        while (true) {
            stats.target_positions++;
            int t = target.greedy(ctx);
            int next = -1;
            for (int c : tree.nodes[node].children)
                if (tree.nodes[c].token == t) {
                    next = c;
                    break;
                }
            if (next == -1) {
                // no child matches, this token is the bonus
                if (t == kEos) {
                    done = true;
                } else {
                    ctx.push_back(t);
                    out.push_back(t);
                }
                break;
            }
            if (t == kEos) {
                done = true;
                break;
            }
            stats.accepted++;
            ctx.push_back(t);
            out.push_back(t);
            node = next;
            if ((int)out.size() >= max_tokens) break;
        }
        if ((int)out.size() >= max_tokens) {
            out.resize(max_tokens);
            break;
        }
        if (done) break;
    }

    stats.tokens = (int)out.size();
    return {out, stats};
}

} // namespace draft
