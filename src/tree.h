#pragma once

#include "model.h"
#include "spec.h"

#include <vector>

namespace draft {

// one node in the draft tree, root is nodes[0] with token -1
struct TreeNode {
    int token = -1;
    int parent = -1;
    std::vector<int> children;
};

struct Tree {
    std::vector<TreeNode> nodes;
    int draft_forwards = 0; // one per expanded node

    int draft_tokens() const { return (int)nodes.size() - 1; }
};

// tree speculation: the draft branches instead of guessing one chain,
// the target verifies every node in one parallel pass and the longest
// accepted path is kept, plus one bonus token from the target
struct TreeDecoder {
    const Model& target;
    const Model& draft;
    int branch; // children per node
    int depth;  // levels of draft tokens
    int max_nodes = 1024; // cap so a wild branch/depth cant hang the run

    TreeDecoder(const Model& target, const Model& draft, int branch, int depth);

    // build the draft tree at this context, breadth first
    Tree build(const std::vector<int>& ctx) const;

    // greedy: output is exactly what greedy target decoding gives
    Result decode_tree_greedy(const std::vector<int>& prompt, int max_tokens);
};

} // namespace draft
