// hy4_draft_rules.h - how the drafted tree grows, how many of its nodes are verified, and how a sampled step is checked. Host rules without GPU types:
// tests/hy4flash/hy4_draft_rules_test.cpp runs this code over every possible outcome of small examples.
//
// Sampled decoding must return tokens with exactly the target's probabilities. check_children does that when each child it tests was drawn from the q it is
// tested with, given everything that led to the test. So a drafted token may never take part in the decision to test that same token:
//   - y2 is drawn from q without y1, so it may only be tested after y1. Its reach is at most y1's and y1 wins a tie: y1 always enters the tree first.
//   - the tree is cut while it grows. keep_next knows the reach of the next node, which its drafted token does not change; it never sees what follows it.
//     cut_tree looks back at the finished tree, whose reaches depend on the tokens it cuts. That is harmless only where the output is the argmax anyway.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace hy4 {

using SparseDist = std::vector<std::pair<int32_t, double>>;

inline double dist_prob_of(const SparseDist& dist, int32_t tok) {
    for (const auto& kv : dist)
        if (kv.first == tok) return kv.second;
    return 0.0;
}

struct DraftCand {
    int parent;
    int depth;
    int32_t tok;
    float conf;
    float reach;
    SparseDist qdist;
};

// The children of node u in greedy decoding: the drafter's best token id1 and, when it is likely enough, the second best id2 (scores s1 >= s2; id2 < 0: none).
inline void push_greedy(std::vector<DraftCand>& frontier, int u, int depth, int32_t id1, float s1, int32_t id2, float s2, float cf, double p_acc, float r_u, bool enable_tree) {
    const float r1 = (float)(r_u * p_acc);
    frontier.push_back({u, depth, id1, cf, r1, {}});
    if (enable_tree && id2 >= 0 && id2 != id1) {
        const double gap = std::max(0.0, (double)(s1 - s2));
        const double ratio2 = std::exp(-gap);  // q2 / q1
        const double p2 = std::min(1.0 - p_acc, p_acc * ratio2 * 0.85);
        if (p2 > 0.05) {
            frontier.push_back({u, depth, id2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), {}});
        }
    }
}

// The children of node u in sampled decoding: y1 drawn from q1 and, when enough of q1 is left, y2 drawn from q1 \ {y1}. draw(dist) returns a token of dist.
template <class Draw>
void push_sampled(std::vector<DraftCand>& frontier, int u, int depth, const SparseDist& q1, float cf, double p_acc, float r_u, bool enable_tree, Draw&& draw) {
    if (q1.empty()) return;
    const int32_t y1 = draw(q1);
    const float r1 = (float)(r_u * p_acc);
    frontier.push_back({u, depth, y1, cf, r1, q1});
    if (enable_tree && q1.size() >= 2) {
        // Second sibling drawn without replacement from q1 \ {y1} (SpecInfer exact tree residual)
        SparseDist q2;
        double z2 = 0.0;
        for (const auto& kv : q1)
            if (kv.first != y1) z2 += kv.second;
        if (z2 > 0.08) {
            q2.reserve(q1.size() - 1);
            for (const auto& kv : q1)
                if (kv.first != y1) q2.push_back({kv.first, kv.second / z2});
            const int32_t y2 = draw(q2);
            const double p2 = std::min(1.0 - p_acc, z2 * 0.75);
            if (p2 > 0.05) {
                frontier.push_back({u, depth, y2, (float)std::clamp(p2, 0.01, 0.95), std::min((float)(r_u * p2), r1), std::move(q2)});
            }
        }
    }
}

// Grows the tree from its root: the candidate with the highest reach next (the earlier one on a tie), up to max_nodes. expand(u, frontier) pushes the children
// of node u; keep(M, E, reach) is asked before each node (M nodes with E expected drafts so far, reach of the next) and false ends the growth. Returns true
// when early_cut ended it.
template <class Tree, class Expand, class Keep>
bool grow_tree(Tree& tree, int K, int max_nodes, float early_cut, float* node_conf, float* node_reach, std::vector<SparseDist>* node_qdist, Expand&& expand, Keep&& keep) {
    std::vector<DraftCand> frontier;
    double E = 0.0;
    // Expand root 0 first
    expand(0, frontier);
    while (tree.M < max_nodes && !frontier.empty()) {
        // Pick frontier node with maximum reach probability (preserves topological order since reach[child] <= reach[parent])
        int best_i = 0;
        for (int i = 1; i < (int)frontier.size(); ++i)
            if (frontier[i].reach > frontier[best_i].reach) best_i = i;
        if (early_cut > 0.f && tree.M > 1 && frontier[best_i].reach < early_cut) return true;
        if (!keep(tree.M, E, (double)frontier[best_i].reach)) return false;
        DraftCand chosen = std::move(frontier[best_i]);
        frontier.erase(frontier.begin() + best_i);
        const int idx = tree.M++;
        tree.tok[idx] = chosen.tok;
        tree.parent[idx] = (int8_t)chosen.parent;
        tree.depth[idx] = (uint8_t)chosen.depth;
        node_conf[idx] = chosen.conf;
        node_reach[idx] = chosen.reach;
        E += (double)chosen.reach;
        if (node_qdist) node_qdist->push_back(std::move(chosen.qdist));
        // Expand newly added node only if we still have room in the tree and its children could beat early_cut
        if (tree.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut)) {
            expand(idx, frontier);
        }
    }
    return false;
}

// Greedy decoding: how many nodes of the finished tree to verify (1 = a plain step). The best expected tokens per ms; cost(1) is a plain step, cost(m) a verify step of m rows.
template <class Cost>
int cut_tree(int M, const float* node_reach, Cost&& cost) {
    int best_m = 1;
    double bt = 1.0 / cost(1), E = 0.0;
    for (int m = 2; m <= M; ++m) {
        E += (double)node_reach[m - 1];
        const double thr = (1.0 + E) / cost(m);
        if (thr > bt) { bt = thr; best_m = m; }
    }
    return best_m;
}

// --spec-cut: the leading nodes whose confidence is above cut. A node's confidence does not depend on its own token, so this may be asked after the drafting.
inline int cut_by_conf(int M, const float* node_conf, float cut) {
    int m = 1;
    while (m < M && node_conf[m] > cut) ++m;
    return m;
}

// Sampled decoding: does a tree of M nodes with E expected drafts take the next node, of the given reach? Yes when some larger tree is expected to give more
// tokens per ms. The nodes after the next one are not known and must not be asked for, so each is expected to reach `fade` times the one before it.
template <class Cost>
bool keep_next(int M, int max_nodes, double E, double reach, double fade, Cost&& cost) {
    const double now = (1.0 + E) / cost(M);
    for (int m = M + 1; m <= max_nodes; ++m) {
        E += reach;
        if ((1.0 + E) / cost(m) > now) return true;
        reach *= fade;
    }
    return false;
}

// Sampled decoding: tests the children of node u among the first T nodes in index order and returns the accepted one, or -1. p is the target's distribution
// after u; on -1 it holds the rest the next token is drawn from. accept(py, qy) is true with probability min(1, py / qy).
template <class Tree, class Accept>
int check_children(const Tree& tree, int u, int T, const std::vector<SparseDist>& node_qdist, SparseDist& p, Accept&& accept) {
    const SparseDist target = p;
    for (int c = u + 1; c < T; ++c) {
        if (tree.parent[c] != u) continue;
        const int32_t y_tok = tree.tok[c];
        const SparseDist& q_c = node_qdist[(size_t)c];
        const double py = dist_prob_of(p, y_tok);
        const double qy = dist_prob_of(q_c, y_tok);
        if (qy > 0.0 && accept(py, qy)) return c;
        double z = 0.0;
        for (auto& kv : p) {
            const double diff = kv.second - dist_prob_of(q_c, kv.first);
            kv.second = diff > 0.0 ? diff : 0.0;
            z += kv.second;
        }
        if (z > 1e-15) {
            for (auto& kv : p) kv.second /= z;
        } else {
            p = target;
        }
    }
    return -1;
}

}  // namespace hy4
