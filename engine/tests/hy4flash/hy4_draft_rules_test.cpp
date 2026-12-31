// The host rules of Hy4 speculative decoding (hy4_draft_rules.h). No GPU, no model.
// Sampled: every outcome of one step (which tokens are drafted, which tests succeed) is enumerated with its probability, with the adaptive cut on. The tokens
// that come out must have exactly the target's probabilities, at every depth. The rules used before are kept here to show that this test tells them apart.
// Greedy: the tree and the cut must be the same as before, bit for bit.
#include <array>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>

#include "hy4_draft_rules.h"

using namespace hy4;

static int failed;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failed; } } while (0)

struct Tree {
    int M = 1;
    int32_t tok[8] = {};
    int8_t parent[8] = {-1};
    uint8_t depth[8] = {};
};

struct Drafted {
    Tree tree;
    float conf[8] = {1.0f}, reach[8] = {1.0f};
    std::vector<SparseDist> qdist{SparseDist{}};
};

using Draw = std::function<int32_t(const SparseDist&)>;

// ---- the rules before the fix, copied from hy4_dfly2.hip.h and hy4_spec.hip.h ----
namespace before {

struct Children {  // what the drafter knows about one node: greedy uses the two best tokens, sampling the distribution
    float cf = 0, s1 = 0, s2 = 0;
    int32_t id1 = 0, id2 = -1;
    SparseDist q1;
};

void grow(Drafted& out, int K, int max_nodes, float early_cut, bool enable_tree, bool sampled, const std::function<Children(const Tree&, int)>& look, const Draw& draw) {
    struct Cand {
        int parent;
        int depth;
        int32_t tok;
        float conf;
        float reach;
        SparseDist qdist;
    };
    Tree& tree = out.tree;
    float *node_conf = out.conf, *node_reach = out.reach;
    std::vector<Cand> frontier;
    auto expand = [&](int u) {
        const int d_next = (int)tree.depth[u] + 1;
        if (d_next > K) return;
        const Children k = look(tree, u);
        const float cf = k.cf;
        const double p_acc = std::clamp((double)cf, 0.02, 0.995);
        const float r_u = node_reach[u];
        if (!sampled) {
            const int32_t id1 = k.id1, id2 = k.id2;
            const float s1 = k.s1, s2 = k.s2;
            const float r1 = (float)(r_u * p_acc);
            frontier.push_back({u, d_next, id1, cf, r1, {}});
            if (enable_tree && id2 >= 0 && id2 != id1) {
                const double gap = std::max(0.0, (double)(s1 - s2));
                const double ratio2 = std::exp(-gap);  // q2 / q1
                const double p2 = std::min(1.0 - p_acc, p_acc * ratio2 * 0.85);
                if (p2 > 0.05) {
                    frontier.push_back({u, d_next, id2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), {}});
                }
            }
        } else {
            const SparseDist& q1 = k.q1;
            if (q1.empty()) return;
            const int32_t y1 = draw(q1);
            const float r1 = (float)(r_u * p_acc);
            frontier.push_back({u, d_next, y1, cf, r1, q1});
            if (enable_tree && q1.size() >= 2) {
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
                        frontier.push_back({u, d_next, y2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), std::move(q2)});
                    }
                }
            }
        }
    };
    expand(0);
    while (tree.M < max_nodes && !frontier.empty()) {
        int best_i = 0;
        for (int i = 1; i < (int)frontier.size(); ++i)
            if (frontier[i].reach > frontier[best_i].reach) best_i = i;
        if (early_cut > 0.f && tree.M > 1 && frontier[best_i].reach < early_cut) break;
        Cand chosen = std::move(frontier[best_i]);
        frontier.erase(frontier.begin() + best_i);
        const int idx = tree.M++;
        tree.tok[idx] = chosen.tok;
        tree.parent[idx] = (int8_t)chosen.parent;
        tree.depth[idx] = (uint8_t)chosen.depth;
        node_conf[idx] = chosen.conf;
        node_reach[idx] = chosen.reach;
        out.qdist.push_back(std::move(chosen.qdist));
        if (tree.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut)) expand(idx);
    }
}

int choose_m(const Tree& tr, const float* node_reach, double tpl, const double* tver) {
    int best_m = 1;
    double bt = 1.0 / tpl, E = 0.0;
    for (int m = 2; m <= tr.M; ++m) {
        E += (double)node_reach[m - 1];
        const double thr = (1.0 + E) / tver[m];
        if (thr > bt) { bt = thr; best_m = m; }
    }
    return best_m;
}

}  // namespace before

// ---- sampled ----
// Runs a step once per outcome. branch(w) returns every index with w > 0 in turn.
class Outcomes {
    struct Fork { std::vector<double> w; size_t at; };
    std::vector<Fork> forks;
    size_t depth = 0;

public:
    double prob = 1.0;
    int branch(std::vector<double> w) {
        if (depth == forks.size()) {
            size_t i = 0;
            while (w[i] <= 0.0) ++i;
            forks.push_back({std::move(w), i});
        }
        const Fork& f = forks[depth++];
        prob *= f.w[f.at];
        return (int)f.at;
    }
    bool next() {
        depth = 0;
        prob = 1.0;
        while (!forks.empty()) {
            Fork& f = forks.back();
            do ++f.at; while (f.at < f.w.size() && f.w[f.at] <= 0.0);
            if (f.at < f.w.size()) return true;
            forks.pop_back();
        }
        return false;
    }
};

constexpr int V = 3;
struct World {  // the target p, the drafter's q and its confidence after every sequence of at most K tokens
    int K = 2, max_nodes = 3;
    std::vector<SparseDist> p, q;
    std::vector<float> conf;
    double cost[9] = {};  // cost[1]: a plain step, cost[m]: a verify step of m rows
    float early_cut = 0.f, cut = -1.f;
    double fade = 0.5;
    static size_t after(size_t ctx, int tok) { return ctx * V + 1 + (size_t)tok; }
    size_t contexts() const { size_t n = 1, w = 1; for (int d = 0; d < K; ++d) n += w *= V; return n; }
    size_t sequences() const { size_t n = V; for (int d = 0; d < K; ++d) n *= V; return n; }
};

enum class Rule { engine, before, cap_only, by_conf };
struct Seen { long plain = 0, cut = 0, full = 0, branched = 0; };

// The probability of every sequence of K + 1 tokens when its first tokens come from one step and the rest from the target.
static std::vector<double> law_of(const World& w, Rule rule, Seen* seen = nullptr) {
    std::vector<double> law(w.sequences(), 0.0);
    auto cost = [&](int m) { return w.cost[m]; };
    std::function<void(size_t, int, size_t, double)> finish = [&](size_t ctx, int len, size_t seq, double prob) {
        if (len == w.K + 1) { law[seq] += prob; return; }
        for (const auto& kv : w.p[ctx]) finish(World::after(ctx, kv.first), len + 1, seq * V + (size_t)kv.first, prob * kv.second);
    };
    Outcomes o;
    do {
        Drafted d;
        Tree& tree = d.tree;
        size_t ctx[8] = {};
        const Draw draw = [&](const SparseDist& q) {
            std::vector<double> pr;
            for (const auto& kv : q) pr.push_back(kv.second);
            return q[(size_t)o.branch(pr)].first;
        };
        auto context = [&](const Tree& t, int u) { return u == 0 ? (size_t)0 : ctx[u] = World::after(ctx[t.parent[u]], t.tok[u]); };
        int T = 0;
        if (rule == Rule::before) {
            before::grow(d, w.K, w.max_nodes, w.early_cut, true, true, [&](const Tree& t, int u) {
                const size_t at = context(t, u);
                before::Children k;
                k.cf = w.conf[at];
                k.q1 = w.q[at];
                return k;
            }, draw);
            T = before::choose_m(tree, d.reach, w.cost[1], w.cost);
        } else {
            auto expand = [&](int u, std::vector<DraftCand>& frontier) {
                const int depth = (int)tree.depth[u] + 1;
                if (depth > w.K) return;
                const size_t at = context(tree, u);
                push_sampled(frontier, u, depth, w.q[at], w.conf[at], std::clamp((double)w.conf[at], 0.02, 0.995), d.reach[u], true, draw);
            };
            auto keep = [&](int M, double E, double reach) { return rule != Rule::engine || keep_next(M, w.max_nodes, E, reach, w.fade, cost); };
            grow_tree(tree, w.K, w.max_nodes, w.early_cut, d.conf, d.reach, &d.qdist, expand, keep);
            T = rule == Rule::engine ? tree.M : rule == Rule::by_conf ? cut_by_conf(tree.M, d.conf, w.cut) : cut_tree(tree.M, d.reach, cost);
        }
        if (seen) {
            ++(T == 1 ? seen->plain : T < w.max_nodes ? seen->cut : seen->full);
            for (int i = 1; i < T; ++i)
                if (tree.parent[i] != i - 1) { ++seen->branched; break; }
        }
        // the check of the step, as Spec::run walks it
        size_t at = 0, seq = 0;
        for (int u = 0, len = 0;; ++len) {
            SparseDist p = w.p[at];
            const int hit = check_children(tree, u, T, d.qdist, p, [&](double py, double qy) {
                const double a = std::min(1.0, py / qy);
                return o.branch({a, 1.0 - a}) == 0;
            });
            if (hit < 0) {
                for (const auto& kv : p) finish(World::after(at, kv.first), len + 1, seq * V + (size_t)kv.first, o.prob * kv.second);
                break;
            }
            at = World::after(at, tree.tok[hit]);
            seq = seq * V + (size_t)tree.tok[hit];
            u = hit;
        }
    } while (o.next());
    return law;
}

static std::vector<double> target_law(const World& w) {
    std::vector<double> law(w.sequences(), 0.0);
    for (size_t s = 0; s < law.size(); ++s) {
        double prob = 1.0;
        size_t ctx = 0, div = law.size() / V;
        for (int d = 0; d <= w.K; ++d, div /= V) {
            const int t = (int)(s / div % V);
            prob *= dist_prob_of(w.p[ctx], t);
            ctx = World::after(ctx, t);
        }
        law[s] = prob;
    }
    return law;
}

static double distance(const std::vector<double>& a, const std::vector<double>& b) {  // total variation
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) d += std::fabs(a[i] - b[i]);
    return d / 2;
}

static void first_token(const World& w, const std::vector<double>& law, double (&out)[V]) {
    const size_t per = law.size() / V;
    for (int t = 0; t < V; ++t) {
        out[t] = 0.0;
        for (size_t i = 0; i < per; ++i) out[t] += law[(size_t)t * per + i];
    }
    (void)w;
}

static SparseDist dist(double a, double b, double c) { return {{0, a}, {1, b}, {2, c}}; }

// p = (.9, .07, .03), q = (.8, .12, .08), a doubtful drafter and next to nothing to gain below the first level
static World example() {
    World w;
    w.p.assign(w.contexts(), dist(0.9, 0.07, 0.03));
    w.q.assign(w.contexts(), dist(0.8, 0.12, 0.08));
    w.conf.assign(w.contexts(), 0.02f);
    w.conf[0] = 0.3f;
    w.cost[1] = 1.0; w.cost[2] = 1.35; w.cost[3] = 1.53;
    return w;
}

static void known_cases() {
    World w = example();
    const auto target = target_law(w);
    double got[V];
    first_token(w, law_of(w, Rule::cap_only), got);
    std::printf("y1 first, cut afterwards:        %.4f %.4f %.4f instead of 0.9 0.07 0.03\n", got[0], got[1], got[2]);
    CHECK(std::fabs(got[0] - 0.82) < 1e-6 && std::fabs(got[1] - 0.126) < 1e-6 && std::fabs(got[2] - 0.054) < 1e-6);
    CHECK(distance(law_of(w, Rule::engine), target) < 1e-12);

    // the same tokens with nothing cut: the wrong order alone
    w.cost[2] = w.cost[3] = 1.0;
    first_token(w, law_of(w, Rule::before), got);
    std::printf("rules before, nothing cut:       %.4f %.4f %.4f\n", got[0], got[1], got[2]);
    CHECK(std::fabs(got[0] - 0.9) > 0.05);
    CHECK(distance(law_of(w, Rule::engine), target) < 1e-12);
}

static World random_world(std::mt19937_64& rng, int K, int max_nodes) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    World w;
    w.K = K;
    w.max_nodes = max_nodes;
    auto random_dist = [&] {
        double x[V], z = 0;
        const double sharp = 1.0 + 4.0 * u(rng);
        for (double& v : x) z += v = std::pow(u(rng), sharp) + 1e-3;
        SparseDist d = dist(x[0] / z, x[1] / z, x[2] / z);
        std::sort(d.begin(), d.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (u(rng) < 0.1) { d.pop_back(); const double s = d[0].second + d[1].second; for (auto& kv : d) kv.second /= s; }  // top_k, top_p and min_p shorten it
        return d;
    };
    for (size_t i = 0; i < w.contexts(); ++i) {
        w.p.push_back(random_dist());
        w.q.push_back(u(rng) < 0.3 ? w.p.back() : random_dist());
        w.conf.push_back((float)u(rng));
    }
    w.cost[1] = 1.0;
    double c = 1.0 + 0.4 * u(rng);
    for (int m = 2; m <= max_nodes; ++m) w.cost[m] = c += 0.4 * u(rng);
    if (u(rng) < 0.3) std::swap(w.cost[2], w.cost[3]);  // measured times are not always in order
    if (u(rng) < 0.5) w.early_cut = 0.04f;
    w.fade = u(rng);
    w.cut = (float)u(rng) * 0.6f;
    return w;
}

static void random_cases() {
    std::mt19937_64 rng(20261221);
    struct { const char* name; Rule rule; double sum = 0, worst = 0; } r[] = {
        {"engine", Rule::engine}, {"--spec-cut", Rule::by_conf}, {"before", Rule::before}, {"y1 first, cut afterwards", Rule::cap_only}};
    Seen seen;
    int n = 0;
    for (const auto& [K, nodes, cases] : {std::array<int, 3>{2, 3, 500}, {3, 4, 200}, {2, 5, 60}, {4, 5, 20}})
        for (int i = 0; i < cases; ++i, ++n) {
            const World w = random_world(rng, K, nodes);
            const auto target = target_law(w);
            for (auto& x : r) {
                const auto law = law_of(w, x.rule, x.rule == Rule::engine ? &seen : nullptr);
                double all = 0;
                for (double v : law) all += v;
                CHECK(std::fabs(all - 1.0) < 1e-9);
                const double tv = distance(law, target);
                x.sum += tv;
                x.worst = std::max(x.worst, tv);
            }
        }
    for (const auto& x : r) std::printf("%-26s %d random cases: distance from the target mean %.2e, max %.2e\n", x.name, n, x.sum / n, x.worst);
    CHECK(r[0].worst < 1e-12);
    CHECK(r[1].worst < 1e-12);
    CHECK(r[2].worst > 0.1);  // the test can see both faults
    CHECK(r[3].worst > 0.05);
    std::printf("engine outcomes: %ld plain steps, %ld cut trees, %ld full trees, %ld with a second child\n", seen.plain, seen.cut, seen.full, seen.branched);
    CHECK(seen.plain > 0 && seen.cut > 0 && seen.full > 0 && seen.branched > 0);
}

// ---- greedy ----
static void greedy_is_unchanged() {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    long branched = 0, cut = 0;
    for (int n = 0; n < 20000; ++n) {
        const int K = 1 + (int)(rng() % 7), max_nodes = std::min(K + 1, 8);
        const float early_cut = rng() % 2 ? 0.04f : 0.f;
        const bool enable_tree = rng() % 8 != 0;
        const uint64_t seed = rng();
        // the drafter's answer depends on the slot and the token before it only
        auto look = [&](const Tree& t, int node) {
            std::mt19937_64 g(seed ^ ((uint64_t)t.depth[node] << 32) ^ (uint64_t)(uint32_t)t.tok[node]);
            before::Children k;
            k.cf = std::sqrt(u(g));
            k.id1 = (int32_t)(g() % 50);
            k.id2 = (int32_t)(g() % 51) - 1;
            k.s1 = 10.f * u(g);
            k.s2 = k.s1 - (g() % 4 ? 3.f * u(g) : 0.f);
            return k;
        };
        Drafted a, b;
        before::grow(a, K, max_nodes, early_cut, enable_tree, false, look, {});
        auto expand = [&](int node, std::vector<DraftCand>& frontier) {
            const int depth = (int)b.tree.depth[node] + 1;
            if (depth > K) return;
            const auto k = look(b.tree, node);
            push_greedy(frontier, node, depth, k.id1, k.s1, k.id2, k.s2, k.cf, std::clamp((double)k.cf, 0.02, 0.995), b.reach[node], enable_tree);
        };
        grow_tree(b.tree, K, max_nodes, early_cut, b.conf, b.reach, &b.qdist, expand, [](int, double, double) { return true; });
        CHECK(std::memcmp(&a.tree, &b.tree, sizeof(Tree)) == 0);
        CHECK(std::memcmp(a.conf, b.conf, sizeof a.conf) == 0 && std::memcmp(a.reach, b.reach, sizeof a.reach) == 0);
        double cost[9] = {0, 1.0};
        for (int m = 2; m <= 8; ++m) cost[m] = 1.0 + 0.45 * (m - 1) * (0.7 + 0.6 * u(rng));
        const int T = before::choose_m(a.tree, a.reach, cost[1], cost);
        CHECK(T == cut_tree(b.tree.M, b.reach, [&](int m) { return cost[m]; }));
        cut += T < b.tree.M;
        for (int i = 1; i < b.tree.M; ++i)
            if (b.tree.parent[i] != i - 1) { ++branched; break; }
    }
    std::printf("greedy: 20000 trees and cuts as before (%ld branched, %ld cut)\n", branched, cut);
    CHECK(branched > 1000 && cut > 1000);
}

int main() {
    known_cases();
    random_cases();
    greedy_is_unchanged();
    if (failed) return 1;
    std::puts("hy4_draft_rules_test: ok");
    return 0;
}
