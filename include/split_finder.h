#pragma once

#include <vector>
#include <cstdint>
#include <utility>

struct SplitCandidate {
    int feature_idx = -1;
    double threshold = 0.0;
    double clean_score = 0.0;
    double robust_score = 0.0;
    int n0_left = 0;
    int n1_left = 0;
};

struct SearchStats {
    uint64_t total_candidates = 0;
    uint64_t inner_solves_called = 0;
    uint64_t inner_solves_pruned = 0;
    uint64_t clamp_fired_count = 0;         // How often score_alg3 > clean_score + 1e-12
    double max_clamp_diff = 0.0;           // max(score_alg3 - clean_score)
    double time_ms = 0.0;

    void reset() {
        total_candidates = 0;
        inner_solves_called = 0;
        inner_solves_pruned = 0;
        clamp_fired_count = 0;
        max_clamp_diff = 0.0;
        time_ms = 0.0;
    }
};

// Gini gain calculation for binary classification
double compute_gini_gain(int n0, int n1, int N0, int N1);

// Algorithm 3 inner solve from Chen et al. (ICML 2019)
// Returns (delta_n0*, delta_n1*) to add to left node
std::pair<int, int> solve_alg3(int N0, int N1, int n0_o, int n1_o, int delta_0, int delta_1);

// Deterministic comparator for split candidates (maximizing robust score, then minimizing feature, then minimizing threshold)
bool is_split_better(const SplitCandidate& a, const SplitCandidate& b);
bool is_clean_better(const SplitCandidate& a, const SplitCandidate& b);
