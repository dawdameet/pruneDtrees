#include "split_finder.h"
#include <cmath>
#include <algorithm>

double compute_gini_gain(int n0, int n1, int N0, int N1) {
    int N = N0 + N1;
    int n_L = n0 + n1;
    int n_R = N - n_L;

    if (n_L == 0 || n_R == 0 || N == 0) return 0.0;

    int m0 = N0 - n0;
    int m1 = N1 - n1;

    // Gini = 1 - (n0/N)^2 - (n1/N)^2 = 2 * n0 * n1 / N^2
    double gini_parent = 2.0 * static_cast<double>(N0) * static_cast<double>(N1) / (static_cast<double>(N) * N);
    double gini_left   = 2.0 * static_cast<double>(n0) * static_cast<double>(n1) / (static_cast<double>(n_L) * n_L);
    double gini_right  = 2.0 * static_cast<double>(m0) * static_cast<double>(m1) / (static_cast<double>(n_R) * n_R);

    double gain = gini_parent - (static_cast<double>(n_L) / N) * gini_left - (static_cast<double>(n_R) / N) * gini_right;
    return (gain > 0.0) ? gain : 0.0;
}

std::pair<int, int> solve_alg3(int N0, int N1, int n0_o, int n1_o, int delta_0, int delta_1) {
    if (N0 <= 0 || N1 <= 0) return {0, 0};

    int best_dn0 = 0;
    int best_dn1 = 0;
    double min_diff = std::abs(static_cast<double>(n0_o) / N0 - static_cast<double>(n1_o) / N1);

    for (int dn0 = 0; dn0 <= delta_0; ++dn0) {
        double target = static_cast<double>(N1) * (n0_o + dn0) / N0;
        int ceil_val = static_cast<int>(std::ceil(target)) - n1_o;
        int floor_val = static_cast<int>(std::floor(target)) - n1_o;

        int candidates[2] = {ceil_val, floor_val};
        for (int dn1_prime : candidates) {
            int dn1 = std::max(0, std::min(delta_1, dn1_prime));
            double diff = std::abs(static_cast<double>(n0_o + dn0) / N0 - static_cast<double>(n1_o + dn1) / N1);
            if (diff < min_diff - 1e-14) {
                min_diff = diff;
                best_dn0 = dn0;
                best_dn1 = dn1;
            }
        }
    }
    return {best_dn0, best_dn1};
}

bool is_split_better(const SplitCandidate& a, const SplitCandidate& b) {
    if (a.robust_score > b.robust_score + 1e-12) return true;
    if (b.robust_score > a.robust_score + 1e-12) return false;
    // Tie on robust score: prefer lower feature index
    if (a.feature_idx < b.feature_idx) return true;
    if (a.feature_idx > b.feature_idx) return false;
    // Tie on feature index: prefer lower threshold
    if (a.threshold < b.threshold - 1e-12) return true;
    if (a.threshold > b.threshold + 1e-12) return false;
    return false;
}

bool is_clean_better(const SplitCandidate& a, const SplitCandidate& b) {
    if (a.clean_score > b.clean_score + 1e-12) return true;
    if (b.clean_score > a.clean_score + 1e-12) return false;
    // Tie on clean score: preserve exact tie-breaking order
    if (a.feature_idx < b.feature_idx) return true;
    if (a.feature_idx > b.feature_idx) return false;
    if (a.threshold < b.threshold - 1e-12) return true;
    if (a.threshold > b.threshold + 1e-12) return false;
    return false;
}
