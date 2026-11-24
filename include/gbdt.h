#pragma once

#include "dataset.h"
#include <vector>
#include <string>
#include <cstdint>

struct GBDTNode {
    int id = -1;
    bool is_leaf = false;
    int feature_idx = -1;
    double threshold = 0.0;
    int left_child = -1;
    int right_child = -1;
    double leaf_weight = 0.0; // w* in XGBoost
    int n_samples = 0;
};

struct RegressionTree {
    std::vector<GBDTNode> nodes;
    int root_id = 0;

    double predict(const std::vector<double>& x) const;
    bool is_identical(const RegressionTree& other, double tol = 1e-7) const;
};

struct GBDTStats {
    uint64_t total_candidates = 0;
    uint64_t four_cases_evaluated = 0; // Number of times 4-case full score was evaluated
    uint64_t cases_pruned = 0;         // Number of candidates where S2,S3,S4 were pruned
    double fit_time_ms = 0.0;

    void reset() {
        total_candidates = 0;
        four_cases_evaluated = 0;
        cases_pruned = 0;
        fit_time_ms = 0.0;
    }
};

struct GBDTParams {
    int n_trees = 20;
    int max_depth = 4;
    double learning_rate = 0.1;
    double lambda = 1.0;  // L2 leaf regularization
    double gamma = 0.0;   // Minimum split gain
    double epsilon = 0.05;
    bool use_pruning = true; // True: BnB pruning; False: Baseline full Algorithm 2
    int min_samples_split = 5;
};

class RobustGBDT {
public:
    GBDTParams params;
    double base_score = 0.0; // Initial log-odds
    std::vector<RegressionTree> trees;

    RobustGBDT(const GBDTParams& p = GBDTParams()) : params(p) {}

    void fit(const Dataset& data, GBDTStats* stats = nullptr);

    std::vector<double> predict_raw(const Dataset& data) const;
    std::vector<double> predict_proba(const Dataset& data) const;
    std::vector<int> predict(const Dataset& data) const;
    double accuracy(const Dataset& data) const;

    // Strict structural equivalence: compares all trees, splits, thresholds, and leaf weights
    bool is_identical(const RobustGBDT& other, double tol = 1e-7) const;

private:
    RegressionTree build_tree(const Dataset& data, const std::vector<double>& g, const std::vector<double>& h, GBDTStats* stats);
    int build_subtree(const Dataset& data, const std::vector<int>& indices, 
                      const std::vector<double>& g, const std::vector<double>& h,
                      int depth, RegressionTree& tree, GBDTStats* stats);
};
