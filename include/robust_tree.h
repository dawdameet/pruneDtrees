#pragma once

#include "dataset.h"
#include "tree.h"
#include "split_finder.h"

enum class SplitMethod {
    NATURAL,            // Standard greedy Gini split
    UNPRUNED_ROBUST,    // Baseline Alg 1 + Alg 3 without pruning
    PRUNED_BNB_ROBUST   // Branch-and-bound accelerated robust split search
};

class RobustTreeTrainer {
public:
    int max_depth = 5;
    int min_samples_split = 2;
    double epsilon = 0.05;
    SplitMethod method = SplitMethod::PRUNED_BNB_ROBUST;
    bool use_clamp = true; // If true: RS = min(clean, alg3); If false: RS = alg3 (pure paper Alg 1)

    RobustTreeTrainer(int depth = 5, int min_samples = 2, double eps = 0.05, 
                      SplitMethod m = SplitMethod::PRUNED_BNB_ROBUST, bool clamp = true)
        : max_depth(depth), min_samples_split(min_samples), epsilon(eps), method(m), use_clamp(clamp) {}

    DecisionTree train(const Dataset& data, SearchStats* stats = nullptr) const;

private:
    int build_subtree(const Dataset& data, const std::vector<int>& indices, int depth, DecisionTree& tree, SearchStats* stats) const;

    SplitCandidate find_best_split_natural(const Dataset& data, const std::vector<int>& indices, int N0, int N1, SearchStats* stats) const;
    SplitCandidate find_best_split_unpruned(const Dataset& data, const std::vector<int>& indices, int N0, int N1, SearchStats* stats) const;
    SplitCandidate find_best_split_bnb(const Dataset& data, const std::vector<int>& indices, int N0, int N1, SearchStats* stats) const;
};
