#include "dataset.h"
#include "gbdt.h"
#include <iostream>
#include <iomanip>
#include <cassert>
#include <vector>

void run_gbdt_correctness_tests() {
    std::cout << "=================================================================\n";
    std::cout << "      RUNNING ROBUST GBDT ENSEMBLE STRUCTURAL EQUIVALENCE SUITE  \n";
    std::cout << "=================================================================\n";

    std::vector<int> sample_sizes = {100, 250};
    std::vector<int> feature_counts = {4, 6};
    std::vector<int> depths = {2, 3, 4};
    std::vector<double> epsilons = {0.02, 0.05, 0.10};
    std::vector<int> tree_counts = {5, 10};

    int total_configs = 0;
    int passed_configs = 0;
    uint64_t total_base_cases = 0;
    uint64_t total_bnb_cases = 0;
    uint64_t total_pruned = 0;

    for (int n : sample_sizes) {
        for (int d : feature_counts) {
            Dataset data_cont = Dataset::generate_synthetic(n, d, 0.05, 42);
            Dataset data_ties = Dataset::generate_tie_heavy(n, d, 3, 123);

            for (const auto& [dtype, data] : {std::make_pair("Continuous", data_cont), std::make_pair("Tie-Heavy", data_ties)}) {
                for (int depth : depths) {
                    for (double eps : epsilons) {
                        for (int n_trees : tree_counts) {
                            total_configs++;

                            GBDTParams base_p;
                            base_p.n_trees = n_trees;
                            base_p.max_depth = depth;
                            base_p.epsilon = eps;
                            base_p.use_pruning = false; // Baseline Algorithm 2

                            RobustGBDT gbdt_base(base_p);
                            GBDTStats base_stats;
                            gbdt_base.fit(data, &base_stats);

                            GBDTParams bnb_p = base_p;
                            bnb_p.use_pruning = true;   // BnB Pruned Algorithm 2

                            RobustGBDT gbdt_bnb(bnb_p);
                            GBDTStats bnb_stats;
                            gbdt_bnb.fit(data, &bnb_stats);

                            bool identical = gbdt_bnb.is_identical(gbdt_base);
                            if (!identical) {
                                std::cerr << "\n[GBDT FAILURE] Structural mismatch detected across ensemble!\n"
                                          << "Type=" << dtype << ", n=" << n << ", d=" << d
                                          << ", depth=" << depth << ", eps=" << eps << ", trees=" << n_trees << "\n";
                                assert(false && "All trees in the GBDT ensemble must be 100% identical!");
                            }

                            assert(bnb_stats.four_cases_evaluated <= base_stats.four_cases_evaluated);
                            assert(bnb_stats.four_cases_evaluated + bnb_stats.cases_pruned == bnb_stats.total_candidates);

                            total_base_cases += base_stats.four_cases_evaluated;
                            total_bnb_cases += bnb_stats.four_cases_evaluated;
                            total_pruned += bnb_stats.cases_pruned;
                            passed_configs++;
                        }
                    }
                }
            }
        }
    }

    // Also test on real dataset (Breast Cancer WDBC and Diabetes)
    std::cout << "\nTesting GBDT structural equivalence on real datasets...\n";
    for (const auto& [name, path] : {std::make_pair("Breast-Cancer", "data/breast_cancer.csv"),
                                     std::make_pair("Diabetes", "data/diabetes.csv")}) {
        Dataset data = Dataset::load_csv(path);
        if (data.n_samples > 0) {
            for (double eps : {0.02, 0.05}) {
                for (int depth : {3, 4}) {
                    total_configs++;
                    GBDTParams bp;
                    bp.n_trees = 10;
                    bp.max_depth = depth;
                    bp.epsilon = eps;
                    bp.use_pruning = false;
                    RobustGBDT base(bp);
                    GBDTStats bs;
                    base.fit(data, &bs);

                    GBDTParams bnb_p = bp;
                    bnb_p.use_pruning = true;
                    RobustGBDT bnb(bnb_p);
                    GBDTStats bnb_s;
                    bnb.fit(data, &bnb_s);

                    bool match = bnb.is_identical(base);
                    if (!match) {
                        std::cerr << "[FAIL] GBDT mismatch on " << name << " (depth=" << depth << ", eps=" << eps << ")\n";
                        assert(false && "GBDT ensemble must match on real data!");
                    }
                    total_base_cases += bs.four_cases_evaluated;
                    total_bnb_cases += bnb_s.four_cases_evaluated;
                    total_pruned += bnb_s.cases_pruned;
                    passed_configs++;
                    std::cout << "  -> " << name << " (depth=" << depth << ", eps=" << eps << "): 100% MATCH! "
                              << "(Pruned: " << std::fixed << std::setprecision(1)
                              << (100.0 * bnb_s.cases_pruned / bnb_s.total_candidates) << "%)\n";
                }
            }
        }
    }

    double overall_prune = 100.0 * static_cast<double>(total_pruned) / (total_bnb_cases + total_pruned);
    std::cout << "\n>>> ALL " << passed_configs << " / " << total_configs << " GBDT ENSEMBLE CONFIGURATIONS PASSED! <<<\n";
    std::cout << "Total Baseline 4-Case Evaluations: " << total_base_cases << "\n";
    std::cout << "Total BnB 4-Case Evaluations:      " << total_bnb_cases << "\n";
    std::cout << "Total 4-Case Evaluations Pruned:   " << total_pruned << "\n";
    std::cout << "Overall Prune Rate:                " << std::setprecision(2) << overall_prune << "%\n";
    std::cout << "100% Structural Identity confirmed across all trees, splits, and leaf weights!\n";
}

int main() {
    run_gbdt_correctness_tests();
    return 0;
}
