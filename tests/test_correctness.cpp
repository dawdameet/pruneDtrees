#include "dataset.h"
#include "robust_tree.h"
#include "tree.h"
#include <iostream>
#include <iomanip>
#include <cassert>
#include <vector>

void run_correctness_tests() {
    std::cout << "=================================================================\n";
    std::cout << "  RUNNING RIGOROUS CORRECTNESS, TIE-HEAVY & CLAMP ANALYSIS SUITE \n";
    std::cout << "=================================================================\n";

    // -------------------------------------------------------------
    // 1. Strict eps = 0.0 equivalence with Natural Tree
    // -------------------------------------------------------------
    std::cout << "\n[1/3] Testing eps = 0.0 exact equivalence against Natural Tree...\n";
    {
        int eps0_passed = 0;
        int eps0_total = 0;
        std::vector<Dataset> test_datasets = {
            Dataset::generate_synthetic(100, 4, 0.05, 11),
            Dataset::generate_synthetic(250, 6, 0.05, 22),
            Dataset::generate_tie_heavy(120, 4, 2, 33), // Binary features
            Dataset::generate_tie_heavy(200, 6, 3, 44)  // Ternary features
        };

        for (const auto& data : test_datasets) {
            for (int depth : {2, 3, 4, 5}) {
                eps0_total++;
                DecisionTree nat_tree = RobustTreeTrainer(depth, 2, 0.0, SplitMethod::NATURAL).train(data);
                DecisionTree base_tree = RobustTreeTrainer(depth, 2, 0.0, SplitMethod::UNPRUNED_ROBUST).train(data);
                DecisionTree bnb_tree = RobustTreeTrainer(depth, 2, 0.0, SplitMethod::PRUNED_BNB_ROBUST).train(data);

                bool match_base = bnb_tree.is_identical(base_tree);
                bool match_nat  = bnb_tree.is_identical(nat_tree);

                if (!match_base || !match_nat) {
                    std::cerr << "[FAIL] eps=0 mismatch! match_base=" << match_base << ", match_nat=" << match_nat << "\n";
                    assert(false && "At eps=0, Natural, Unpruned Robust, and BnB Pruned Robust trees must be 100% identical!");
                }
                eps0_passed++;
            }
        }
        std::cout << "  -> PASSED: All " << eps0_passed << " / " << eps0_total << " tests at eps=0 match Natural Tree identically!\n";
    }

    // -------------------------------------------------------------
    // 2. Comprehensive Continuous & Tie-Heavy Test Suite
    // -------------------------------------------------------------
    std::cout << "\n[2/3] Testing continuous and tie-heavy datasets across depths and eps...\n";
    uint64_t total_tests = 0;
    uint64_t passed_tests = 0;
    uint64_t total_baseline_solves = 0;
    uint64_t total_bnb_solves = 0;
    uint64_t total_bnb_pruned = 0;
    uint64_t total_clamp_fired = 0;
    double max_clamp_diff_observed = 0.0;
    uint64_t tree_differed_from_unclamped_count = 0;

    std::vector<int> sample_sizes = {60, 150, 300};
    std::vector<int> feature_counts = {4, 8};
    std::vector<int> depths = {2, 3, 4, 5};
    std::vector<double> epsilons = {0.01, 0.05, 0.10, 0.20};
    std::vector<unsigned int> seeds = {42, 123, 999};

    for (unsigned int seed : seeds) {
        for (int n : sample_sizes) {
            for (int d : feature_counts) {
                // Generate two datasets: one continuous, one tie-heavy
                Dataset data_cont = Dataset::generate_synthetic(n, d, 0.05, seed);
                Dataset data_ties = Dataset::generate_tie_heavy(n, d, 3, seed);

                for (const auto& [dtype, data] : {std::make_pair("cont", data_cont), std::make_pair("ties", data_ties)}) {
                    for (double eps : epsilons) {
                        for (int depth : depths) {
                            total_tests++;

                            // Clamped baseline
                            RobustTreeTrainer baseline_trainer(depth, 2, eps, SplitMethod::UNPRUNED_ROBUST, true);
                            SearchStats baseline_stats;
                            DecisionTree baseline_tree = baseline_trainer.train(data, &baseline_stats);

                            // BnB
                            RobustTreeTrainer bnb_trainer(depth, 2, eps, SplitMethod::PRUNED_BNB_ROBUST, true);
                            SearchStats bnb_stats;
                            DecisionTree bnb_tree = bnb_trainer.train(data, &bnb_stats);

                            // Unclamped paper Algorithm 1 baseline
                            RobustTreeTrainer unclamped_trainer(depth, 2, eps, SplitMethod::UNPRUNED_ROBUST, false);
                            SearchStats unclamped_stats;
                            DecisionTree unclamped_tree = unclamped_trainer.train(data, &unclamped_stats);

                            bool identical_to_clamped = bnb_tree.is_identical(baseline_tree);
                            if (!identical_to_clamped) {
                                std::cerr << "\n[FAILURE] Structural mismatch between BnB and Clamped Baseline!\n"
                                          << "Type=" << dtype << ", seed=" << seed << ", n=" << n << ", d=" << d
                                          << ", eps=" << eps << ", depth=" << depth << "\n";
                                assert(false && "BnB tree must be identical to Clamped Baseline!");
                            }

                            bool identical_to_unclamped = baseline_tree.is_identical(unclamped_tree);
                            if (!identical_to_unclamped) {
                                tree_differed_from_unclamped_count++;
                            }

                            assert(bnb_stats.inner_solves_called <= baseline_stats.inner_solves_called);
                            assert(bnb_stats.inner_solves_called + bnb_stats.inner_solves_pruned == bnb_stats.total_candidates);

                            total_baseline_solves += baseline_stats.inner_solves_called;
                            total_bnb_solves += bnb_stats.inner_solves_called;
                            total_bnb_pruned += bnb_stats.inner_solves_pruned;
                            total_clamp_fired += baseline_stats.clamp_fired_count;
                            max_clamp_diff_observed = std::max(max_clamp_diff_observed, baseline_stats.max_clamp_diff);
                            passed_tests++;
                        }
                    }
                }
            }
        }
    }

    std::cout << "  -> PASSED: All " << passed_tests << " / " << total_tests << " tests (Continuous + Tie-Heavy) matched 100% structurally!\n";

    // -------------------------------------------------------------
    // 3. Clamp Firing & Paper Divergence Report
    // -------------------------------------------------------------
    std::cout << "\n[3/3] Clamp Firing and Algorithm 1 Divergence Statistics:\n";
    std::cout << "  - Total inner solves evaluated in baseline: " << total_baseline_solves << "\n";
    std::cout << "  - Times score_alg3 > clean_score (clamp fired): " << total_clamp_fired << " ("
              << std::fixed << std::setprecision(5)
              << (100.0 * static_cast<double>(total_clamp_fired) / total_baseline_solves) << "%)\n";
    std::cout << "  - Maximum observed excess (score_alg3 - clean_score): "
              << std::scientific << std::setprecision(6) << max_clamp_diff_observed << "\n";
    std::cout << "  - Full trees that differed between Clamped and Unclamped paper Alg 1: "
              << tree_differed_from_unclamped_count << " / " << total_tests << " ("
              << std::fixed << std::setprecision(3)
              << (100.0 * static_cast<double>(tree_differed_from_unclamped_count) / total_tests) << "%)\n";
    std::cout << "  - Overall inner solve prune rate: "
              << (100.0 * static_cast<double>(total_bnb_pruned) / (total_bnb_solves + total_bnb_pruned)) << "%\n";
}

int main() {
    run_correctness_tests();
    return 0;
}
