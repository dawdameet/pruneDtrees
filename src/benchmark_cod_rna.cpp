#include "dataset.h"
#include "robust_tree.h"
#include "exact_eval.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <chrono>

void run_cod_rna_benchmark(const std::string& path, const std::string& label, const std::vector<double>& eps_values, const std::vector<int>& depths) {
    std::cout << "\n=================================================================================================\n";
    std::cout << "                  BENCHMARKING COD-RNA: " << label << " (" << path << ")\n";
    std::cout << "=================================================================================================\n";

    Dataset data = Dataset::load_csv(path);
    if (data.n_samples == 0) {
        std::cerr << "Error: failed to load " << path << "\n";
        return;
    }

    std::cout << "Loaded dataset: N=" << data.n_samples << ", d=" << data.n_features << "\n";
    auto [train, test] = data.train_test_split(0.20, 42);
    std::cout << "Train size: " << train.n_samples << ", Test size: " << test.n_samples << "\n\n";

    std::cout << "| Depth | eps | Baseline Solves | BnB Solves | Prune Rate | Clamp Fired | Base Time (ms) | BnB Time (ms) | Speedup | Identical? | Nat RobAcc | Rob RobAcc |\n";
    std::cout << "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n";

    for (int depth : depths) {
        RobustTreeTrainer nat_trainer(depth, 2, 0.0, SplitMethod::NATURAL);
        DecisionTree nat_tree = nat_trainer.train(train);

        for (double eps : eps_values) {
            double nat_rob = compute_robust_accuracy(nat_tree, test, eps);

            // Baseline unpruned
            RobustTreeTrainer base_trainer(depth, 2, eps, SplitMethod::UNPRUNED_ROBUST, true);
            SearchStats base_stats;
            auto t0 = std::chrono::high_resolution_clock::now();
            DecisionTree base_tree = base_trainer.train(train, &base_stats);
            auto t1 = std::chrono::high_resolution_clock::now();
            double base_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // Branch-and-Bound
            RobustTreeTrainer bnb_trainer(depth, 2, eps, SplitMethod::PRUNED_BNB_ROBUST, true);
            SearchStats bnb_stats;
            auto t2 = std::chrono::high_resolution_clock::now();
            DecisionTree bnb_tree = bnb_trainer.train(train, &bnb_stats);
            auto t3 = std::chrono::high_resolution_clock::now();
            double bnb_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

            bool match = bnb_tree.is_identical(base_tree);
            double rob_rob = compute_robust_accuracy(bnb_tree, test, eps);
            double prune_rate = (bnb_stats.total_candidates > 0)
                ? (100.0 * bnb_stats.inner_solves_pruned / bnb_stats.total_candidates) : 0.0;
            double speedup = (bnb_ms > 0.0) ? (base_ms / bnb_ms) : 1.0;

            std::cout << "| " << depth
                      << " | " << std::fixed << std::setprecision(2) << eps
                      << " | " << base_stats.inner_solves_called
                      << " | " << bnb_stats.inner_solves_called
                      << " | " << std::setprecision(1) << prune_rate << "%"
                      << " | " << base_stats.clamp_fired_count
                      << " | " << std::setprecision(2) << base_ms
                      << " | " << std::setprecision(2) << bnb_ms
                      << " | " << std::setprecision(2) << speedup << "x"
                      << " | " << (match ? "YES" : "NO")
                      << " | " << std::setprecision(3) << nat_rob
                      << " | " << std::setprecision(3) << rob_rob
                      << " |\n";
            std::cout << std::flush;
        }
    }
}

int main() {
    // 1. Sub-sampled (N=5,000)
    run_cod_rna_benchmark("data/cod_rna_sub.csv", "Sub-sampled (N=5,000)", {0.02, 0.05, 0.10}, {3, 5});

    // 2. Full official LIBSVM training split (N=59,535)
    run_cod_rna_benchmark("data/cod_rna_full.csv", "Official LIBSVM Split (N=59,535)", {0.02, 0.05}, {3, 5});

    return 0;
}
