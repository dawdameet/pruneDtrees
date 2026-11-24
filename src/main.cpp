#include "dataset.h"
#include "robust_tree.h"
#include "exact_eval.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

struct BenchmarkResult {
    std::string dataset_name;
    int n_samples;
    int n_features;
    double epsilon;
    int depth;
    uint64_t total_candidates;
    uint64_t baseline_solves;
    uint64_t bnb_solves;
    uint64_t pruned_solves;
    uint64_t clamp_fired;
    double max_clamp_diff;
    double prune_rate_pct;
    double baseline_median_ms;
    double bnb_median_ms;
    double speedup;
    bool identical_to_clamped;
    bool identical_to_unclamped;
    double nat_clean_acc;
    double nat_rob_acc;
    double rob_clean_acc;
    double rob_rob_acc;
};

// Measures median runtime across multiple repetitions
template <typename Func>
double measure_median_time_ms(Func&& func, int repeats = 20) {
    // Warmup
    func();

    std::vector<double> timings;
    timings.reserve(repeats);

    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::high_resolution_clock::now();
        func();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timings.push_back(ms);
    }

    std::sort(timings.begin(), timings.end());
    if (repeats % 2 == 1) {
        return timings[repeats / 2];
    } else {
        return 0.5 * (timings[repeats / 2 - 1] + timings[repeats / 2]);
    }
}

void run_benchmark_suite() {
    std::cout << "=================================================================================================\n";
    std::cout << "       BRANCH-AND-BOUND ROBUST DECISION TREE BENCHMARK (MEDIAN TIMINGS ACROSS REPEATS)           \n";
    std::cout << "=================================================================================================\n";

    std::vector<std::pair<std::string, Dataset>> datasets;

    // Real datasets from Chen et al. ICML 2019
    Dataset bc = Dataset::load_csv("data/breast_cancer.csv");
    if (bc.n_samples > 0) datasets.push_back({"Breast-Cancer WDBC (d=30)", bc});

    Dataset diab = Dataset::load_csv("data/diabetes.csv");
    if (diab.n_samples > 0) datasets.push_back({"Diabetes Pima (d=8)", diab});

    Dataset iono = Dataset::load_csv("data/ionosphere_clean.csv");
    if (iono.n_samples > 0) datasets.push_back({"Ionosphere UCI (d=34)", iono});

    // Synthetic benchmark datasets
    datasets.push_back({"Synthetic-Small (d=4)", Dataset::generate_synthetic(200, 4, 0.05, 42)});
    datasets.push_back({"Synthetic-Medium (d=6)", Dataset::generate_synthetic(600, 6, 0.05, 123)});
    datasets.push_back({"Synthetic-Dense (d=8)", Dataset::generate_synthetic(1200, 8, 0.05, 999)});
    datasets.push_back({"Tie-Heavy (d=6, card=3)", Dataset::generate_tie_heavy(500, 6, 3, 777)});

    std::vector<double> eps_values = {0.02, 0.05, 0.10};
    std::vector<int> depth_values = {3, 5};

    std::vector<BenchmarkResult> results;

    for (const auto& [name, data] : datasets) {
        auto [train, test] = data.train_test_split(0.25, 42);
        int repeats = (train.n_samples > 800) ? 10 : 30;

        for (int depth : depth_values) {
            RobustTreeTrainer nat_trainer(depth, 2, 0.0, SplitMethod::NATURAL);
            DecisionTree nat_tree = nat_trainer.train(train);
            double nat_clean = nat_tree.accuracy(test);

            for (double eps : eps_values) {
                double nat_rob = compute_robust_accuracy(nat_tree, test, eps);

                // Baseline (Clamped)
                RobustTreeTrainer base_trainer(depth, 2, eps, SplitMethod::UNPRUNED_ROBUST, true);
                SearchStats base_stats;
                DecisionTree base_tree = base_trainer.train(train, &base_stats);

                // Baseline (Unclamped pure paper Alg 1)
                RobustTreeTrainer unclamped_trainer(depth, 2, eps, SplitMethod::UNPRUNED_ROBUST, false);
                DecisionTree unclamped_tree = unclamped_trainer.train(train);

                // Branch-and-Bound
                RobustTreeTrainer bnb_trainer(depth, 2, eps, SplitMethod::PRUNED_BNB_ROBUST, true);
                SearchStats bnb_stats;
                DecisionTree bnb_tree = bnb_trainer.train(train, &bnb_stats);

                // Median timing measurement
                double base_med_ms = measure_median_time_ms([&]() {
                    base_trainer.train(train);
                }, repeats);

                double bnb_med_ms = measure_median_time_ms([&]() {
                    bnb_trainer.train(train);
                }, repeats);

                bool match_clamped = bnb_tree.is_identical(base_tree);
                bool match_unclamped = bnb_tree.is_identical(unclamped_tree);

                double rob_clean = bnb_tree.accuracy(test);
                double rob_rob = compute_robust_accuracy(bnb_tree, test, eps);

                BenchmarkResult res;
                res.dataset_name = name;
                res.n_samples = train.n_samples;
                res.n_features = train.n_features;
                res.epsilon = eps;
                res.depth = depth;
                res.total_candidates = bnb_stats.total_candidates;
                res.baseline_solves = base_stats.inner_solves_called;
                res.bnb_solves = bnb_stats.inner_solves_called;
                res.pruned_solves = bnb_stats.inner_solves_pruned;
                res.clamp_fired = base_stats.clamp_fired_count;
                res.max_clamp_diff = base_stats.max_clamp_diff;
                res.prune_rate_pct = (bnb_stats.total_candidates > 0)
                    ? (100.0 * bnb_stats.inner_solves_pruned / bnb_stats.total_candidates) : 0.0;
                res.baseline_median_ms = base_med_ms;
                res.bnb_median_ms = bnb_med_ms;
                res.speedup = (bnb_med_ms > 0.0) ? (base_med_ms / bnb_med_ms) : 1.0;
                res.identical_to_clamped = match_clamped;
                res.identical_to_unclamped = match_unclamped;
                res.nat_clean_acc = nat_clean;
                res.nat_rob_acc = nat_rob;
                res.rob_clean_acc = rob_clean;
                res.rob_rob_acc = rob_rob;

                results.push_back(res);

                std::cout << "[" << (match_clamped ? "PASS" : "FAIL") << "] "
                          << std::left << std::setw(28) << name
                          << " d=" << depth << " eps=" << std::fixed << std::setprecision(2) << eps
                          << " | Solves: " << std::setw(6) << res.baseline_solves << " -> " << std::setw(6) << res.bnb_solves
                          << " (" << std::setw(5) << std::setprecision(1) << res.prune_rate_pct << "% pruned)"
                          << " | ClampFired: " << res.clamp_fired
                          << " | Time (med): " << std::setw(6) << std::setprecision(2) << res.baseline_median_ms << "ms -> "
                          << std::setw(6) << res.bnb_median_ms << "ms (" << std::setprecision(2) << res.speedup << "x)"
                          << " | RobAcc: " << std::setprecision(3) << nat_rob << " -> " << rob_rob
                          << "\n";
            }
        }
    }

    std::cout << "\n=================================================================================================\n";
    std::cout << "                                   SUMMARY TABLE (MARKDOWN)                                      \n";
    std::cout << "=================================================================================================\n";
    std::cout << "| Dataset | N | d | Depth | eps | Baseline Solves | BnB Solves | Prune Rate | Clamp Fired | Base Med(ms) | BnB Med(ms) | Speedup | Match Clamped? | Match Pure Alg1? | Nat RobAcc | Rob RobAcc |\n";
    std::cout << "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n";
    for (const auto& r : results) {
        std::cout << "| " << r.dataset_name
                  << " | " << r.n_samples
                  << " | " << r.n_features
                  << " | " << r.depth
                  << " | " << std::fixed << std::setprecision(2) << r.epsilon
                  << " | " << r.baseline_solves
                  << " | " << r.bnb_solves
                  << " | " << std::setprecision(1) << r.prune_rate_pct << "%"
                  << " | " << r.clamp_fired
                  << " | " << std::setprecision(2) << r.baseline_median_ms
                  << " | " << std::setprecision(2) << r.bnb_median_ms
                  << " | " << std::setprecision(2) << r.speedup << "x"
                  << " | " << (r.identical_to_clamped ? "YES" : "NO")
                  << " | " << (r.identical_to_unclamped ? "YES" : "NO")
                  << " | " << std::setprecision(3) << r.nat_rob_acc
                  << " | " << std::setprecision(3) << r.rob_rob_acc
                  << " |\n";
    }
}

int main() {
    run_benchmark_suite();
    return 0;
}
