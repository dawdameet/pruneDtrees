#include "dataset.h"
#include "gbdt.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <chrono>

void run_gbdt_benchmark_on_dataset(const std::string& name, const Dataset& data, const std::vector<double>& epsilons, int n_trees, int depth) {
    auto [train, test] = data.train_test_split(0.25, 42);

    for (double eps : epsilons) {
        GBDTParams bp;
        bp.n_trees = n_trees;
        bp.max_depth = depth;
        bp.epsilon = eps;
        bp.use_pruning = false;

        RobustGBDT base(bp);
        GBDTStats bs;
        base.fit(train, &bs);

        GBDTParams bnb_p = bp;
        bnb_p.use_pruning = true;

        RobustGBDT bnb(bnb_p);
        GBDTStats bnb_s;
        bnb.fit(train, &bnb_s);

        bool match = bnb.is_identical(base);
        double test_acc = bnb.accuracy(test);
        double prune_rate = (bnb_s.total_candidates > 0)
            ? (100.0 * bnb_s.cases_pruned / bnb_s.total_candidates) : 0.0;
        double speedup = (bnb_s.fit_time_ms > 0.0) ? (bs.fit_time_ms / bnb_s.fit_time_ms) : 1.0;

        std::cout << "| " << std::left << std::setw(24) << name
                  << " | " << std::setw(6) << train.n_samples
                  << " | " << std::setw(2) << train.n_features
                  << " | " << std::setw(2) << n_trees
                  << " | " << std::setw(2) << depth
                  << " | " << std::fixed << std::setprecision(2) << eps
                  << " | " << std::setw(7) << bs.four_cases_evaluated
                  << " | " << std::setw(7) << bnb_s.four_cases_evaluated
                  << " | " << std::setw(5) << std::setprecision(1) << prune_rate << "%"
                  << " | " << std::setw(7) << std::setprecision(2) << bs.fit_time_ms << " ms"
                  << " | " << std::setw(7) << std::setprecision(2) << bnb_s.fit_time_ms << " ms"
                  << " | " << std::setw(5) << std::setprecision(2) << speedup << "x"
                  << " | " << (match ? "YES" : "NO")
                  << " | " << std::setprecision(3) << test_acc
                  << " |\n";
        std::cout << std::flush;
    }
}

int main() {
    std::cout << "====================================================================================================================================\n";
    std::cout << "                                  ROBUST GBDT (TREE BOOSTING) ACCELERATION BENCHMARK                                                \n";
    std::cout << "====================================================================================================================================\n";
    std::cout << "| Dataset                  | N_tr   | d  | T  | D  | eps  | BaseEval| BnbEval | Prune%| Base Time  | BnB Time   | Speed | Match? | TestAcc|\n";
    std::cout << "|:-------------------------|:------:|:--:|:--:|:--:|:----:|:-------:|:-------:|:-----:|:----------:|:----------:|:-----:|:------:|:------:|\n";

    // 1. Breast Cancer WDBC (30 features)
    Dataset bc = Dataset::load_csv("data/breast_cancer.csv");
    if (bc.n_samples > 0) {
        run_gbdt_benchmark_on_dataset("Breast-Cancer WDBC", bc, {0.02, 0.05}, 20, 3);
        run_gbdt_benchmark_on_dataset("Breast-Cancer WDBC", bc, {0.02, 0.05}, 20, 5);
    }

    // 2. Diabetes Pima (8 features)
    Dataset diab = Dataset::load_csv("data/diabetes.csv");
    if (diab.n_samples > 0) {
        run_gbdt_benchmark_on_dataset("Diabetes Pima", diab, {0.02, 0.05}, 20, 3);
        run_gbdt_benchmark_on_dataset("Diabetes Pima", diab, {0.02, 0.05}, 20, 5);
    }

    // 3. cod-rna sub (N=5,000)
    Dataset cod_sub = Dataset::load_csv("data/cod_rna_sub.csv");
    if (cod_sub.n_samples > 0) {
        run_gbdt_benchmark_on_dataset("cod-rna (N=5,000)", cod_sub, {0.02, 0.05}, 20, 3);
        run_gbdt_benchmark_on_dataset("cod-rna (N=5,000)", cod_sub, {0.02, 0.05}, 20, 5);
    }

    // 4. cod-rna full (N=59,535)
    Dataset cod_full = Dataset::load_csv("data/cod_rna_full.csv");
    if (cod_full.n_samples > 0) {
        run_gbdt_benchmark_on_dataset("cod-rna (N=59,535)", cod_full, {0.02, 0.05}, 20, 3);
        run_gbdt_benchmark_on_dataset("cod-rna (N=59,535)", cod_full, {0.02, 0.05}, 20, 5);
    }

    return 0;
}
