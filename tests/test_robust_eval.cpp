#include "dataset.h"
#include "robust_tree.h"
#include "exact_eval.h"
#include <iostream>
#include <cassert>
#include <cmath>

void run_robust_eval_tests() {
    std::cout << "=========================================================\n";
    std::cout << "  RUNNING EXACT TEST-TIME ROBUST EVALUATION TESTS        \n";
    std::cout << "=========================================================\n";

    Dataset data = Dataset::generate_synthetic(300, 4, 0.05, 42);
    auto [train, test] = data.train_test_split(0.3, 42);

    // 1. At eps = 0.0, robust accuracy must equal clean accuracy exactly
    RobustTreeTrainer natural_trainer(4, 2, 0.0, SplitMethod::NATURAL);
    DecisionTree natural_tree = natural_trainer.train(train);

    double clean_acc = natural_tree.accuracy(test);
    double rob_acc_0 = compute_robust_accuracy(natural_tree, test, 0.0);

    std::cout << "Natural Tree Clean Acc: " << clean_acc << ", Robust Acc (eps=0): " << rob_acc_0 << "\n";
    assert(std::abs(clean_acc - rob_acc_0) < 1e-9);

    // 2. Monotonicity: robust accuracy must decrease or stay equal as eps increases
    double prev_acc = rob_acc_0;
    std::vector<double> test_eps = {0.01, 0.03, 0.05, 0.08, 0.12, 0.20};
    for (double eps : test_eps) {
        double r_acc = compute_robust_accuracy(natural_tree, test, eps);
        std::cout << "  eps=" << eps << " -> Nat Tree Rob Acc = " << r_acc << "\n";
        assert(r_acc <= prev_acc + 1e-9);
        prev_acc = r_acc;
    }

    // 3. Robust tree trained with eps=0.08 should have higher or equal robust acc at eps=0.08 than natural tree
    double target_eps = 0.08;
    RobustTreeTrainer robust_trainer(4, 2, target_eps, SplitMethod::PRUNED_BNB_ROBUST);
    DecisionTree robust_tree = robust_trainer.train(train);

    double nat_rob_acc = compute_robust_accuracy(natural_tree, test, target_eps);
    double rob_rob_acc = compute_robust_accuracy(robust_tree, test, target_eps);

    std::cout << "\nAt eps = " << target_eps << ":\n";
    std::cout << "  Natural Tree Robust Acc: " << nat_rob_acc << "\n";
    std::cout << "  Robust Tree Robust Acc:  " << rob_rob_acc << "\n";
    std::cout << "  Robust Tree Clean Acc:   " << robust_tree.accuracy(test) << "\n";

    assert(rob_rob_acc >= nat_rob_acc - 1e-9);

    std::cout << "\n>>> ALL ROBUST EVALUATION CHECKS PASSED! <<<\n";
}

int main() {
    run_robust_eval_tests();
    return 0;
}
