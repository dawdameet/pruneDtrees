#include "exact_eval.h"
#include <algorithm>

static bool is_sample_robust_recursive(const DecisionTree& tree, int node_id, std::vector<Interval>& box, int true_label) {
    if (node_id < 0 || node_id >= static_cast<int>(tree.nodes.size())) return false;
    const auto& node = tree.nodes[node_id];

    if (node.is_leaf) {
        return node.predicted_label == true_label;
    }

    int feat = node.feature_idx;
    double th = node.threshold;

    double lower = box[feat].lower;
    double upper = box[feat].upper;

    if (upper < th) {
        // Entire perturbation box lies on the left
        return is_sample_robust_recursive(tree, node.left_child, box, true_label);
    } else if (lower >= th) {
        // Entire perturbation box lies on the right
        return is_sample_robust_recursive(tree, node.right_child, box, true_label);
    } else {
        // Box straddles the threshold: both children are reachable!
        // Check left sub-box
        box[feat].upper = th;
        bool left_ok = is_sample_robust_recursive(tree, node.left_child, box, true_label);
        box[feat].upper = upper; // restore

        if (!left_ok) return false;

        // Check right sub-box
        box[feat].lower = th;
        bool right_ok = is_sample_robust_recursive(tree, node.right_child, box, true_label);
        box[feat].lower = lower; // restore

        return right_ok;
    }
}

bool is_sample_robust(const DecisionTree& tree, const std::vector<double>& x, int true_label, double epsilon) {
    int d = static_cast<int>(x.size());
    std::vector<Interval> box(d);
    for (int j = 0; j < d; ++j) {
        box[j].lower = std::max(0.0, x[j] - epsilon);
        box[j].upper = std::min(1.0, x[j] + epsilon);
    }
    return is_sample_robust_recursive(tree, tree.root_id, box, true_label);
}

double compute_robust_accuracy(const DecisionTree& tree, const Dataset& data, double epsilon) {
    if (data.n_samples == 0) return 0.0;
    int robust_count = 0;
    for (int i = 0; i < data.n_samples; ++i) {
        if (is_sample_robust(tree, data.X[i], data.y[i], epsilon)) {
            robust_count++;
        }
    }
    return static_cast<double>(robust_count) / data.n_samples;
}
