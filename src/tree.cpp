#include "tree.h"
#include <cmath>
#include <iomanip>

int DecisionTree::predict(const std::vector<double>& x) const {
    if (nodes.empty()) return 0;
    int curr = root_id;
    while (!nodes[curr].is_leaf) {
        int feat = nodes[curr].feature_idx;
        double th = nodes[curr].threshold;
        if (x[feat] < th) {
            curr = nodes[curr].left_child;
        } else {
            curr = nodes[curr].right_child;
        }
    }
    return nodes[curr].predicted_label;
}

double DecisionTree::predict_proba(const std::vector<double>& x) const {
    if (nodes.empty()) return 0.5;
    int curr = root_id;
    while (!nodes[curr].is_leaf) {
        int feat = nodes[curr].feature_idx;
        double th = nodes[curr].threshold;
        if (x[feat] < th) {
            curr = nodes[curr].left_child;
        } else {
            curr = nodes[curr].right_child;
        }
    }
    return nodes[curr].proba_1;
}

double DecisionTree::accuracy(const Dataset& data) const {
    if (data.n_samples == 0) return 0.0;
    int correct = 0;
    for (int i = 0; i < data.n_samples; ++i) {
        if (predict(data.X[i]) == data.y[i]) {
            correct++;
        }
    }
    return static_cast<double>(correct) / data.n_samples;
}

bool DecisionTree::is_identical(const DecisionTree& other, double threshold_tol) const {
    if (nodes.size() != other.nodes.size()) return false;
    if (root_id != other.root_id) return false;

    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n1 = nodes[i];
        const auto& n2 = other.nodes[i];

        if (n1.is_leaf != n2.is_leaf) return false;
        if (n1.is_leaf) {
            if (n1.predicted_label != n2.predicted_label) return false;
        } else {
            if (n1.feature_idx != n2.feature_idx) return false;
            if (std::abs(n1.threshold - n2.threshold) > threshold_tol) return false;
            if (n1.left_child != n2.left_child) return false;
            if (n1.right_child != n2.right_child) return false;
        }
    }
    return true;
}

void DecisionTree::print_tree(std::ostream& os, int node_id, int indent) const {
    if (node_id < 0 || node_id >= static_cast<int>(nodes.size())) return;
    const auto& node = nodes[node_id];

    for (int i = 0; i < indent; ++i) os << "  ";

    if (node.is_leaf) {
        os << "[Leaf id=" << node.id << "] Pred=" << node.predicted_label
           << " (p1=" << std::fixed << std::setprecision(3) << node.proba_1
           << ", n=" << node.n_samples << " [0:" << node.n_0 << ", 1:" << node.n_1 << "])\n";
    } else {
        os << "[Node id=" << node.id << "] Split: x[" << node.feature_idx
           << "] < " << std::fixed << std::setprecision(5) << node.threshold
           << " (n=" << node.n_samples << ")\n";
        print_tree(os, node.left_child, indent + 1);
        print_tree(os, node.right_child, indent + 1);
    }
}
