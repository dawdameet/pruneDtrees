#pragma once

#include "dataset.h"
#include <vector>
#include <iostream>

struct Node {
    int id = -1;
    bool is_leaf = false;
    int feature_idx = -1;
    double threshold = 0.0;
    int left_child = -1;
    int right_child = -1;
    int predicted_label = 0;
    double proba_1 = 0.0;
    int n_samples = 0;
    int n_0 = 0;
    int n_1 = 0;
};

class DecisionTree {
public:
    std::vector<Node> nodes;
    int root_id = 0;
    int max_depth = 5;
    int min_samples_split = 2;

    int predict(const std::vector<double>& x) const;
    double predict_proba(const std::vector<double>& x) const;

    double accuracy(const Dataset& data) const;
    bool is_identical(const DecisionTree& other, double threshold_tol = 1e-7) const;
    void print_tree(std::ostream& os = std::cout, int node_id = 0, int indent = 0) const;
};
