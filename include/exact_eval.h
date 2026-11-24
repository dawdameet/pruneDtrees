#pragma once

#include "tree.h"
#include "dataset.h"
#include <vector>

struct Interval {
    double lower = 0.0;
    double upper = 1.0;
};

// Check if a single point (x, y) is robust against all L_infinity perturbations within radius epsilon
bool is_sample_robust(const DecisionTree& tree, const std::vector<double>& x, int true_label, double epsilon);

// Compute exact robust accuracy on the entire dataset
double compute_robust_accuracy(const DecisionTree& tree, const Dataset& data, double epsilon);
