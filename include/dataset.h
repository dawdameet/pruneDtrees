#pragma once

#include <vector>
#include <string>
#include <utility>

struct Dataset {
    int n_samples = 0;
    int n_features = 0;
    std::vector<std::vector<double>> X; // [n_samples][n_features]
    std::vector<int> y;                 // [n_samples], binary: 0 or 1

    void normalize_features();

    static Dataset load_csv(const std::string& path, int label_col = -1);
    static Dataset load_libsvm(const std::string& path);
    static Dataset generate_synthetic(int n, int d, double noise = 0.05, unsigned int seed = 42);
    static Dataset generate_tie_heavy(int n, int d, int cardinality = 3, unsigned int seed = 42);

    std::pair<Dataset, Dataset> train_test_split(double test_ratio = 0.2, unsigned int seed = 42) const;
};
