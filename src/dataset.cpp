#include "dataset.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <random>
#include <cmath>

void Dataset::normalize_features() {
    if (n_samples == 0 || n_features == 0) return;

    for (int j = 0; j < n_features; ++j) {
        double min_val = X[0][j];
        double max_val = X[0][j];
        for (int i = 1; i < n_samples; ++i) {
            min_val = std::min(min_val, X[i][j]);
            max_val = std::max(max_val, X[i][j]);
        }

        double range = max_val - min_val;
        for (int i = 0; i < n_samples; ++i) {
            if (range > 1e-12) {
                X[i][j] = (X[i][j] - min_val) / range;
            } else {
                X[i][j] = 0.0;
            }
            X[i][j] = std::max(0.0, std::min(1.0, X[i][j]));
        }
    }
}

Dataset Dataset::load_csv(const std::string& path, int label_col) {
    Dataset data;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open CSV file: " << path << std::endl;
        return data;
    }

    std::string line;
    if (!std::getline(file, line)) return data;

    bool is_header = false;
    for (char c : line) {
        if (std::isalpha(c)) {
            is_header = true;
            break;
        }
    }

    std::vector<std::string> lines;
    if (!is_header) {
        lines.push_back(line);
    }
    while (std::getline(file, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }

    if (lines.empty()) return data;

    std::stringstream ss(lines[0]);
    std::string token;
    int col_count = 0;
    while (std::getline(ss, token, ',')) {
        col_count++;
    }

    int actual_label_col = (label_col < 0) ? (col_count - 1) : label_col;
    data.n_features = col_count - 1;
    data.n_samples = static_cast<int>(lines.size());
    data.X.resize(data.n_samples, std::vector<double>(data.n_features, 0.0));
    data.y.resize(data.n_samples, 0);

    for (size_t i = 0; i < lines.size(); ++i) {
        std::stringstream line_ss(lines[i]);
        int col = 0;
        int feat_idx = 0;
        while (std::getline(line_ss, token, ',')) {
            double val = 0.0;
            try {
                val = std::stod(token);
            } catch (...) {
                val = 0.0;
            }
            if (col == actual_label_col) {
                data.y[i] = (val > 0.5) ? 1 : 0;
            } else {
                if (feat_idx < data.n_features) {
                    data.X[i][feat_idx++] = val;
                }
            }
            col++;
        }
    }

    data.normalize_features();
    return data;
}

Dataset Dataset::load_libsvm(const std::string& path) {
    Dataset data;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open LIBSVM file: " << path << std::endl;
        return data;
    }

    std::string line;
    std::vector<std::string> lines;
    int max_feat_idx = 0;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        lines.push_back(line);

        std::stringstream ss(line);
        std::string label_str;
        ss >> label_str;
        std::string pair_str;
        while (ss >> pair_str) {
            size_t colon_pos = pair_str.find(':');
            if (colon_pos != std::string::npos) {
                int feat_idx = std::stoi(pair_str.substr(0, colon_pos));
                max_feat_idx = std::max(max_feat_idx, feat_idx);
            }
        }
    }

    data.n_samples = static_cast<int>(lines.size());
    data.n_features = max_feat_idx;
    data.X.resize(data.n_samples, std::vector<double>(data.n_features, 0.0));
    data.y.resize(data.n_samples, 0);

    for (int i = 0; i < data.n_samples; ++i) {
        std::stringstream ss(lines[i]);
        std::string label_str;
        ss >> label_str;
        int label_val = std::stoi(label_str);
        data.y[i] = (label_val > 0) ? 1 : 0;

        std::string pair_str;
        while (ss >> pair_str) {
            size_t colon_pos = pair_str.find(':');
            if (colon_pos != std::string::npos) {
                int feat_idx = std::stoi(pair_str.substr(0, colon_pos)) - 1;
                double val = std::stod(pair_str.substr(colon_pos + 1));
                if (feat_idx >= 0 && feat_idx < data.n_features) {
                    data.X[i][feat_idx] = val;
                }
            }
        }
    }

    data.normalize_features();
    return data;
}

Dataset Dataset::generate_synthetic(int n, int d, double noise, unsigned int seed) {
    Dataset data;
    data.n_samples = n;
    data.n_features = d;
    data.X.resize(n, std::vector<double>(d, 0.0));
    data.y.resize(n, 0);

    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::bernoulli_distribution noise_dist(noise);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            data.X[i][j] = dist(gen);
        }

        double sum_sq = 0.0;
        int active_feats = std::min(d, 3);
        for (int j = 0; j < active_feats; ++j) {
            double diff = data.X[i][j] - 0.5;
            sum_sq += diff * diff;
        }

        int label = (sum_sq < 0.15) ? 1 : 0;
        if (noise_dist(gen)) {
            label = 1 - label;
        }
        data.y[i] = label;
    }

    return data;
}

Dataset Dataset::generate_tie_heavy(int n, int d, int cardinality, unsigned int seed) {
    Dataset data;
    data.n_samples = n;
    data.n_features = d;
    data.X.resize(n, std::vector<double>(d, 0.0));
    data.y.resize(n, 0);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> cat_dist(0, std::max(1, cardinality - 1));

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            data.X[i][j] = static_cast<double>(cat_dist(gen));
        }

        // Intentionally create duplicate columns and constant columns
        if (d >= 4) {
            data.X[i][2] = data.X[i][1]; // Feature 2 is identical copy of Feature 1
            data.X[i][3] = 0.0;          // Feature 3 is constant 0
        }

        // Parity / majority label
        int sum_val = 0;
        for (int j = 0; j < std::min(d, 3); ++j) {
            sum_val += static_cast<int>(data.X[i][j]);
        }
        data.y[i] = (sum_val % 2 == 0) ? 1 : 0;
    }

    data.normalize_features();
    return data;
}

std::pair<Dataset, Dataset> Dataset::train_test_split(double test_ratio, unsigned int seed) const {
    std::vector<int> indices(n_samples);
    for (int i = 0; i < n_samples; ++i) indices[i] = i;

    std::mt19937 gen(seed);
    std::shuffle(indices.begin(), indices.end(), gen);

    int test_size = static_cast<int>(n_samples * test_ratio);
    int train_size = n_samples - test_size;

    Dataset train, test;
    train.n_samples = train_size;
    train.n_features = n_features;
    train.X.resize(train_size, std::vector<double>(n_features));
    train.y.resize(train_size);

    test.n_samples = test_size;
    test.n_features = n_features;
    test.X.resize(test_size, std::vector<double>(n_features));
    test.y.resize(test_size);

    for (int i = 0; i < train_size; ++i) {
        train.X[i] = X[indices[i]];
        train.y[i] = y[indices[i]];
    }

    for (int i = 0; i < test_size; ++i) {
        test.X[i] = X[indices[train_size + i]];
        test.y[i] = y[indices[train_size + i]];
    }

    return {train, test};
}
