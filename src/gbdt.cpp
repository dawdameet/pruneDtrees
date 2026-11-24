#include "gbdt.h"
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iostream>

struct GBDTPoint {
    double val;
    double g;
    double h;
    int orig_idx;
};

struct GBDTCandidate {
    int feature_idx = -1;
    double threshold = 0.0;
    double s1 = 0.0; // Clean score
    double robust_score = 0.0;
};

static double sigmoid(double z) {
    if (z >= 20.0) return 1.0;
    if (z <= -20.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-z));
}

static bool is_cand_robust_better(const GBDTCandidate& a, const GBDTCandidate& b) {
    if (a.robust_score > b.robust_score + 1e-12) return true;
    if (b.robust_score > a.robust_score + 1e-12) return false;
    if (a.feature_idx < b.feature_idx) return true;
    if (a.feature_idx > b.feature_idx) return false;
    if (a.threshold < b.threshold - 1e-12) return true;
    if (a.threshold > b.threshold + 1e-12) return false;
    return false;
}

double RegressionTree::predict(const std::vector<double>& x) const {
    if (nodes.empty()) return 0.0;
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
    return nodes[curr].leaf_weight;
}

bool RegressionTree::is_identical(const RegressionTree& other, double tol) const {
    if (nodes.size() != other.nodes.size()) return false;
    if (root_id != other.root_id) return false;

    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n1 = nodes[i];
        const auto& n2 = other.nodes[i];
        if (n1.is_leaf != n2.is_leaf) return false;
        if (n1.is_leaf) {
            if (std::abs(n1.leaf_weight - n2.leaf_weight) > tol) return false;
        } else {
            if (n1.feature_idx != n2.feature_idx) return false;
            if (std::abs(n1.threshold - n2.threshold) > tol) return false;
            if (n1.left_child != n2.left_child) return false;
            if (n1.right_child != n2.right_child) return false;
        }
    }
    return true;
}

void RobustGBDT::fit(const Dataset& data, GBDTStats* stats) {
    if (stats) stats->reset();
    auto start_time = std::chrono::high_resolution_clock::now();

    int n = data.n_samples;
    if (n == 0) return;

    double pos_count = 0.0;
    for (int i = 0; i < n; ++i) {
        if (data.y[i] == 1) pos_count += 1.0;
    }
    double p0 = std::max(1e-4, std::min(1.0 - 1e-4, pos_count / n));
    base_score = std::log(p0 / (1.0 - p0));

    std::vector<double> raw_preds(n, base_score);
    std::vector<double> g(n, 0.0);
    std::vector<double> h(n, 0.0);

    trees.clear();
    trees.reserve(params.n_trees);

    for (int iter = 0; iter < params.n_trees; ++iter) {
        for (int i = 0; i < n; ++i) {
            double p = sigmoid(raw_preds[i]);
            g[i] = p - static_cast<double>(data.y[i]);
            h[i] = std::max(1e-6, p * (1.0 - p));
        }

        RegressionTree tree = build_tree(data, g, h, stats);

        for (int i = 0; i < n; ++i) {
            raw_preds[i] += params.learning_rate * tree.predict(data.X[i]);
        }

        trees.push_back(std::move(tree));
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    if (stats) {
        stats->fit_time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    }
}

RegressionTree RobustGBDT::build_tree(const Dataset& data, const std::vector<double>& g, const std::vector<double>& h, GBDTStats* stats) {
    RegressionTree tree;
    std::vector<int> all_indices(data.n_samples);
    for (int i = 0; i < data.n_samples; ++i) all_indices[i] = i;

    tree.root_id = build_subtree(data, all_indices, g, h, 0, tree, stats);
    return tree;
}

int RobustGBDT::build_subtree(const Dataset& data, const std::vector<int>& indices, 
                             const std::vector<double>& g, const std::vector<double>& h,
                             int depth, RegressionTree& tree, GBDTStats* stats) {
    int node_id = static_cast<int>(tree.nodes.size());
    GBDTNode node;
    node.id = node_id;
    node.n_samples = static_cast<int>(indices.size());

    double G = 0.0;
    double H = 0.0;
    for (int idx : indices) {
        G += g[idx];
        H += h[idx];
    }

    node.leaf_weight = -G / (H + params.lambda);

    if (depth >= params.max_depth || node.n_samples < params.min_samples_split || H <= 1e-6) {
        node.is_leaf = true;
        tree.nodes.push_back(node);
        return node_id;
    }

    int n = node.n_samples;
    std::vector<GBDTPoint> pts(n);
    std::vector<double> prefG(n + 1, 0.0), prefH(n + 1, 0.0);

    auto calc_score = [&](double gl, double hl, double gr, double hr) -> double {
        double term_l = (gl * gl) / (hl + params.lambda);
        double term_r = (gr * gr) / (hr + params.lambda);
        double term_p = (G * G) / (H + params.lambda);
        return 0.5 * (term_l + term_r - term_p) - params.gamma;
    };

    GBDTCandidate best_split;
    bool has_best = false;

    // Feature scanning
    for (int j = 0; j < data.n_features; ++j) {
        for (int i = 0; i < n; ++i) {
            pts[i] = {data.X[indices[i]][j], g[indices[i]], h[indices[i]], indices[i]};
        }
        std::sort(pts.begin(), pts.end(), [](const GBDTPoint& a, const GBDTPoint& b) {
            return a.val < b.val;
        });

        prefG[0] = 0.0;
        prefH[0] = 0.0;
        for (int i = 0; i < n; ++i) {
            prefG[i + 1] = prefG[i] + pts[i].g;
            prefH[i + 1] = prefH[i] + pts[i].h;
        }

        int left_ptr = 0;
        int right_ptr = 0;

        for (int m = 0; m < n - 1; ++m) {
            if (pts[m + 1].val > pts[m].val + 1e-12) {
                if (stats) stats->total_candidates++;

                double th = 0.5 * (pts[m].val + pts[m + 1].val);

                double GL = prefG[m + 1];
                double HL = prefH[m + 1];
                double GR = G - GL;
                double HR = H - HL;

                double s1 = calc_score(GL, HL, GR, HR);

                if (params.use_pruning && has_best) {
                    // Branch-and-bound bound: RS <= S1
                    GBDTCandidate theoretical_max;
                    theoretical_max.feature_idx = j;
                    theoretical_max.threshold = th;
                    theoretical_max.robust_score = s1;

                    if (!is_cand_robust_better(theoretical_max, best_split)) {
                        // Clean score s1 cannot beat best_split!
                        // Safely prune Cases 2, 3, 4 without moving pointers or evaluating S2..S4!
                        if (stats) stats->cases_pruned++;
                        continue;
                    }
                }

                // If not pruned, update moving pointers for ambiguity set
                while (left_ptr < n && pts[left_ptr].val < th - params.epsilon) left_ptr++;
                while (right_ptr < n && pts[right_ptr].val <= th + params.epsilon) right_ptr++;

                double rs = s1;
                if (left_ptr < right_ptr) {
                    if (stats) stats->four_cases_evaluated++;

                    double g_l_o = prefG[left_ptr];
                    double h_l_o = prefH[left_ptr];
                    double g_dl = prefG[m + 1] - prefG[left_ptr];
                    double h_dl = prefH[m + 1] - prefH[left_ptr];
                    double g_dr = prefG[right_ptr] - prefG[m + 1];
                    double h_dr = prefH[right_ptr] - prefH[m + 1];
                    double g_r_o = G - prefG[right_ptr];
                    double h_r_o = H - prefH[right_ptr];
                    double g_delta = g_dl + g_dr;
                    double h_delta = h_dl + h_dr;

                    // Evaluate Case 2
                    double s2 = calc_score(g_l_o, h_l_o, g_r_o + g_delta, h_r_o + h_delta);
                    if (params.use_pruning && has_best && s2 <= best_split.robust_score + 1e-12) {
                        // Early exit: RS <= s2 cannot beat best_split
                        continue;
                    }

                    // Evaluate Case 3
                    double s3 = calc_score(g_l_o + g_delta, h_l_o + h_delta, g_r_o, h_r_o);
                    if (params.use_pruning && has_best && s3 <= best_split.robust_score + 1e-12) {
                        // Early exit: RS <= s3 cannot beat best_split
                        continue;
                    }

                    // Evaluate Case 4
                    double s4 = calc_score(g_l_o + g_dr, h_l_o + h_dr, g_r_o + g_dl, h_r_o + h_dl);

                    rs = std::min({s1, s2, s3, s4});
                }

                GBDTCandidate cand;
                cand.feature_idx = j;
                cand.threshold = th;
                cand.s1 = s1;
                cand.robust_score = rs;

                if (!has_best || is_cand_robust_better(cand, best_split)) {
                    best_split = cand;
                    has_best = true;
                }
            }
        }
    }

    if (best_split.feature_idx < 0 || best_split.robust_score <= 1e-12) {
        node.is_leaf = true;
        tree.nodes.push_back(node);
        return node_id;
    }

    node.is_leaf = false;
    node.feature_idx = best_split.feature_idx;
    node.threshold = best_split.threshold;

    tree.nodes.push_back(node);

    std::vector<int> left_indices, right_indices;
    left_indices.reserve(indices.size());
    right_indices.reserve(indices.size());

    for (int idx : indices) {
        if (data.X[idx][node.feature_idx] < node.threshold) {
            left_indices.push_back(idx);
        } else {
            right_indices.push_back(idx);
        }
    }

    if (left_indices.empty() || right_indices.empty()) {
        tree.nodes[node_id].is_leaf = true;
        return node_id;
    }

    int left_child = build_subtree(data, left_indices, g, h, depth + 1, tree, stats);
    int right_child = build_subtree(data, right_indices, g, h, depth + 1, tree, stats);

    tree.nodes[node_id].left_child = left_child;
    tree.nodes[node_id].right_child = right_child;

    return node_id;
}

std::vector<double> RobustGBDT::predict_raw(const Dataset& data) const {
    std::vector<double> preds(data.n_samples, base_score);
    for (const auto& tree : trees) {
        for (int i = 0; i < data.n_samples; ++i) {
            preds[i] += params.learning_rate * tree.predict(data.X[i]);
        }
    }
    return preds;
}

std::vector<double> RobustGBDT::predict_proba(const Dataset& data) const {
    auto raw = predict_raw(data);
    std::vector<double> probas(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        probas[i] = sigmoid(raw[i]);
    }
    return probas;
}

std::vector<int> RobustGBDT::predict(const Dataset& data) const {
    auto probas = predict_proba(data);
    std::vector<int> labels(probas.size());
    for (size_t i = 0; i < probas.size(); ++i) {
        labels[i] = (probas[i] >= 0.5) ? 1 : 0;
    }
    return labels;
}

double RobustGBDT::accuracy(const Dataset& data) const {
    if (data.n_samples == 0) return 0.0;
    auto preds = predict(data);
    int correct = 0;
    for (int i = 0; i < data.n_samples; ++i) {
        if (preds[i] == data.y[i]) correct++;
    }
    return static_cast<double>(correct) / data.n_samples;
}

bool RobustGBDT::is_identical(const RobustGBDT& other, double tol) const {
    if (trees.size() != other.trees.size()) return false;
    if (std::abs(base_score - other.base_score) > tol) return false;

    for (size_t t = 0; t < trees.size(); ++t) {
        if (!trees[t].is_identical(other.trees[t], tol)) {
            return false;
        }
    }
    return true;
}
