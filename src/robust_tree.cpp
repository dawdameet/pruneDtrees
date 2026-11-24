#include "robust_tree.h"
#include <algorithm>
#include <chrono>

struct NodePoint {
    double val;
    int y;
    int orig_idx;
};

struct CandidateRecord {
    int feature_idx;
    double threshold;
    double clean_score;
    int n0_clean;
    int n1_clean;
    int n0_o;
    int n1_o;
    int delta_0;
    int delta_1;
    double robust_score = 0.0;
};

static bool is_record_clean_better(const CandidateRecord& a, const CandidateRecord& b) {
    if (a.clean_score > b.clean_score + 1e-12) return true;
    if (b.clean_score > a.clean_score + 1e-12) return false;
    if (a.feature_idx < b.feature_idx) return true;
    if (a.feature_idx > b.feature_idx) return false;
    if (a.threshold < b.threshold - 1e-12) return true;
    if (a.threshold > b.threshold + 1e-12) return false;
    return false;
}

DecisionTree RobustTreeTrainer::train(const Dataset& data, SearchStats* stats) const {
    if (stats) stats->reset();
    auto start_time = std::chrono::high_resolution_clock::now();

    DecisionTree tree;
    tree.max_depth = max_depth;
    tree.min_samples_split = min_samples_split;

    std::vector<int> all_indices(data.n_samples);
    for (int i = 0; i < data.n_samples; ++i) all_indices[i] = i;

    tree.root_id = build_subtree(data, all_indices, 0, tree, stats);

    auto end_time = std::chrono::high_resolution_clock::now();
    if (stats) {
        stats->time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    }
    return tree;
}

int RobustTreeTrainer::build_subtree(const Dataset& data, const std::vector<int>& indices, int depth, DecisionTree& tree, SearchStats* stats) const {
    int node_id = static_cast<int>(tree.nodes.size());
    Node node;
    node.id = node_id;
    node.n_samples = static_cast<int>(indices.size());

    int n0 = 0, n1 = 0;
    for (int idx : indices) {
        if (data.y[idx] == 0) n0++;
        else n1++;
    }
    node.n_0 = n0;
    node.n_1 = n1;
    node.predicted_label = (n1 >= n0) ? 1 : 0;
    node.proba_1 = (node.n_samples > 0) ? (static_cast<double>(n1) / node.n_samples) : 0.5;

    // Check leaf stopping conditions
    if (n0 == 0 || n1 == 0 || depth >= max_depth || node.n_samples < min_samples_split) {
        node.is_leaf = true;
        tree.nodes.push_back(node);
        return node_id;
    }

    SplitCandidate best_split;
    if (method == SplitMethod::NATURAL) {
        best_split = find_best_split_natural(data, indices, n0, n1, stats);
    } else if (method == SplitMethod::UNPRUNED_ROBUST) {
        best_split = find_best_split_unpruned(data, indices, n0, n1, stats);
    } else {
        best_split = find_best_split_bnb(data, indices, n0, n1, stats);
    }

    double score = (method == SplitMethod::NATURAL) ? best_split.clean_score : best_split.robust_score;
    if (best_split.feature_idx < 0 || score <= 1e-12) {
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

    int left_child = build_subtree(data, left_indices, depth + 1, tree, stats);
    int right_child = build_subtree(data, right_indices, depth + 1, tree, stats);

    tree.nodes[node_id].left_child = left_child;
    tree.nodes[node_id].right_child = right_child;

    return node_id;
}

SplitCandidate RobustTreeTrainer::find_best_split_natural(const Dataset& data, const std::vector<int>& indices, int N0, int N1, SearchStats* stats) const {
    SplitCandidate best_cand;
    bool has_best = false;

    int n = static_cast<int>(indices.size());
    std::vector<NodePoint> pts(n);

    for (int j = 0; j < data.n_features; ++j) {
        for (int i = 0; i < n; ++i) {
            pts[i] = {data.X[indices[i]][j], data.y[indices[i]], indices[i]};
        }
        std::sort(pts.begin(), pts.end(), [](const NodePoint& a, const NodePoint& b) {
            return a.val < b.val;
        });

        int n0_left = 0, n1_left = 0;
        for (int m = 0; m < n - 1; ++m) {
            if (pts[m].y == 0) n0_left++;
            else n1_left++;

            if (pts[m + 1].val > pts[m].val + 1e-12) {
                if (stats) stats->total_candidates++;

                double th = 0.5 * (pts[m].val + pts[m + 1].val);
                double gain = compute_gini_gain(n0_left, n1_left, N0, N1);

                SplitCandidate cand;
                cand.feature_idx = j;
                cand.threshold = th;
                cand.clean_score = gain;
                cand.robust_score = gain;
                cand.n0_left = n0_left;
                cand.n1_left = n1_left;

                if (!has_best || is_split_better(cand, best_cand)) {
                    best_cand = cand;
                    has_best = true;
                }
            }
        }
    }
    return best_cand;
}

SplitCandidate RobustTreeTrainer::find_best_split_unpruned(const Dataset& data, const std::vector<int>& indices, int N0, int N1, SearchStats* stats) const {
    SplitCandidate best_cand;
    bool has_best = false;

    int n = static_cast<int>(indices.size());
    std::vector<NodePoint> pts(n);
    std::vector<int> pref0(n + 1, 0), pref1(n + 1, 0);

    for (int j = 0; j < data.n_features; ++j) {
        for (int i = 0; i < n; ++i) {
            pts[i] = {data.X[indices[i]][j], data.y[indices[i]], indices[i]};
        }
        std::sort(pts.begin(), pts.end(), [](const NodePoint& a, const NodePoint& b) {
            return a.val < b.val;
        });

        pref0[0] = 0;
        pref1[0] = 0;
        for (int i = 0; i < n; ++i) {
            pref0[i + 1] = pref0[i] + (pts[i].y == 0 ? 1 : 0);
            pref1[i + 1] = pref1[i] + (pts[i].y == 1 ? 1 : 0);
        }

        int left_ptr = 0;
        int right_ptr = 0;

        for (int m = 0; m < n - 1; ++m) {
            if (pts[m + 1].val > pts[m].val + 1e-12) {
                if (stats) stats->total_candidates++;

                double th = 0.5 * (pts[m].val + pts[m + 1].val);

                // Clean score
                int n0_clean = pref0[m + 1];
                int n1_clean = pref1[m + 1];
                double clean_score = compute_gini_gain(n0_clean, n1_clean, N0, N1);

                // Ambiguity set
                while (left_ptr < n && pts[left_ptr].val < th - epsilon) {
                    left_ptr++;
                }
                while (right_ptr < n && pts[right_ptr].val <= th + epsilon) {
                    right_ptr++;
                }

                int n0_o = pref0[left_ptr];
                int n1_o = pref1[left_ptr];
                int delta_0 = pref0[right_ptr] - pref0[left_ptr];
                int delta_1 = pref1[right_ptr] - pref1[left_ptr];

                // Inner solve
                if (stats) stats->inner_solves_called++;

                double robust_score = clean_score;
                if (delta_0 > 0 || delta_1 > 0) {
                    auto [dn0, dn1] = solve_alg3(N0, N1, n0_o, n1_o, delta_0, delta_1);
                    double score_alg3 = compute_gini_gain(n0_o + dn0, n1_o + dn1, N0, N1);

                    if (use_clamp) {
                        if (score_alg3 > clean_score + 1e-12) {
                            if (stats) {
                                stats->clamp_fired_count++;
                                stats->max_clamp_diff = std::max(stats->max_clamp_diff, score_alg3 - clean_score);
                            }
                            robust_score = clean_score;
                        } else {
                            robust_score = score_alg3;
                        }
                    } else {
                        robust_score = score_alg3;
                    }
                }

                SplitCandidate cand;
                cand.feature_idx = j;
                cand.threshold = th;
                cand.clean_score = clean_score;
                cand.robust_score = robust_score;
                cand.n0_left = n0_clean;
                cand.n1_left = n1_clean;

                if (!has_best || is_split_better(cand, best_cand)) {
                    best_cand = cand;
                    has_best = true;
                }
            }
        }
    }
    return best_cand;
}

SplitCandidate RobustTreeTrainer::find_best_split_bnb(const Dataset& data, const std::vector<int>& indices, int N0, int N1, SearchStats* stats) const {
    int n = static_cast<int>(indices.size());
    std::vector<NodePoint> pts(n);
    std::vector<int> pref0(n + 1, 0), pref1(n + 1, 0);

    std::vector<CandidateRecord> candidates;
    candidates.reserve(data.n_features * (n > 1 ? (n - 1) : 1));

    // Phase 1: Fast scan to collect all candidate thresholds and their clean bounds
    for (int j = 0; j < data.n_features; ++j) {
        for (int i = 0; i < n; ++i) {
            pts[i] = {data.X[indices[i]][j], data.y[indices[i]], indices[i]};
        }
        std::sort(pts.begin(), pts.end(), [](const NodePoint& a, const NodePoint& b) {
            return a.val < b.val;
        });

        pref0[0] = 0;
        pref1[0] = 0;
        for (int i = 0; i < n; ++i) {
            pref0[i + 1] = pref0[i] + (pts[i].y == 0 ? 1 : 0);
            pref1[i + 1] = pref1[i] + (pts[i].y == 1 ? 1 : 0);
        }

        int left_ptr = 0;
        int right_ptr = 0;

        for (int m = 0; m < n - 1; ++m) {
            if (pts[m + 1].val > pts[m].val + 1e-12) {
                double th = 0.5 * (pts[m].val + pts[m + 1].val);
                int n0_clean = pref0[m + 1];
                int n1_clean = pref1[m + 1];
                double clean_score = compute_gini_gain(n0_clean, n1_clean, N0, N1);

                while (left_ptr < n && pts[left_ptr].val < th - epsilon) {
                    left_ptr++;
                }
                while (right_ptr < n && pts[right_ptr].val <= th + epsilon) {
                    right_ptr++;
                }

                CandidateRecord rec;
                rec.feature_idx = j;
                rec.threshold = th;
                rec.clean_score = clean_score;
                rec.n0_clean = n0_clean;
                rec.n1_clean = n1_clean;
                rec.n0_o = pref0[left_ptr];
                rec.n1_o = pref1[left_ptr];
                rec.delta_0 = pref0[right_ptr] - pref0[left_ptr];
                rec.delta_1 = pref1[right_ptr] - pref1[left_ptr];
                candidates.push_back(rec);
            }
        }
    }

    if (stats) stats->total_candidates += candidates.size();
    if (candidates.empty()) return SplitCandidate();

    // Phase 2: Sort candidate splits descending by clean score
    std::sort(candidates.begin(), candidates.end(), is_record_clean_better);

    // Phase 3: Branch-and-bound evaluation
    SplitCandidate best_cand;
    bool has_best = false;

    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& rec = candidates[i];

        if (has_best) {
            SplitCandidate theoretical_best;
            theoretical_best.feature_idx = rec.feature_idx;
            theoretical_best.threshold = rec.threshold;
            theoretical_best.robust_score = rec.clean_score;

            if (!is_split_better(theoretical_best, best_cand)) {
                if (stats) stats->inner_solves_pruned += (candidates.size() - i);
                break;
            }
        }

        // Inner solve
        if (stats) stats->inner_solves_called++;

        double robust_score = rec.clean_score;
        if (rec.delta_0 > 0 || rec.delta_1 > 0) {
            auto [dn0, dn1] = solve_alg3(N0, N1, rec.n0_o, rec.n1_o, rec.delta_0, rec.delta_1);
            double score_alg3 = compute_gini_gain(rec.n0_o + dn0, rec.n1_o + dn1, N0, N1);

            if (use_clamp) {
                if (score_alg3 > rec.clean_score + 1e-12) {
                    if (stats) {
                        stats->clamp_fired_count++;
                        stats->max_clamp_diff = std::max(stats->max_clamp_diff, score_alg3 - rec.clean_score);
                    }
                    robust_score = rec.clean_score;
                } else {
                    robust_score = score_alg3;
                }
            } else {
                robust_score = score_alg3;
            }
        }

        SplitCandidate cand;
        cand.feature_idx = rec.feature_idx;
        cand.threshold = rec.threshold;
        cand.clean_score = rec.clean_score;
        cand.robust_score = robust_score;
        cand.n0_left = rec.n0_clean;
        cand.n1_left = rec.n1_clean;

        if (!has_best || is_split_better(cand, best_cand)) {
            best_cand = cand;
            has_best = true;
        }
    }

    return best_cand;
}
