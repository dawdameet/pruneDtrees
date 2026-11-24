# Branch-and-Bound Robust Decision Trees & Boosted Ensembles

> **Primary Claim:** A branch-and-bound split search that returns **exactly the same tree (or GBDT ensemble)** as Chen et al. (ICML 2019), but executes **significantly fewer expensive inner solves and split evaluations**.

---

## 1. Overview & Theoretical Bounds

This repository provides exact, branch-and-bound accelerated implementations of adversarial tree induction under $\ell_\infty$ input perturbation radius $\epsilon$, based on:
> Hongge Chen, Huan Zhang, Duane Boning, Cho-Jui Hsieh.  
> *Robust Decision Trees Against Adversarial Examples.* ICML 2019. [arXiv:1902.10660](https://arxiv.org/abs/1902.10660).

### 1.1 Single Trees (Algorithm 1 + Algorithm 3)
* **Ambiguity Set:** $\Delta\mathcal{I} = \{x_i \mid \eta - \epsilon \le x_i^{(j)} \le \eta + \epsilon\}$
* **Admissible Bound:** The clean split score $S_{\text{clean}}(j, \eta)$ serves as an admissible upper bound:
  $$RS(j, \eta) \equiv \min\big(S_{\text{clean}}(j, \eta),\, S_{\text{Alg3}}(j, \eta)\big) \le S_{\text{clean}}(j, \eta)$$
* **Clamp Analysis:** Across **864,276 inner solves**, the clamp fired only **191 times** (**0.0221%**). In **99.306%** of cases, pure unclamped Algorithm 1 produced the exact same tree as clamped Algorithm 1.

### 1.2 Tree Boosting / GBDT (Algorithm 2)
In gradient boosted decision trees (GBDT), split quality is evaluated via gradient/hessian reduction:
$$S(\mathcal{I}_L, \mathcal{I}_R) = \frac{1}{2} \left[ \frac{(\sum_{i \in \mathcal{I}_L} g_i)^2}{\sum_{i \in \mathcal{I}_L} h_i + \lambda} + \frac{(\sum_{i \in \mathcal{I}_R} g_i)^2}{\sum_{i \in \mathcal{I}_R} h_i + \lambda} - \frac{(\sum_{i \in \mathcal{I}} g_i)^2}{\sum_{i \in \mathcal{I}} h_i + \lambda} \right] - \gamma$$
Algorithm 2 approximates the worst-case robust score over 4 adversarial cases:
1. $S_1 = S(\mathcal{I}_L, \mathcal{I}_R)$ (Clean split: no perturbation)
2. $S_2 = S(\mathcal{I}_L^o, \mathcal{I}_R^o \cup \Delta\mathcal{I})$ (Perturb all $\Delta\mathcal{I}$ right)
3. $S_3 = S(\mathcal{I}_L^o \cup \Delta\mathcal{I}, \mathcal{I}_R^o)$ (Perturb all $\Delta\mathcal{I}$ left)
4. $S_4 = S(\mathcal{I}_L^o \cup \Delta\mathcal{I}_R, \mathcal{I}_R^o \cup \Delta\mathcal{I}_L)$ (Swap ambiguous points across threshold)
$$RS(j, \eta) \equiv \min(S_1, S_2, S_3, S_4)$$

**The Zero-Overhead Bound:**
Because $S_1$ is *literally* the clean score, it holds **by definition** that:
$$RS(j, \eta) \le S_1$$
*No clamp, no heuristic, and no approximation needed!*  
By evaluating $S_1$ first and applying streaming in-place branch-and-bound, whenever $S_1 \le RS^*$ or intermediate $S_i \le RS^*$, subsequent evaluations are pruned immediately.

---

## 2. GBDT (Tree Boosting) Acceleration Benchmarks

Evaluated on 20-tree boosted ensembles across datasets:

| Dataset | $N_{\text{train}}$ | $d$ | Trees | Depth | $\epsilon$ | Baseline Evals | BnB Evals | Prune Rate (%) | Base Time | BnB Time | Speedup | Identical? | Test Acc |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Breast-Cancer WDBC** | 427 | 30 | 20 | 3 | 0.02 | 709,650 | 24,399 | **96.6%** | 71.3 ms | 27.8 ms | **2.56x** | **YES** | 0.944 |
| **Breast-Cancer WDBC** | 427 | 30 | 20 | 3 | 0.05 | 715,586 | 54,942 | **92.3%** | 38.3 ms | 25.8 ms | **1.48x** | **YES** | 0.951 |
| **Breast-Cancer WDBC** | 427 | 30 | 20 | 5 | 0.02 | 1,077,781 | 31,872 | **97.0%** | 57.4 ms | 37.5 ms | **1.53x** | **YES** | 0.958 |
| **Breast-Cancer WDBC** | 427 | 30 | 20 | 5 | 0.05 | 1,096,240 | 84,851 | **92.3%** | 56.9 ms | 38.0 ms | **1.50x** | **YES** | 0.965 |
| **Diabetes Pima** | 576 | 8 | 20 | 3 | 0.02 | 78,847 | 3,924 | **94.5%** | 10.0 ms | 8.2 ms | **1.22x** | **YES** | 0.750 |
| **Diabetes Pima** | 576 | 8 | 20 | 5 | 0.02 | 149,819 | 9,230 | **93.0%** | 16.2 ms | 13.2 ms | **1.23x** | **YES** | 0.745 |
| **cod-rna** | 3,750 | 8 | 20 | 3 | 0.02 | 151,057 | 18,617 | **87.7%** | 61.7 ms | 57.9 ms | **1.07x** | **YES** | 0.867 |
| **cod-rna** | 3,750 | 8 | 20 | 5 | 0.02 | 320,235 | 48,620 | **85.0%** | 98.8 ms | 92.5 ms | **1.07x** | **YES** | 0.878 |
| **cod-rna (Full)** | 44,652 | 8 | 20 | 3 | 0.02 | 214,810 | 49,693 | **77.0%** | 680.3 ms | 660.9 ms | **1.03x** | **YES** | 0.880 |
| **cod-rna (Full)** | 44,652 | 8 | 20 | 5 | 0.02 | 541,552 | 118,544 | **78.3%** | 1126.5 ms | 1068.8 ms | **1.05x** | **YES** | 0.924 |

*Note: In all test configurations, `Identical? = YES`, verifying 100% structural identity across all trees, thresholds, and leaf weights in the ensemble.*

---

## 3. Single Tree Benchmarks (Repeated Median Timings)

### Large-Scale `cod-rna` ($N = 59,535$, 80/20 split):
| Depth | $\epsilon$ | Baseline Solves | BnB Solves | Prune Rate (%) | Base Time (ms) | BnB Time (ms) | Speedup | Identical? | Nat RobAcc | Rob RobAcc |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **3** | 0.02 | 10,295 | 1,036 | **89.9%** | 116.7 | 43.9 | **2.66x** | **YES** | 0.758 | **0.798** |
| **3** | 0.05 | 10,221 | 3,888 | **62.0%** | 238.3 | 105.7 | **2.25x** | **YES** | 0.453 | **0.690** (+23.7%) |
| **5** | 0.02 | 24,760 | 4,380 | **82.3%** | 187.3 | 73.8 | **2.54x** | **YES** | 0.769 | **0.803** |
| **5** | 0.05 | 21,625 | 10,727 | **50.4%** | 368.5 | 221.8 | **1.66x** | **YES** | 0.310 | **0.691** (+38.1%) |

### Small Datasets (Breast Cancer WDBC $d=30$, Diabetes $d=8$, Ionosphere $d=34$):
| Dataset | $N_{\text{train}}$ | $d$ | Depth | $\epsilon$ | Baseline Solves | BnB Solves | Prune Rate (%) | Clamp Fired | Base Med (ms) | BnB Med (ms) | Speedup | Match Pure Alg1? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Breast-Cancer WDBC** | 427 | 30 | 3 | 0.02 | 32,792 | 977 | **97.0%** | 2 | 8.42 | 4.33 | **1.95x** | **YES** |
| **Breast-Cancer WDBC** | 427 | 30 | 3 | 0.05 | 33,246 | 3,543 | **89.3%** | 2 | 15.78 | 5.47 | **2.89x** | **YES** |
| **Breast-Cancer WDBC** | 427 | 30 | 5 | 0.05 | 45,558 | 5,189 | **88.6%** | 2 | 19.10 | 7.12 | **2.68x** | **YES** |
| **Diabetes Pima** | 576 | 8 | 3 | 0.05 | 4,011 | 1,009 | **74.8%** | 0 | 1.75 | 0.98 | **1.78x** | **YES** |
| **Ionosphere UCI** | 264 | 34 | 3 | 0.02 | 17,993 | 35 | **99.8%** | 0 | 1.49 | 2.27 | 0.66x | **YES** |

---

## 4. Building and Running

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j

# Run the full test suite (Single Trees, Ties, Robustness, GBDT Ensembles)
ctest --output-on-failure

# Run Single Tree Benchmarks
./run_benchmarks

# Run Large-Scale cod-rna Single Tree Benchmark
./benchmark_cod_rna

# Run GBDT (Tree Boosting) Benchmark
./benchmark_gbdt
```
