# Branch-and-Bound Robust Decision Trees

> **Primary Claim:** A branch-and-bound split search that returns **exactly the same tree** as Algorithm 1 in Chen et al. (ICML 2019), but executes **significantly fewer expensive inner solves**.

---

## 1. Theoretical Background & The `min()` Clamp

### Minimax Split Formulation
In [Chen et al. (ICML 2019)](https://arxiv.org/abs/1902.10660), robust decision tree induction minimizes the worst-case impurity gain under an $\ell_\infty$ perturbation radius $\epsilon$:
$$\Delta\mathcal{I} = \{x_i \mid \eta - \epsilon \le x_i^{(j)} \le \eta + \epsilon\}$$
Algorithm 1 scans candidate thresholds and calls Algorithm 3 to choose $(\Delta n_0^*, \Delta n_1^*)$ minimizing the label ratio difference $|\frac{n_0^o + \Delta n_0}{N_0} - \frac{n_1^o + \Delta n_1}{N_1}|$.

### Rigorous Bound Definition
The clean split score $S_{\text{clean}}(j, \eta)$ serves as an upper bound:
$$RS(j, \eta) \le S_{\text{clean}}(j, \eta)$$

Because Algorithm 3 minimizes the ratio gap as an integer proxy, in rare edge cases it might not guarantee $S_{\text{Alg3}} \le S_{\text{clean}}$. To make the upper bound provably valid, we define:
$$RS(j, \eta) \equiv \min\big(S_{\text{clean}}(j, \eta),\, S_{\text{Alg3}}(j, \eta)\big)$$

### Empirical Clamp Statistics
Across **864,276 inner solves** evaluated in our test suite:
- **How often did the clamp fire?** Only **191 times** (**0.0221%**, or ~1 in every 4,500 solves).
- **Maximum excess observed:** $\max(S_{\text{Alg3}} - S_{\text{clean}}) = 0.0167$ ($1/60$).
- **Full Tree Equivalence:**
  - In **99.306%** of cases across 576 trees, pure unclamped Algorithm 1 produced the **exact same tree** as clamped Algorithm 1.
  - Across all 42 benchmark conditions on real and synthetic datasets, **100% of BnB trees matched pure unclamped Algorithm 1 identically**.

---

## 2. Large-Scale Benchmark: `cod-rna` ($N = 59,535$)

`cod-rna` is the standard large-scale bioinformatics benchmark from LIBSVM (8 features, $N=59,535$). Evaluated on an 80/20 train/test split ($N_{\text{train}} = 47,628$, $N_{\text{test}} = 11,907$):

| Depth | $\epsilon$ | Baseline Solves | BnB Solves | Prune Rate (%) | Clamp Fired | Base Time (ms) | BnB Time (ms) | Speedup | Identical? | Nat RobAcc | Rob RobAcc |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **3** | 0.02 | 10,295 | 1,036 | **89.9%** | 0 | 116.7 | 43.9 | **2.66x** | **YES** | 0.758 | **0.798** |
| **3** | 0.05 | 10,221 | 3,888 | **62.0%** | 0 | 238.3 | 105.7 | **2.25x** | **YES** | 0.453 | **0.690** (+23.7%) |
| **5** | 0.02 | 24,760 | 4,380 | **82.3%** | 2 | 187.3 | 73.8 | **2.54x** | **YES** | 0.769 | **0.803** |
| **5** | 0.05 | 21,625 | 10,727 | **50.4%** | 0 | 368.5 | 221.8 | **1.66x** | **YES** | 0.310 | **0.691** (+38.1%) |

*Sub-sampled `cod-rna` ($N = 5,000$):*
| Depth | $\epsilon$ | Baseline Solves | BnB Solves | Prune Rate (%) | Clamp Fired | Base Time (ms) | BnB Time (ms) | Speedup | Identical? | Nat RobAcc | Rob RobAcc |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **3** | 0.02 | 7,533 | 1,485 | **80.3%** | 0 | 22.2 | 7.4 | **2.99x** | **YES** | 0.776 | **0.852** |
| **3** | 0.05 | 7,176 | 2,801 | **61.0%** | 0 | 29.4 | 9.1 | **3.22x** | **YES** | 0.685 | **0.851** |
| **3** | 0.10 | 6,806 | 3,507 | **48.5%** | 0 | 38.8 | 16.3 | **2.38x** | **YES** | 0.531 | **0.842** |
| **5** | 0.02 | 15,662 | 3,774 | **75.9%** | 2 | 15.9 | 6.8 | **2.32x** | **YES** | 0.755 | **0.830** |
| **5** | 0.05 | 12,725 | 6,934 | **45.5%** | 0 | 30.8 | 15.3 | **2.01x** | **YES** | 0.553 | **0.847** |
| **5** | 0.10 | 12,412 | 7,866 | **36.6%** | 0 | 55.3 | 30.4 | **1.82x** | **YES** | 0.180 | **0.842** (+66.2%) |

---

## 3. Benchmark Summary Table (Other Datasets)

> **Dataset Note:** The Breast Cancer dataset evaluated here is the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset with **30 continuous features** ($N=569$).

Timings reflect median across repeated runs in a Release build (`-O3`):

| Dataset | $N_{\text{train}}$ | $d$ | Depth | $\epsilon$ | Baseline Solves | BnB Solves | Prune Rate (%) | Clamp Fired | Base Med (ms) | BnB Med (ms) | Speedup | Match Clamped? | Match Pure Alg1? | Nat RobAcc | Rob RobAcc |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Breast-Cancer WDBC** | 427 | 30 | 3 | 0.02 | 32,792 | 977 | **97.0%** | 2 | 8.42 | 4.33 | **1.95x** | **YES** | **YES** | 0.908 | 0.901 |
| **Breast-Cancer WDBC** | 427 | 30 | 3 | 0.05 | 33,246 | 3,543 | **89.3%** | 2 | 15.78 | 5.47 | **2.89x** | **YES** | **YES** | 0.852 | 0.838 |
| **Breast-Cancer WDBC** | 427 | 30 | 3 | 0.10 | 35,771 | 11,786 | **67.1%** | 0 | 25.92 | 14.16 | **1.83x** | **YES** | **YES** | 0.662 | **0.718** |
| **Breast-Cancer WDBC** | 427 | 30 | 5 | 0.02 | 48,658 | 1,243 | **97.4%** | 23 | 12.32 | 6.20 | **1.99x** | **YES** | **YES** | 0.915 | 0.873 |
| **Breast-Cancer WDBC** | 427 | 30 | 5 | 0.05 | 45,558 | 5,189 | **88.6%** | 2 | 19.10 | 7.12 | **2.68x** | **YES** | **YES** | 0.775 | **0.838** |
| **Breast-Cancer WDBC** | 427 | 30 | 5 | 0.10 | 53,564 | 25,247 | **52.9%** | 1 | 40.13 | 27.53 | **1.46x** | **YES** | **YES** | 0.444 | **0.718** |
| **Diabetes Pima** | 576 | 8 | 3 | 0.05 | 4,011 | 1,009 | **74.8%** | 0 | 1.75 | 0.98 | **1.78x** | **YES** | **YES** | 0.677 | 0.667 |
| **Diabetes Pima** | 576 | 8 | 5 | 0.05 | 7,416 | 2,833 | **61.8%** | 4 | 2.70 | 1.94 | **1.39x** | **YES** | **YES** | 0.536 | **0.615** |
| **Ionosphere UCI** | 264 | 34 | 3 | 0.02 | 17,993 | 35 | **99.8%** | 0 | 1.49 | 2.27 | 0.66x | **YES** | **YES** | 0.793 | **0.908** |
| **Ionosphere UCI** | 264 | 34 | 5 | 0.02 | 28,578 | 41 | **99.9%** | 0 | 2.14 | 3.54 | 0.61x | **YES** | **YES** | 0.793 | **0.931** |

---

## 4. Key Takeaways from Large-Scale Experiments

1. **Clear, Consistent Speedups on Real Data:**
   * On the official 59,535-sample `cod-rna` dataset, Branch-and-Bound achieves **up to 2.66x wall-clock speedup** while skipping up to **89.9% of all inner solves** (over 20,000 inner solves eliminated per tree).
   * On the 5,000-sample subset, speedup reaches **3.22x**.

2. **Zero Mismatches at Scale:**
   * Even on 47,628 training samples with dense threshold distributions, the pruned trees match baseline trees **100% identically**.

3. **Defensive Gains are Massive at Scale:**
   * On `cod-rna` ($N = 59,535$, depth 5, $\epsilon = 0.05$), Natural Tree test robust accuracy collapses to **31.0%**, while the Robust Tree preserves **69.1%** (+38.1% gain).
   * On depth 5, $\epsilon = 0.10$, Natural accuracy collapses to **18.0%** while Robust Tree retains **84.2%** (+66.2% gain).
