Here is the full plan. The goal is one claim you can prove or kill: **a branch-and-bound split search that returns exactly the same tree as the paper's Algorithm 1, but does fewer expensive inner solves.**

## 1. Pin down the target
You are working on single classification trees with Gini (or info gain) under an L∞ budget ε, with features normalized to [0,1]. Forests and boosting come later, only if this works. Write the one-sentence claim at the top of your README before coding anything, so the project can't drift.

## 2. Build the baseline (Alg 1 + Alg 3)
Implement the paper's robust split search in C++ with no pruning. For each feature, sort the points. For each candidate threshold η (midpoints between consecutive values), do the following:
- Find the ambiguity set, the points within ±ε of η. Two moving pointers over the sorted array keep this O(1) amortized.
- Keep prefix counts per class, so the certainly-left and certainly-right counts are O(1) lookups.
- Run Alg 3 to choose how many label-0 and label-1 points from the ambiguity set to push left, so that n₀/N₀ and n₁/N₁ end up as close as possible.
- Compute the score on that perturbed split.

Take the best (feature, threshold) pair, split, and recurse. Make tie-breaking deterministic (for example, lowest feature index, then lowest threshold). Without that, you can't compare trees across implementations.

## 3. Handle one subtlety before adding pruning
Alg 3 minimizes the *ratio gap*, which is a proxy for minimizing the score. It isn't guaranteed to land at or below the clean score in every integer edge case. Your pruning bound, RS ≤ S₁, only holds if the robust score is truly ≤ the clean score. The fix is to define your robust score as **min(clean score, Alg 3's perturbed score)**. This is a small, honest deviation from the paper, and you should state it in the writeup. It makes the bound exactly valid.

## 4. Add the branch-and-bound
1. For all candidates, compute the clean score. This is cheap and incremental.
2. Sort the candidates by clean score, descending.
3. Run the robust inner solve in that order, tracking the best robust score so far.
4. Stop when the next candidate's clean score is below the best robust score. Nothing after it can win.

Be careful with ties. Pruning on `<` versus `≤` can change which tree you return, so pick the rule that matches your tie-breaking order. Count every inner solve you skip, because that number is your main metric.

## 5. Prove correctness
This step matters more than speed. On many random and real datasets, with several ε values and depths, assert that the pruned tree is **structurally identical** to the baseline tree (same features, thresholds and leaves). A single mismatch means a bug or a bad bound, and you need to find out which before benchmarking anything.

## 6. Measure robustness exactly
For a single tree you don't need the paper's MILP attack. A point is robust if no leaf with a different label is reachable inside its ε-box, which a traversal can check exactly. Report clean accuracy, robust accuracy, and for context the same numbers for a natural (ε=0) tree.

## 7. Benchmark
Use the paper's small datasets (breast-cancer, diabetes, ionosphere) and a couple of larger ones from LIBSVM (cod-rna, ijcnn1). Report wall time, number of inner solves, and fraction pruned, as a function of ε, dataset size and depth. Expect the bound to loosen as ε grows, so the ε sweep is your most interesting plot. Compare against the unpruned baseline, and optionally their repo for sanity.

## 8. Decide in advance what counts as success
- **Same trees and a large prune rate:** push to GitHub with a short writeup and plots.
- **Same trees and little pruning at useful ε:** write up *why* the bound is loose. That is still a real, shareable result.
- **Trees differ:** debug, since this is almost always the tie rule or the bound in step 3.

## Suggested schedule
- Day 1: set up the repo and write the claim, then implement the natural tree.
- Days 2-3: robust baseline (steps 2 and 6).
- Day 4: pruning and the identical-tree tests (steps 3-5).
- Days 5-6: benchmarks and plots.
- Day 7: README and writeup.

Want me to start with a C++ skeleton for the baseline, covering the sorted-scan structure, prefix counts, and the Alg 3 routine?