#!/usr/bin/env python3
"""
Runs the C++ benchmark binary, collects the output, and saves structured results.
"""

import subprocess
import re
import csv
import os

def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bench_bin = os.path.join(root_dir, 'build', 'run_benchmarks')
    
    if not os.path.exists(bench_bin):
        print(f"Error: binary {bench_bin} not found. Please build first.")
        return

    print("Running benchmarks...")
    proc = subprocess.run([bench_bin], cwd=root_dir, capture_output=True, text=True)
    output = proc.stdout

    # | Dataset | N | d | Depth | eps | Baseline Solves | BnB Solves | Prune Rate | Clamp Fired | Base Med(ms) | BnB Med(ms) | Speedup | Match Clamped? | Match Pure Alg1? | Nat RobAcc | Rob RobAcc |
    pattern = r"\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d\.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d\.]+)%\s*\|\s*(\d+)\s*\|\s*([\d\.]+)\s*\|\s*([\d\.]+)\s*\|\s*([\d\.]+)x\s*\|\s*(\w+)\s*\|\s*(\w+)\s*\|\s*([\d\.]+)\s*\|\s*([\d\.]+)\s*\|"
    
    matches = re.findall(pattern, output)
    if not matches:
        print("Could not find table rows in benchmark output.")
        return

    csv_path = os.path.join(root_dir, 'benchmark_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset", "N", "d", "Depth", "Epsilon", 
            "Baseline_Solves", "BnB_Solves", "Prune_Rate_Pct", "Clamp_Fired",
            "Base_Median_ms", "BnB_Median_ms", "Speedup", 
            "Match_Clamped", "Match_Pure_Alg1", "Natural_RobAcc", "Robust_RobAcc"
        ])
        for row in matches:
            writer.writerow(row)

    print(f"Parsed {len(matches)} benchmark records.")
    print(f"Saved results to {csv_path}")

if __name__ == '__main__':
    main()
