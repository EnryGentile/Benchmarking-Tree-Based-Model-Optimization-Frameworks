# Benchmarking-Tree-Based-Model-Optimization-Frameworks
Benchmark comparing two notable tree-based model optimization frameworks—Hummingbird (on CPU and GPU) and FIL (on GPU)—using ablation studies on latency, throughput, and memory usage.

Comparative Benchmarking: Random Forest Inference (Scikit-Learn vs. Hummingbird vs. NVIDIA FIL)
This repository contains the scripts, experimental data, and visualizations for a benchmarking study on Random Forest inference performance, comparing CPU-based execution (Scikit-Learn) against hardware-accelerated backends on CPU and GPU (Hummingbird and NVIDIA FIL).

📁 Repository Structure (lavoro/)
scripts/: Python scripts for synthetic dataset generation, perfect dense tree construction, isolated subprocess benchmarking, statistical aggregation, and plotting.

results/: Raw and aggregated .csv files recording latency, throughput, hardware/GPU telemetry, and estimated vs. native memory footprint metrics across backends.

datasets/: Datasets used for model training and inference evaluation.

plots/: Generated charts comparing backends across structural and feature discriminants (max_depth, n_estimators, and n_features), percentage scaling changes, and diagnostics.

Note on legacy plots: Plots with the tipo_1 suffix reflect an earlier setup in which Hummingbird on GPU transferred input batches (X_test) over the PCIe bus on every inference iteration.

🧪 Ablation Experiments
The ablation study evaluates inference behavior across perfect binary decision trees (max_depth == d, n_leaves == 2^d, node_count == 2^(d+1) - 1) in isolated subprocesses on a WSL2 environment with an NVIDIA RTX 3070 GPU:

Parameter Grid: Sweeps combinations of tree depth (max_depth), ensemble size (n_estimators), and feature counts (n_features, e.g., 32, 256, 2048, 4096) within configured memory budgets.

Multi-Dataset Replication (N = 30): Runs training and inference across 30 distinct datasets per configuration to improve statistical reliability and inspect variance/dispersion across runs.

GPU Residency & Execution: Keeps models and test tensors resident on the GPU across timed inference iterations to avoid repeated host-to-device transfer overhead during measurement loops, while capturing conversion time, latency percentiles, throughput (samples/s), and CPU/GPU telemetry.

Native vs. Estimated Memory Footprint: Compares heuristic model size estimates (BYTES_PER_NODE) against native tensor/parameter/buffer sizes (Hummingbird / PyTorch) and allocator/model memory measurements (NVIDIA FIL).

🚀 Usage
Make sure you are in the project directory and have your virtual environment activated before running the benchmarking or plotting scripts in scripts/:

Bash
# Run isolated ablation benchmark
python scripts/benchmark_dense_ablation_isolated.py

# Generate comparison and percentage-scaling plots
python scripts/plot_ablation_2.py
🚧 Work in Progress: Quantized Models Analysis
Planned and ongoing extensions to the benchmark suite include:

Quantized Inference Evaluation: Extending the comparison to quantized Random Forest / tree-based representations (e.g., lower-precision weights/activations or quantized backends where supported).

Accuracy vs. Speed Trade-offs: Measuring prediction agreement/accuracy alongside latency and throughput changes relative to unquantized baselines.

Memory & Bandwidth Impact: Comparing theoretical memory savings against actual native footprint and throughput/latency scaling across max_depth, n_estimators, and n_features.
