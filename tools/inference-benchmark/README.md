# LLM Inference Benchmark Tool

A comprehensive benchmarking framework for LLM inference across multiple backends, hardware configurations, and open-source benchmark tools.

## Features

- **Multi-backend support**: vLLM, TensorRT-LLM, llama.cpp, MLC-LLM, HuggingFace TGI, Ollama
- **Model deployment**: Automated model download, quantization, and server startup
- **Standard benchmarks**: ShareGPT, MT-Bench, HumanEval, GSM8K, MMLU, LongBench
- **Metrics**: TTFT, TPOT, decode latency, throughput, KV cache usage, memory, power
- **Hardware profiling**: NVIDIA Nsight Systems/Compute, nvidia-smi, DCGM, NVML
- **Distributed inference**: Multi-GPU, tensor/pipeline parallelism, dynamic batching
- **Output formats**: JSON, CSV, HTML reports, Prometheus metrics

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Benchmark a model with vLLM on single GPU
python src/benchmark.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --backend vllm \
    --dataset sharegpt \
    --num-prompts 100 \
    --output results.json

# Benchmark with TensorRT-LLM (requires TensorRT-LLM build)
python src/benchmark.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --backend tensorrt-llm \
    --quantization fp8 \
    --dataset sharegpt \
    --output results.json

# Run with hardware profiling
python src/benchmark.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --backend vllm \
    --profile nsight \
    --output results.json
```

## Directory Structure

```
inference-benchmark/
├── src/
│   ├── benchmark.py          # Main entry point
│   ├── backends/             # Backend implementations
│   │   ├── vllm_backend.py
│   │   ├── tensorrt_llm_backend.py
│   │   ├── llamacpp_backend.py
│   │   ├── mlc_llm_backend.py
│   │   └── base_backend.py
│   ├── datasets/             # Benchmark datasets
│   │   ├── sharegpt.py
│   │   ├── mt_bench.py
│   │   ├── humaneval.py
│   │   └── base_dataset.py
│   ├── metrics/              # Metrics collection
│   │   ├── latency.py
│   │   ├── throughput.py
│   │   ├── memory.py
│   │   ├── kv_cache.py
│   │   └── profiler.py
│   ├── deployment/           # Model deployment
│   │   ├── model_downloader.py
│   │   ├── quantizer.py
│   │   └── server_manager.py
│   └── reporting/            # Report generation
│       ├── json_reporter.py
│       ├── html_reporter.py
│       └── prometheus_exporter.py
├── configs/
│   ├── models.yaml           # Model configurations
│   ├── hardware.yaml         # Hardware profiles
│   └── benchmarks.yaml       # Benchmark configurations
├── benchmarks/
│   └── standard_suites.yaml  # Predefined benchmark suites
├── scripts/
│   ├── run_benchmark_suite.sh
│   ├── compare_backends.py
│   └── profile_kv_cache.py
└── docs/
    ├── backend_comparison.md
    ├── hardware_setup.md
    └── adding_new_backend.md
```

## Supported Backends

| Backend | Status | Quantization | Multi-GPU | KV Cache Mgmt |
|---------|--------|--------------|-----------|---------------|
| vLLM | ✅ | AWQ, GPTQ, FP8, INT8 | Tensor/Pipeline | PagedAttention |
| TensorRT-LLM | ✅ | FP8, INT4, INT8 | Tensor/Pipeline | Custom |
| llama.cpp | ✅ | GGUF (q4_k_m, q8_0, etc.) | Limited | llama.cpp native |
| MLC-LLM | ✅ | INT4, FP16 | Multi-device | TVM runtime |
| HuggingFace TGI | ✅ | bitsandbytes | Tensor/Pipeline | PagedAttention |
| Ollama | ✅ | GGUF | Single | Native |

## Benchmark Datasets

| Dataset | Task Type | Size | Use Case |
|---------|-----------|------|----------|
| ShareGPT | Conversation | 50K+ | Chat latency/throughput |
| MT-Bench | Multi-turn chat | 80 | Quality + latency |
| HumanEval | Code generation | 164 | Code perf |
| GSM8K | Reasoning | 1.3K | Math reasoning |
| MMLU | Knowledge | 14K | General knowledge |
| LongBench | Long context | 6 tasks | Context scaling |
| RULER | Synthetic long | Configurable | Needle-in-haystack |

## Metrics Collected

### Latency Metrics
- **TTFT** (Time to First Token): Pre-fill latency
- **TPOT** (Time Per Output Token): Decode latency
- **E2E Latency**: End-to-end request latency
- **Percentiles**: P50, P90, P95, P99

### Throughput Metrics
- **Request throughput**: Requests/second
- **Token throughput**: Tokens/second (prefill + decode)
- **Decode throughput**: Output tokens/second

### System Metrics
- **GPU Memory**: Allocated, reserved, peak
- **KV Cache**: Usage, fragmentation, hit rate
- **GPU Utilization**: SM, memory, tensor core
- **Power**: GPU power draw (via NVML)
- **Temperature**: GPU thermal throttling

### Profiling (Optional)
- **Nsight Systems**: Timeline, kernel launches, CPU/GPU correlation
- **Nsight Compute**: Kernel-level occupancy, memory throughput
- **DCGM**: Cluster-level metrics
- **Custom NVML**: Real-time sampling

## Configuration

### Model Config (`configs/models.yaml`)
```yaml
models:
  llama-3.1-8b-instruct:
    hf_id: "meta-llama/Llama-3.1-8B-Instruct"
    context_length: 131072
    quantization:
      - none
      - awq
      - gptq
      - fp8
    backends: [vllm, tensorrt-llm, llamacpp, mlc-llm]
```

### Hardware Profile (`configs/hardware.yaml`)
```yaml
hardware:
  h100-80gb:
    gpus: 8
    vram_per_gpu: 80
    nvlink: true
    tensor_cores: 4th_gen
    fp8_support: true
  a100-80gb:
    gpus: 8
    vram_per_gpu: 80
    nvlink: true
    tensor_cores: 3rd_gen
  rtx-4090:
    gpus: 1
    vram_per_gpu: 24
    tensor_cores: 4th_gen
```

## Output Format

```json
{
  "metadata": {
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "backend": "vllm",
    "hardware": "h100-80gb",
    "timestamp": "2025-01-15T10:30:00Z",
    "config": { ... }
  },
  "latency": {
    "ttft": { "mean": 45.2, "p50": 42.1, "p90": 68.3, "p99": 125.4 },
    "tpot": { "mean": 12.8, "p50": 11.5, "p90": 18.2, "p99": 35.1 },
    "e2e": { "mean": 234.5, "p50": 210.3, "p90": 380.2, "p99": 650.1 }
  },
  "throughput": {
    "requests_per_sec": 12.4,
    "tokens_per_sec": 2840,
    "decode_tokens_per_sec": 2200
  },
  "system": {
    "gpu_memory_peak_gb": 14.2,
    "kv_cache_peak_gb": 8.5,
    "gpu_util_mean": 78.5,
    "power_mean_w": 350
  },
  "profiling": {
    "nsight_trace": "traces/benchmark_20250115_103000.qdstrm"
  }
}
```

## Hardware Profiling Integration

### NVIDIA Nsight Systems
```bash
# Auto-capture trace during benchmark
python src/benchmark.py --profile nsight --nsight-duration 60
```

### NVIDIA Nsight Compute
```bash
# Kernel-level analysis for specific kernels
python src/benchmark.py --profile ncu --ncu-kernels "gemm,flash_attn"
```

### Continuous Monitoring
```bash
# Background NVML sampling
python src/benchmark.py --monitor-interval 100ms --output results.json
```

## Adding New Backends

See `docs/adding_new_backend.md` for implementation guide.

## CI/CD Integration

```yaml
# .github/workflows/benchmark.yml
- name: Run Benchmark Suite
  run: |
    python scripts/run_benchmark_suite.py \
      --suite nightly \
      --backends vllm,tensorrt-llm \
      --models llama-3.1-8b,qwen-2.5-7b \
      --output-dir artifacts/
```

## License

MIT License