# Backend Comparison Guide

This document compares the supported inference backends for benchmarking.

## Supported Backends

| Backend | Type | Strengths | Best For |
|---------|------|-----------|----------|
| **vLLM** | Python/C++ | PagedAttention, continuous batching, OpenAI API compatible | Production serving, high throughput |
| **TensorRT-LLM** | C++/Python | TensorRT optimization, FP8/INT4 quantization, Triton integration | Maximum performance on NVIDIA GPUs |
| **llama.cpp** | C/C++ | CPU/GPU hybrid, GGUF quantization, Apple Silicon support | Edge deployment, CPU inference, Mac |
| **MLC-LLM** | TVM/MLC | Compilation optimization, mobile/web deployment | Mobile, browser, heterogeneous devices |
| **TGI** | Rust/Python | HF ecosystem, containerized, enterprise features | HF model hosting, production |
| **Ollama** | Go | Easy model management, local development | Quick testing, local development |

## Quick Comparison

### Performance (Relative, 8B model on RTX 4090)

| Metric | vLLM | TensorRT-LLM | llama.cpp | MLC-LLM | TGI | Ollama |
|--------|------|--------------|-----------|---------|-----|--------|
| Throughput (tok/s) | ★★★★★ | ★★★★★ | ★★★☆☆ | ★★★★☆ | ★★★★☆ | ★★★☆☆ |
| TTFT (ms) | ★★★★★ | ★★★★★ | ★★★☆☆ | ★★★★☆ | ★★★★☆ | ★★★☆☆ |
| Memory Efficiency | ★★★★★ | ★★★★★ | ★★★★☆ | ★★★★☆ | ★★★★☆ | ★★★☆☆ |
| Quantization Support | ★★★★★ | ★★★★★ | ★★★★★ | ★★★★☆ | ★★★★☆ | ★★★★☆ |
| Ease of Use | ★★★★☆ | ★★★☆☆ | ★★★★★ | ★★★☆☆ | ★★★★☆ | ★★★★★ |
| Multi-GPU | ★★★★★ | ★★★★★ | ★★☆☆☆ | ★★★☆☆ | ★★★★☆ | ★★☆☆☆ |

### Features Matrix

| Feature | vLLM | TensorRT-LLM | llama.cpp | MLC-LLM | TGI | Ollama |
|---------|------|--------------|-----------|---------|-----|--------|
| PagedAttention | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| Continuous Batching | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| Prefix Caching | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Chunked Prefill | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| Speculative Decoding | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ |
| FP8 Quantization | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| INT4/INT8 Quantization | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| GGUF Support | ❌ | ❌ | ✅ | ❌ | ❌ | ✅ |
| AWQ/GPTQ Support | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| OpenAI API Compatible | ✅ | ✅ (via Triton) | ✅ (via server) | ❌ | ✅ | ✅ |
| Streaming | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Multi-modal | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |

## Backend Details

### vLLM

**Best for:** Production serving, high throughput, research

```bash
# Install
pip install vllm

# Run server
python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.1-8B-Instruct

# Benchmark
python -m src.benchmark --model meta-llama/Llama-3.1-8B-Instruct --backend vllm
```

**Key Features:**
- PagedAttention for memory efficiency
- Continuous batching for throughput
- Prefix caching for repeated prompts
- Chunked prefill for long contexts
- Tensor/pipeline parallelism
- FP8/INT8/INT4 (AWQ, GPTQ) quantization
- OpenAI-compatible API

**Optimization Tips:**
- Enable `--enable-prefix-caching` for repeated prompts
- Use `--enable-chunked-prefill` for long contexts
- Set `--max-model-len` appropriately
- Use `--gpu-memory-utilization 0.9` for max throughput

### TensorRT-LLM

**Best for:** Maximum NVIDIA GPU performance, FP8 quantization

```bash
# Install (via Docker recommended)
docker pull nvcr.io/nvidia/tensorrt-llm:latest

# Build engine
trtllm-build --checkpoint_dir /model --output_dir /engine --gemm_plugin float16

# Run via Triton
tritonserver --model-repository /models
```

**Key Features:**
- TensorRT optimization (kernel fusion, precision calibration)
- FP8 quantization on Hopper (H100)
- INT4/INT8 AWQ/GPTQ quantization
- In-flight batching
- PagedAttention
- Triton Inference Server integration
- Multi-GPU tensor/pipeline parallelism

**Optimization Tips:**
- Use FP8 on H100 for 2x throughput
- Build with `--gemm_plugin float16` or `fp8`
- Enable `--paged_kv_cache` for memory efficiency
- Use `--max_batch_size` to optimize kernel selection

### llama.cpp

**Best for:** CPU inference, Apple Silicon, edge deployment, GGUF models

```bash
# Install
pip install llama-cpp-python

# Or build from source for GPU acceleration
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make LLAMA_CUBLAS=1

# Run server
python -m llama_cpp.server --model model.gguf --n_gpu_layers -1

# Benchmark
python -m src.benchmark --model model.gguf --backend llamacpp
```

**Key Features:**
- Runs on CPU, CUDA, Metal, Vulkan, SYCL
- GGUF quantization (q4_k_m, q8_0, etc.)
- Low memory footprint
- Apple Silicon optimized (Metal)
- OpenAI-compatible server mode
- MMap for fast loading

**Optimization Tips:**
- Use `-ngl 99` to offload all layers to GPU
- Choose quantization: q4_k_m (balanced), q8_0 (quality), q2_k (size)
- Set `--ctx-size` for context length
- Use `--batch-size` for throughput

### MLC-LLM

**Best for:** Mobile, browser, heterogeneous deployment

```bash
# Install
pip install mlc-llm

# Or use pre-built models from HF
mlc_chat model_name --prompt "Hello"

# Python API
from mlc_llm import MLCEngine
engine = MLCEngine("model_name")
```

**Key Features:**
- TVM compilation for optimization
- Supports iOS, Android, Web (WebGPU), Windows, Linux, Mac
- Pre-quantized models on HF (q4f16_ft, q4f16_ft, etc.)
- Unified API across platforms
- Custom kernel support

**Optimization Tips:**
- Use pre-quantized models from HF (mlc-ai organization)
- Choose quantization: q4f16_ft (fast), q4f16_ft (balanced)
- Compile for target device: `--target android`, `--target webgpu`

### TGI (Text Generation Inference)

**Best for:** HF model hosting, production with enterprise features

```bash
# Run via Docker
docker run --gpus all -p 8080:80 \
  -v $HF_HOME:/data \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8B-Instruct

# Python client
from text_generation import Client
client = Client("http://localhost:8080")
```

**Key Features:**
- Optimized for HF models
- Containerized deployment
- Continuous batching
- PagedAttention
- Quantization (AWQ, GPTQ, bitsandbytes)
- Tensor/pipeline parallelism
- Prometheus metrics built-in
- Safety features (watermarking, stop sequences)

**Optimization Tips:**
- Use `--quantize` for quantization
- Set `--max-batch-total-tokens` for memory
- Use `--sharded true --num-shard N` for multi-GPU
- Enable `--cuda-graphs` for small batch optimization

### Ollama

**Best for:** Local development, quick testing, model management

```bash
# Install
curl -fsSL https://ollama.com/install.sh | sh

# Pull and run
ollama pull llama3.1:8b
ollama run llama3.1:8b

# API
curl http://localhost:11434/api/generate -d '{"model": "llama3.1:8b", "prompt": "Hello"}'
```

**Key Features:**
- Simple CLI for model management
- Modelfile for custom models
- GGUF quantization built-in
- REST API
- Cross-platform (Mac, Linux, Windows)
- GPU acceleration (CUDA, Metal, ROCm)

**Optimization Tips:**
- Use `ollama pull` with quantization tags
- Set `OLLAMA_NUM_PARALLEL` for concurrency
- Use `OLLAMA_MAX_LOADED_MODELS` for memory
- Configure `OLLAMA_FLASH_ATTENTION` for attention

## Benchmarking Methodology

### Fair Comparison Guidelines

1. **Same Hardware**: Run all backends on identical hardware
2. **Same Model**: Use same base model (or equivalent quantization)
3. **Same Input**: Use identical prompts/datasets
4. **Warmup**: Run warmup requests before measuring
5. **Concurrency**: Test at multiple concurrency levels
6. **Metrics**: Measure TTFT, TPOT, E2E latency, throughput, memory

### Standard Benchmark Config

```yaml
# configs/benchmarks.yaml
suites:
  standard:
    datasets: ["sharegpt", "humaneval", "gsm8k", "fixed_prompt"]
    backends: ["vllm", "llamacpp", "tensorrt-llm"]
    models: ["llama-3.1-8b", "mistral-7b"]
    concurrency: [1, 2, 4, 8, 16]
    max_tokens: 512
```

### Running Comparisons

```bash
# Quick comparison
./scripts/compare_backends.py --models llama-3.1-8b mistral-7b --backends vllm llamacpp tensorrt-llm

# Full suite
./scripts/run_benchmark_suite.sh standard

# Quantization comparison
QUANTIZATION=awq ./scripts/run_benchmark_suite.sh quantization
```

## Expected Results (Reference)

### Llama-3.1-8B-Instruct on RTX 4090 (24GB)

| Backend | Quant | Throughput (tok/s) | TTFT (ms) | VRAM (GB) |
|---------|-------|-------------------|-----------|-----------|
| vLLM | FP16 | ~2500 | ~45 | ~16 |
| vLLM | AWQ INT4 | ~3500 | ~35 | ~8 |
| vLLM | GPTQ INT4 | ~3300 | ~38 | ~8 |
| TensorRT-LLM | FP16 | ~2800 | ~40 | ~16 |
| TensorRT-LLM | FP8 | ~5000 | ~25 | ~10 |
| llama.cpp | q4_k_m | ~1200 | ~80 | ~6 |
| llama.cpp | q8_0 | ~900 | ~100 | ~10 |
| TGI | FP16 | ~2200 | ~50 | ~16 |
| TGI | AWQ INT4 | ~3000 | ~40 | ~8 |
| Ollama | q4_k_m | ~1100 | ~85 | ~6 |

*Results vary by hardware, driver version, and configuration.*

## Choosing a Backend

### For Production Serving
- **vLLM**: Best overall balance of performance, features, and ease of use
- **TGI**: If you need HF ecosystem integration and enterprise features
- **TensorRT-LLM**: If maximum performance on NVIDIA GPUs is critical

### For Edge/Client Deployment
- **llama.cpp**: Best for CPU, Apple Silicon, and GGUF models
- **MLC-LLM**: Best for mobile, browser, and heterogeneous targets
- **Ollama**: Easiest for local development and testing

### For Research/Experimentation
- **vLLM**: Most flexible for trying new models and techniques
- **TensorRT-LLM**: For quantization and kernel optimization research
- **llama.cpp**: For quantization algorithm research

## Troubleshooting

### Common Issues

| Issue | Backend | Solution |
|-------|---------|----------|
| OOM Error | All | Reduce batch size, max_model_len, or use quantization |
| Slow TTFT | vLLM/TGI | Enable prefix caching, reduce context length |
| Low Throughput | llama.cpp | Increase GPU layers (-ngl), use smaller quantization |
| Build Failures | TensorRT-LLM | Use Docker, check CUDA version compatibility |
| Model Not Found | Ollama/TGI | Check model name, pull from registry first |

### Debug Commands

```bash
# Check GPU memory
nvidia-smi -l 1

# Profile with NSight
nsys profile -o profile python -m src.benchmark ...

# Check backend logs
docker logs <container_id>  # For TGI/TensorRT-LLM
journalctl -u ollama  # For Ollama service
```

## Adding New Backends

To add a new backend:

1. Create `src/backends/new_backend.py` inheriting from `BaseBackend`
2. Implement required methods: `load_model`, `generate`, `get_model_info`
3. Register in `src/backends/__init__.py`
4. Add config to `configs/models.yaml` if needed
5. Add benchmark suite config to `configs/benchmarks.yaml`

See [Adding New Backend](adding_new_backend.md) for details.