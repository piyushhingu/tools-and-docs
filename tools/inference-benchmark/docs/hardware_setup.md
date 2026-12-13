# Hardware Setup Guide

This guide covers hardware requirements, GPU configuration, and optimization for inference benchmarking.

## GPU Requirements

### Minimum Requirements

| Model Size | Precision | Minimum VRAM | Recommended VRAM |
|------------|-----------|--------------|------------------|
| 1B-3B | FP16 | 6 GB | 8 GB |
| 7B | FP16 | 16 GB | 24 GB |
| 7B | INT4 | 6 GB | 8 GB |
| 13B-14B | FP16 | 32 GB | 48 GB |
| 13B-14B | INT4 | 10 GB | 16 GB |
| 32B | FP16 | 80 GB | 96 GB (2x) |
| 32B | INT4 | 20 GB | 24 GB |
| 70B | FP16 | 160 GB | 192 GB (4x) |
| 70B | INT4 | 40 GB | 48 GB (2x) |

### Recommended GPUs by Use Case

#### Consumer GPUs (GeForce RTX)

| GPU | VRAM | Best For | Notes |
|-----|------|----------|-------|
| RTX 3060 12GB | 12 GB | 7B INT4, 3B FP16 | Best value for entry |
| RTX 3080 10GB | 10 GB | 7B INT4 | Limited by 10GB |
| RTX 3090 24GB | 24 GB | 7B FP16, 13B INT4, 32B INT4 | Great used option |
| RTX 4070 12GB | 12 GB | 7B INT4, 3B FP16 | Efficient, newer arch |
| RTX 4080 16GB | 16 GB | 7B FP16, 13B INT4 | Good mid-range |
| **RTX 4090 24GB** | 24 GB | **7B FP16, 13B FP16, 32B INT4, 70B INT4** | **Best consumer** |

#### Data Center GPUs

| GPU | VRAM | Best For | Notes |
|-----|------|----------|-------|
| A10G 24GB | 24 GB | Cloud inference, 7B FP16 | AWS g5 instances |
| L4 24GB | 24 GB | Cost-effective inference, FP8 | GCP/AWS, low power |
| A100 40GB | 40 GB | 13B FP16, 32B INT4 | Training + inference |
| **A100 80GB** | 80 GB | **32B FP16, 70B INT4, multi-GPU** | **Standard DC** |
| L40S 48GB | 48 GB | 32B FP16, 70B INT4 | Inference optimized |
| **H100 80GB** | 80 GB | **70B FP16, FP8, max perf** | **Flagship** |
| H100 NVL 94GB | 94 GB | 70B FP16, 100B+ models | NVLink optimized |

### Multi-GPU Configurations

#### Tensor Parallelism (Recommended for Inference)

| Config | Total VRAM | Max Model (FP16) | Max Model (INT4) | Interconnect |
|--------|------------|------------------|------------------|--------------|
| 2x RTX 3090 | 48 GB | 13B | 70B | PCIe 4.0 |
| 2x RTX 4090 | 48 GB | 13B | 70B | PCIe 4.0 |
| 4x RTX 3090 | 96 GB | 32B | 70B+ | PCIe 4.0 |
| 4x RTX 4090 | 96 GB | 32B | 70B+ | PCIe 4.0 |
| 4x A100 80GB | 320 GB | 70B | - | NVLink 3.0 |
| 8x A100 80GB | 640 GB | 100B+ | - | NVLink 3.0 |
| 8x H100 80GB | 640 GB | 100B+ FP8 | - | NVLink 4.0 |

**Note:** Consumer GPUs use PCIe for inter-GPU communication, which is slower than NVLink. For tensor parallelism, 2-4 GPUs is practical; beyond that, NVLink is strongly recommended.

#### Pipeline Parallelism

Use for models that don't fit in tensor parallel:
- Splits model layers across GPUs sequentially
- Higher latency but supports larger models
- Requires pipeline schedule optimization

## CPU Requirements

### For llama.cpp / CPU Inference

| CPU | Cores/Threads | AVX-512 | AMX | Best For |
|-----|---------------|---------|-----|----------|
| Ryzen 9 7950X | 16/32 | ✅ | ❌ | Best consumer CPU inference |
| Core i9-13900K | 24/32 (8P+16E) | ❌ | ❌ | Good hybrid performance |
| Core i9-14900K | 24/32 (8P+16E) | ❌ | ❌ | Slightly better than 13900K |
| Xeon Platinum 8480+ | 56/112 | ✅ | ✅ | Server, max throughput |
| EPYC 9654 | 96/192 | ✅ | ❌ | High core count server |
| Apple M3 Max | 16/16 | N/A | N/A | Unified memory, Metal |

### CPU Optimization

```bash
# llama.cpp CPU threads
# Set to physical cores (not hyperthreads)
export OMP_NUM_THREADS=16  # For 16-core CPU

# NUMA awareness (Linux)
numactl --cpunodebind=0 --membind=0 ./llama-cli ...

# Intel AMX (Xeon Sapphire Rapids+)
# Requires oneDNN and proper kernel
export ONEDNN_MAX_CPU_ISA=AMX
```

## Memory Requirements

### System RAM

| Use Case | Minimum | Recommended |
|----------|---------|-------------|
| 7B model loading | 16 GB | 32 GB |
| 13B-32B model loading | 32 GB | 64 GB |
| 70B+ model loading | 64 GB | 128 GB+ |
| Multi-GPU (8x) | 128 GB | 256 GB+ |

**Rule of thumb:** System RAM ≥ 2x total GPU VRAM for model loading and OS overhead.

### Storage

- **NVMe SSD required** for model storage (50-500 GB per model)
- Avoid HDDs for model loading (10x slower)
- Consider RAID 0 for large model repositories

## Software Setup

### NVIDIA Driver & CUDA

```bash
# Check versions
nvidia-smi
nvcc --version

# Recommended versions (2024)
# Driver: 550+ (for Blackwell/Hopper support)
# CUDA: 12.4+ (for latest features)
# cuDNN: 9.2+

# Install CUDA toolkit
# Ubuntu/Debian:
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cuda-toolkit-12-4

# Verify
nvcc --version  # Should show 12.4+
```

### PyTorch with CUDA

```bash
# Install PyTorch matching your CUDA version
# CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only (for llama.cpp)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Backend-Specific Setup

#### vLLM
```bash
# Standard install
pip install vllm

# With flash attention (recommended)
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu124

# Development install
git clone https://github.com/vllm-project/vllm
cd vllm
pip install -e .
```

#### TensorRT-LLM
```bash
# Use Docker (recommended)
docker pull nvcr.io/nvidia/tensorrt-llm:latest

# Or build from source (complex)
git clone -b release/0.11 https://github.com/NVIDIA/TensorRT-LLM
cd TensorRT-LLM
docker build -t tensorrt-llm -f docker/Dockerfile .
```

#### llama.cpp
```bash
# Python bindings (CPU)
pip install llama-cpp-python

# With CUDA (Linux)
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python

# With Metal (macOS)
CMAKE_ARGS="-DLLAMA_METAL=on" pip install llama-cpp-python

# With Vulkan (cross-platform)
CMAKE_ARGS="-DLLAMA_VULKAN=on" pip install llama-cpp-python

# Build from source for maximum optimization
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make LLAMA_CUBLAS=1 LLAMA_CUDA_F16=1 -j$(nproc)
```

#### MLC-LLM
```bash
# Install
pip install mlc-llm -f https://mlc-llm.github.io/mlc-llm/wheels.html

# Or with TVM
pip install mlc-llm tvm -f https://mlc-llm.github.io/mlc-llm/wheels.html
```

#### TGI
```bash
# Docker (only supported deployment)
docker pull ghcr.io/huggingface/text-generation-inference:latest

# Python client
pip install text-generation
```

#### Ollama
```bash
# Linux
curl -fsSL https://ollama.com/install.sh | sh

# macOS
brew install ollama

# Windows
# Download from https://ollama.com/download

# Start service
ollama serve  # Run in background
```

## GPU Configuration

### CUDA_VISIBLE_DEVICES

```bash
# Use specific GPUs
export CUDA_VISIBLE_DEVICES=0,1  # Use GPU 0 and 1

# In Python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
```

### GPU Memory Management

```bash
# vLLM: Set memory utilization
# --gpu-memory-utilization 0.9  # Use 90% of VRAM

# PyTorch: Set memory fraction
import torch
torch.cuda.set_per_process_memory_fraction(0.9)

# Prevent memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### NVIDIA Persistence Mode

```bash
# Enable persistence mode (reduces driver init latency)
sudo nvidia-smi -pm 1

# Set GPU clocks (optional, for consistent benchmarking)
sudo nvidia-smi -lgc 1500,1500  # Lock clocks
sudo nvidia-smi -rgc  # Reset to default
```

### MIG (Multi-Instance GPU) - A100/H100 Only

```bash
# Enable MIG
sudo nvidia-smi -mig 1

# Create instances (example: 7x 10GB on A100 80GB)
sudo nvidia-smi mig -cgi 19 -C  # 1g.10gb profile
sudo nvidia-smi mig -cci -gi <gpu_instance_id>

# Use in containers
docker run --gpus 'device=0,mig=0' ...
```

## Benchmarking Hardware Checklist

### Pre-Benchmark Verification

```bash
#!/bin/bash
# hardware_check.sh

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv

echo -e "\n=== CUDA Version ==="
nvcc --version

echo -e "\n=== PyTorch CUDA ==="
python -c "import torch; print(f'CUDA: {torch.version.cuda}'); print(f'GPUs: {torch.cuda.device_count()}'); [print(f'  GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"

echo -e "\n=== System Memory ==="
free -h

echo -e "\n=== CPU Info ==="
lscpu | grep -E "Model name|CPU\(s\)|Thread|Core|NUMA"

echo -e "\n=== Disk Speed ==="
# Test NVMe speed
sudo fio --name=seqread --rw=read --direct=1 --ioengine=libaio --bs=1M --size=1G --numjobs=1 --runtime=30 --group_reporting --filename=/mnt/nvme/test.fio 2>/dev/null | grep -E "READ|bw="

echo -e "\n=== NUMA Topology ==="
numactl --hardware 2>/dev/null || echo "numactl not installed"
```

### Thermal & Power Monitoring

```bash
# Monitor during benchmark
nvidia-smi dmon -s pucvmt -d 1 -o T

# Or use nvidia-smi with loop
watch -n 1 nvidia-smi

# Power limits
nvidia-smi -pl 350  # Set power limit (W)
```

## Cloud GPU Instances

### AWS

| Instance | GPU | VRAM | vCPU | RAM | Network | Best For |
|----------|-----|------|------|-----|---------|----------|
| g5.xlarge | 1x A10G | 24 GB | 4 | 16 GB | 10 Gbps | Small models |
| g5.12xlarge | 4x A10G | 96 GB | 48 | 192 GB | 25 Gbps | Medium models |
| p4d.24xlarge | 8x A100 | 320 GB | 96 | 1152 GB | 400 Gbps | Large models |
| p5.48xlarge | 8x H100 | 640 GB | 192 | 2048 GB | 3200 Gbps | Max performance |

### GCP

| Instance | GPU | VRAM | vCPU | RAM | Best For |
|----------|-----|------|------|-----|----------|
| L4 GPU | 1x L4 | 24 GB | 12 | 96 GB | Cost-effective |
| A100 40GB | 1x A100 | 40 GB | 12 | 85 GB | Medium |
| A100 80GB | 1x A100 | 80 GB | 24 | 170 GB | Large |
| H100 80GB | 1x H100 | 80 GB | 24 | 170 GB | Max perf |

### Azure

| Instance | GPU | VRAM | vCPU | RAM | Best For |
|----------|-----|------|------|-----|----------|
| ND96asr_v4 | 8x A100 | 320 GB | 96 | 900 GB | Training/Inference |
| ND96isr_H100_v5 | 8x H100 | 640 GB | 192 | 1900 GB | Flagship |

## Troubleshooting

### Common Hardware Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| CUDA OOM | Model too large | Use quantization, tensor parallel, or larger GPU |
| Slow performance | Thermal throttling | Check temps, improve cooling, reduce power limit |
| Low GPU utilization | CPU bottleneck | Increase batch size, use more data workers |
| PCIe bandwidth limit | Multi-GPU on consumer | Use NVLink GPUs, or reduce tensor parallel |
| Driver mismatch | CUDA/driver version | Reinstall matching driver/CUDA |

### Diagnostic Commands

```bash
# GPU health
nvidia-smi -q -d TEMPERATURE,POWER,CLOCK,MEMORY

# PCIe topology
nvidia-smi topo -m

# NVLink status
nvidia-smi nvlink -s

# DCGM (Data Center GPU Manager) - detailed metrics
docker run -d --gpus all --name dcgm nvcr.io/nvidia/k8s/dcgm:3.1.6-1-ubuntu22.04
docker exec dcgm dcgmi dmon -e 1001,1002,1003,1004,1005,1006,1007,1008,1009,1010

# Bandwidth test
# p2pBandwidthLatencyTest (from CUDA samples)
```

## Optimization Checklist

- [ ] Latest NVIDIA driver (550+)
- [ ] CUDA 12.4+ installed
- [ ] Persistence mode enabled (`nvidia-smi -pm 1`)
- [ ] Adequate cooling (GPU < 83°C under load)
- [ ] Power limit set appropriately
- [ ] NVMe storage for models
- [ ] System RAM ≥ 2x GPU VRAM
- [ ] CPU not bottlenecking (check utilization)
- [ ] NUMA configured correctly (multi-socket)
- [ ] Docker configured for GPU access (if using containers)

## Reference Configurations

See `configs/hardware.yaml` for detailed hardware specifications and `configs/models.yaml` for model-to-hardware mapping.