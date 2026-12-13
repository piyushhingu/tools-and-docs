#!/bin/bash
# run_benchmark_suite.sh - Run inference benchmark suite
# Usage: ./run_benchmark_suite.sh [suite] [options]

set -euo pipefail

# Default values
SUITE="${1:-standard}"
CONFIG_FILE="${CONFIG_FILE:-configs/benchmarks.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark_results}"
MODELS_FILE="${MODELS_FILE:-configs/models.yaml}"
HARDWARE_FILE="${HARDWARE_FILE:-configs/hardware.yaml}"
BACKENDS="${BACKENDS:-}"
MODELS="${MODELS:-}"
CONCURRENCY="${CONCURRENCY:-}"
MAX_TOKENS="${MAX_TOKENS:-}"
DEVICE="${DEVICE:-auto}"
QUANTIZATION="${QUANTIZATION:-}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
PIPELINE_PARALLEL="${PIPELINE_PARALLEL:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $*"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $*"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $*"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $*"
}

# Help function
show_help() {
    cat << EOF
Usage: $0 [SUITE] [OPTIONS]

Suites:
    quick           Quick validation run (~5 min)
    standard        Standard benchmark suite (~30 min)
    comprehensive   Full benchmark suite (~2-4 hours)
    long_context    Long context benchmark suite (~1-2 hours)
    code            Code generation benchmark suite (~30 min)
    quantization    Quantization comparison suite (~1 hour)
    throughput      Maximum throughput benchmark (~30 min)
    tensor_parallel Tensor parallel scaling benchmark (~1 hour)

Options (via environment variables):
    CONFIG_FILE         Benchmark config file (default: configs/benchmarks.yaml)
    MODELS_FILE         Models config file (default: configs/models.yaml)
    HARDWARE_FILE       Hardware config file (default: configs/hardware.yaml)
    OUTPUT_DIR          Output directory (default: benchmark_results)
    BACKENDS            Comma-separated list of backends (overrides suite)
    MODELS              Comma-separated list of models (overrides suite)
    CONCURRENCY         Comma-separated concurrency values (overrides suite)
    MAX_TOKENS          Max output tokens (overrides suite)
    DEVICE              Device: auto, cuda, cpu (default: auto)
    QUANTIZATION        Quantization: none, awq, gptq, fp8, int8, int4, gguf (default: none)
    TENSOR_PARALLEL     Tensor parallel size (default: 1)
    PIPELINE_PARALLEL   Pipeline parallel size (default: 1)
    EXTRA_ARGS          Extra arguments passed to benchmark.py

Examples:
    # Run standard suite
    $0 standard

    # Run quick test with specific backends
    BACKENDS="vllm,llamacpp" $0 quick

    # Run with custom models
    MODELS="llama-3.1-8b,mistral-7b" $0 standard

    # Run quantization comparison
    QUANTIZATION=awq $0 quantization

    # Run tensor parallel scaling
    TENSOR_PARALLEL=4 $0 tensor_parallel

EOF
}

# Parse arguments
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    show_help
    exit 0
fi

# Validate suite
VALID_SUITES=("quick" "standard" "comprehensive" "long_context" "code" "quantization" "throughput" "tensor_parallel")
if [[ ! " ${VALID_SUITES[@]} " =~ " ${SUITE} " ]]; then
    log_error "Invalid suite: $SUITE"
    log_info "Valid suites: ${VALID_SUITES[*]}"
    exit 1
fi

# Check if we're in the right directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

log_info "Starting benchmark suite: $SUITE"
log_info "Project root: $PROJECT_ROOT"

# Check Python environment
if ! command -v python3 &> /dev/null; then
    log_error "python3 not found"
    exit 1
fi

# Check if benchmark module exists
if [[ ! -f "src/benchmark.py" ]]; then
    log_error "benchmark.py not found in src/"
    log_info "Make sure you're running from the inference-benchmark directory"
    exit 1
fi

# Build command
CMD=("python3" "-m" "src.benchmark" "--suite" "$SUITE")

# Add config files
CMD+=("--config" "$CONFIG_FILE")
CMD+=("--models-config" "$MODELS_FILE")
CMD+=("--hardware-config" "$HARDWARE_FILE")
CMD+=("--output-dir" "$OUTPUT_DIR")

# Add overrides
if [[ -n "$BACKENDS" ]]; then
    CMD+=("--backends" "$BACKENDS")
fi

if [[ -n "$MODELS" ]]; then
    CMD+=("--models" "$MODELS")
fi

if [[ -n "$CONCURRENCY" ]]; then
    CMD+=("--concurrency" "$CONCURRENCY")
fi

if [[ -n "$MAX_TOKENS" ]]; then
    CMD+=("--max-tokens" "$MAX_TOKENS")
fi

CMD+=("--device" "$DEVICE")
CMD+=("--quantization" "$QUANTIZATION")
CMD+=("--tensor-parallel" "$TENSOR_PARALLEL")
CMD+=("--pipeline-parallel" "$PIPELINE_PARALLEL")

if [[ -n "$EXTRA_ARGS" ]]; then
    # shellcheck disable=SC2206
    CMD+=($EXTRA_ARGS)
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

log_info "Running command: ${CMD[*]}"

# Run benchmark
start_time=$(date +%s)
if "${CMD[@]}"; then
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    log_success "Benchmark suite completed in ${duration}s"
    log_info "Results saved to: $OUTPUT_DIR"
else
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    log_error "Benchmark suite failed after ${duration}s"
    exit 1
fi