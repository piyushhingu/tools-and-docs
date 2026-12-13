"""Live Dashboard for LLM Inference Benchmark - Real-time monitoring and visualization."""

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Callable
from collections import defaultdict, deque
import uuid

from aiohttp import web, WSMsgType
from aiohttp.web import middleware

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Use lazy imports to avoid circular dependency
def _import_benchmark():
    from benchmark import BenchmarkConfig, BenchmarkRunner
    return BenchmarkConfig, BenchmarkRunner

def _import_backends():
    from backends import get_backend, BaseBackend, BackendConfig
    return get_backend, BaseBackend, BackendConfig

def _import_datasets():
    from datasets import get_dataset, BaseDataset
    return get_dataset, BaseDataset

def _import_metrics():
    from metrics import MetricsCollector, LatencyMetrics, ThroughputMetrics
    return MetricsCollector, LatencyMetrics, ThroughputMetrics

def _import_deployment():
    from deployment import ModelDownloader, Quantizer, ServerManager
    return ModelDownloader, Quantizer, ServerManager

logger = logging.getLogger(__name__)


@dataclass
class DashboardConfig:
    """Configuration for the live dashboard."""
    host: str = "0.0.0.0"
    port: int = 8080
    static_dir: Optional[Path] = None
    results_dir: Path = Path.cwd() / "benchmark_results"
    max_history_points: int = 1000
    update_interval_ms: int = 500
    enable_cors: bool = True


@dataclass
class BenchmarkStatus:
    """Current status of a benchmark run."""
    run_id: str
    model: str
    backend: str
    dataset: str
    status: str  # pending, running, completed, failed, cancelled
    progress: float = 0.0
    current_prompt: int = 0
    total_prompts: int = 0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LiveMetrics:
    """Real-time metrics for the dashboard."""
    timestamp: float
    run_id: str
    # Latency
    ttft_current: float = 0.0
    ttft_mean: float = 0.0
    ttft_p50: float = 0.0
    ttft_p90: float = 0.0
    ttft_p99: float = 0.0
    tpot_current: float = 0.0
    tpot_mean: float = 0.0
    tpot_p50: float = 0.0
    tpot_p90: float = 0.0
    tpot_p99: float = 0.0
    e2e_current: float = 0.0
    e2e_mean: float = 0.0
    # Throughput
    requests_per_sec: float = 0.0
    tokens_per_sec: float = 0.0
    # Memory
    gpu_memory_used_gb: float = 0.0
    gpu_memory_peak_gb: float = 0.0
    cpu_memory_used_gb: float = 0.0
    cpu_memory_peak_gb: float = 0.0
    # KV Cache
    kv_cache_used_gb: float = 0.0
    kv_cache_hit_rate: float = 0.0
    # System
    gpu_utilization: float = 0.0
    gpu_temperature: float = 0.0
    gpu_power_watts: float = 0.0
    cpu_utilization: float = 0.0


class MetricsHistory:
    """Stores historical metrics for charting."""

    def __init__(self, max_points: int = 1000):
        self.max_points = max_points
        self.data: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_points))

    def add(self, metrics: LiveMetrics):
        """Add a metrics snapshot."""
        ts = metrics.timestamp
        self.data["timestamp"].append(ts)

        # Latency
        self.data["ttft_current"].append(metrics.ttft_current)
        self.data["ttft_mean"].append(metrics.ttft_mean)
        self.data["ttft_p50"].append(metrics.ttft_p50)
        self.data["ttft_p90"].append(metrics.ttft_p90)
        self.data["ttft_p99"].append(metrics.ttft_p99)
        self.data["tpot_current"].append(metrics.tpot_current)
        self.data["tpot_mean"].append(metrics.tpot_mean)
        self.data["tpot_p50"].append(metrics.tpot_p50)
        self.data["tpot_p90"].append(metrics.tpot_p90)
        self.data["tpot_p99"].append(metrics.tpot_p99)
        self.data["e2e_current"].append(metrics.e2e_current)
        self.data["e2e_mean"].append(metrics.e2e_mean)

        # Throughput
        self.data["requests_per_sec"].append(metrics.requests_per_sec)
        self.data["tokens_per_sec"].append(metrics.tokens_per_sec)

        # Memory
        self.data["gpu_memory_used_gb"].append(metrics.gpu_memory_used_gb)
        self.data["gpu_memory_peak_gb"].append(metrics.gpu_memory_peak_gb)
        self.data["cpu_memory_used_gb"].append(metrics.cpu_memory_used_gb)

        # KV Cache
        self.data["kv_cache_used_gb"].append(metrics.kv_cache_used_gb)
        self.data["kv_cache_hit_rate"].append(metrics.kv_cache_hit_rate)

        # System
        self.data["gpu_utilization"].append(metrics.gpu_utilization)
        self.data["gpu_temperature"].append(metrics.gpu_temperature)
        self.data["gpu_power_watts"].append(metrics.gpu_power_watts)
        self.data["cpu_utilization"].append(metrics.cpu_utilization)

    def get_series(self, key: str, last_n: Optional[int] = None) -> List[float]:
        """Get a time series for a metric."""
        if key not in self.data:
            return []
        data = list(self.data[key])
        if last_n:
            return data[-last_n:]
        return data

    def get_timestamps(self, last_n: Optional[int] = None) -> List[float]:
        """Get timestamps."""
        return self.get_series("timestamp", last_n)

    def to_dict(self, last_n: Optional[int] = None) -> Dict[str, List[float]]:
        """Export all series as dict."""
        return {k: self.get_series(k, last_n) for k in self.data.keys()}


class DashboardServer:
    """Main dashboard server with WebSocket support."""

    def __init__(self, config: DashboardConfig):
        self.config = config
        self.app = web.Application(middlewares=[self._cors_middleware] if config.enable_cors else [])
        self.results_dir = config.results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # State
        self.current_run: Optional[BenchmarkRunner] = None
        self.current_status: Optional[BenchmarkStatus] = None
        self.metrics_history = MetricsHistory(config.max_history_points)
        self.websockets: Set[web.WebSocketResponse] = set()
        self.benchmark_task: Optional[asyncio.Task] = None
        self.monitoring_task: Optional[asyncio.Task] = None
        self.run_id: Optional[str] = None

        # Available configurations
        self.models_config: Dict[str, Any] = {}
        self.hardware_config: Dict[str, Any] = {}
        self.benchmarks_config: Dict[str, Any] = {}

        self._load_configs()
        self._setup_routes()

    def _load_configs(self):
        """Load model, hardware, and benchmark configurations."""
        config_dir = Path(__file__).parent.parent.parent / "configs"

        # Models - convert list to dict keyed by name
        models_path = config_dir / "models.yaml"
        if models_path.exists():
            import yaml
            with open(models_path) as f:
                models_data = yaml.safe_load(f) or {}
                models_list = models_data.get("models", [])
                if isinstance(models_list, list):
                    self.models_config = {"models": {m["name"]: m for m in models_list if "name" in m}}
                else:
                    self.models_config = models_data

        # Hardware - convert list to dict keyed by name
        hw_path = config_dir / "hardware.yaml"
        if hw_path.exists():
            import yaml
            with open(hw_path) as f:
                hw_data = yaml.safe_load(f) or {}
                hw_list = hw_data.get("hardware", [])
                if isinstance(hw_list, list):
                    self.hardware_config = {"hardware": {m["name"]: m for m in hw_list if "name" in m}}
                else:
                    self.hardware_config = hw_data

        # Benchmarks - convert list to dict keyed by name
        bench_path = config_dir / "benchmarks.yaml"
        if bench_path.exists():
            import yaml
            with open(bench_path) as f:
                bench_data = yaml.safe_load(f) or {}
                bench_list = bench_data.get("benchmarks", [])
                if isinstance(bench_list, list):
                    self.benchmarks_config = {"benchmarks": {m["name"]: m for m in bench_list if "name" in m}}
                else:
                    self.benchmarks_config = bench_data

    def _setup_routes(self):
        """Setup HTTP routes."""
        # Static files
        if self.config.static_dir and self.config.static_dir.exists():
            self.app.router.add_static("/static", self.config.static_dir)

        # API routes
        self.app.router.add_get("/", self.index_handler)
        self.app.router.add_get("/api/config", self.config_handler)
        self.app.router.add_get("/api/status", self.status_handler)
        self.app.router.add_get("/api/history", self.history_handler)
        self.app.router.add_get("/api/results", self.results_handler)
        self.app.router.add_get("/api/results/{run_id}", self.result_detail_handler)
        self.app.router.add_get("/api/error/{run_id}", self.error_detail_handler)
        self.app.router.add_get("/api/environment", self.environment_handler)
        self.app.router.add_post("/api/environment/install", self.install_backend_handler)
        self.app.router.add_post("/api/benchmark/start", self.start_benchmark_handler)
        self.app.router.add_post("/api/benchmark/stop", self.stop_benchmark_handler)
        self.app.router.add_get("/ws", self.websocket_handler)

    @middleware
    async def _cors_middleware(self, request, handler):
        """CORS middleware for cross-origin requests."""
        if request.method == "OPTIONS":
            return web.Response()
        response = await handler(request)
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    async def index_handler(self, request):
        """Serve the main dashboard HTML."""
        html = self._get_dashboard_html()
        return web.Response(text=html, content_type="text/html")

    async def config_handler(self, request):
        """Return available configurations."""
        return web.json_response({
            "models": self.models_config.get("models", {}),
            "hardware": self.hardware_config.get("hardware", {}),
            "benchmarks": self.benchmarks_config.get("benchmarks", {}),
            "backends": ["vllm", "tensorrt-llm", "llamacpp", "mlc-llm", "tgi", "ollama"],
            "datasets": ["sharegpt", "mt-bench", "humaneval", "gsm8k", "mmlu", "longbench", "ruler"],
            "quantization": ["none", "awq", "gptq", "fp8", "int8", "int4", "gguf-q4_k_m", "gguf-q8_0"],
        })

    async def status_handler(self, request):
        """Return current benchmark status."""
        if not self.current_status:
            return web.json_response({"status": "idle", "run_id": None})

        return web.json_response(asdict(self.current_status))

    async def history_handler(self, request):
        """Return metrics history for charting."""
        last_n = request.query.get("last_n")
        last_n = int(last_n) if last_n else None
        return web.json_response(self.metrics_history.to_dict(last_n))

    async def results_handler(self, request):
        """List all benchmark results."""
        results = []
        for result_file in self.results_dir.glob("*.json"):
            try:
                with open(result_file) as f:
                    data = json.load(f)
                    results.append({
                        "run_id": data.get("metadata", {}).get("run_id", result_file.stem),
                        "model": data.get("metadata", {}).get("model"),
                        "backend": data.get("metadata", {}).get("backend"),
                        "dataset": data.get("metadata", {}).get("dataset"),
                        "timestamp": data.get("metadata", {}).get("timestamp"),
                        "status": "completed" if not data.get("error") else "failed",
                        "file": str(result_file),
                    })
            except Exception as e:
                logger.warning(f"Failed to read {result_file}: {e}")

        # Sort by timestamp descending (handle None/missing values)
        def sort_key(x):
            ts = x.get("timestamp")
            if ts is None:
                return ""
            return str(ts)
        results.sort(key=sort_key, reverse=True)
        return web.json_response({"results": results})

    async def result_detail_handler(self, request):
        """Get detailed result for a specific run."""
        run_id = request.match_info["run_id"]
        result_file = self.results_dir / f"{run_id}.json"

        if not result_file.exists():
            return web.json_response({"error": "Not found"}, status=404)

        with open(result_file) as f:
            data = json.load(f)

        return web.json_response(data)

    async def error_detail_handler(self, request):
        """Get detailed error information for a failed run."""
        run_id = request.match_info["run_id"]
        result_file = self.results_dir / f"{run_id}.json"

        if not result_file.exists():
            return web.json_response({"error": "Not found"}, status=404)

        with open(result_file) as f:
            data = json.load(f)

        # Extract error information
        error_info = {
            "run_id": run_id,
            "model": data.get("metadata", {}).get("model"),
            "backend": data.get("metadata", {}).get("backend"),
            "dataset": data.get("metadata", {}).get("dataset"),
            "error": data.get("error"),
            "traceback": data.get("traceback"),
            "timestamp": data.get("metadata", {}).get("timestamp"),
            "status": "failed" if data.get("error") else "completed",
            "config": data.get("metadata", {}),
        }

        return web.json_response(error_info)

    async def environment_handler(self, request):
        """Return environment information including backend availability and system info."""
        env_info = await self._get_environment_info()
        return web.json_response(env_info)

    async def install_backend_handler(self, request):
        """Install a backend package."""
        try:
            data = await request.json()
            backend = data.get("backend")
            method = data.get("method", "pip")

            if not backend:
                return web.json_response({"error": "Backend name required"}, status=400)

            result = await self._install_backend(backend, method)
            return web.json_response(result)
        except Exception as e:
            logger.error(f"Failed to install backend: {e}", exc_info=True)
            return web.json_response({"error": str(e)}, status=500)

    async def _get_environment_info(self):
        """Collect comprehensive environment information."""
        import platform
        import sys
        import shutil

        info = {
            "system": {
                "platform": platform.platform(),
                "python_version": sys.version,
                "python_executable": sys.executable,
            },
            "gpu": await self._get_gpu_info(),
            "backends": await self._check_backend_availability(),
            "datasets": await self._check_dataset_availability(),
        }
        return info

    async def _get_gpu_info(self):
        """Get GPU information."""
        gpu_info = {"available": False, "devices": []}

        # Try nvidia-smi first
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                gpu_info["available"] = True
                gpu_info["driver_version"] = result.stdout.strip().split(",")[-1].strip() if result.stdout.strip() else "Unknown"
                for line in result.stdout.strip().split("\n"):
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        gpu_info["devices"].append({
                            "name": parts[0],
                            "memory_total_mb": int(parts[1]),
                            "memory_free_mb": int(parts[2]),
                        })
        except Exception as e:
            logger.warning(f"nvidia-smi failed: {e}")

        # Try torch.cuda if nvidia-smi failed
        if not gpu_info["available"]:
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_info["available"] = True
                    gpu_info["cuda_version"] = torch.version.cuda
                    for i in range(torch.cuda.device_count()):
                        props = torch.cuda.get_device_properties(i)
                        gpu_info["devices"].append({
                            "name": props.name,
                            "memory_total_mb": props.total_memory // (1024 * 1024),
                            "compute_capability": f"{props.major}.{props.minor}",
                        })
            except Exception as e:
                logger.warning(f"torch.cuda check failed: {e}")

        return gpu_info

    async def _check_backend_availability(self):
        """Check which backends are installed and their status."""
        backends = {
            "vllm": {
                "name": "vLLM",
                "description": "High-throughput LLM inference engine",
                "pip_package": "vllm",
                "install_methods": [
                    {"name": "pip", "command": "pip install vllm", "description": "Standard pip install (Linux)"},
                    {"name": "pip-cpu", "command": "pip install vllm --no-deps && pip install torch --index-url https://download.pytorch.org/whl/cpu", "description": "CPU-only install"},
                ],
                "requirements": "Linux, CUDA 11.8+/12.1+, Python 3.8+",
                "hardware_notes": "Requires NVIDIA GPU with compute capability 7.0+",
            },
            "tensorrt-llm": {
                "name": "TensorRT-LLM",
                "description": "NVIDIA TensorRT optimized LLM inference",
                "pip_package": "tensorrt_llm",
                "install_methods": [
                    {"name": "pip", "command": "pip install tensorrt_llm -U --pre --extra-index-url https://pypi.nvidia.com", "description": "From NVIDIA PyPI"},
                    {"name": "docker", "command": "docker pull nvcr.io/nvidia/tensorrt-llm:release", "description": "Docker container (recommended)"},
                ],
                "requirements": "Linux, TensorRT, CUDA 11.8+/12.1+, Python 3.10+",
                "hardware_notes": "Requires NVIDIA GPU, best on Hopper/Ampere",
            },
            "llamacpp": {
                "name": "llama.cpp",
                "description": "CPU/GPU LLM inference with GGUF support",
                "pip_package": "llama-cpp-python",
                "install_methods": [
                    {"name": "pip-cpu", "command": "pip install llama-cpp-python", "description": "CPU-only install"},
                    {"name": "pip-cuda", "command": "CMAKE_ARGS=-DGGML_CUDA=on pip install llama-cpp-python --no-binary llama-cpp-python", "description": "CUDA accelerated (requires CMake, CUDA toolkit)"},
                    {"name": "pip-metal", "command": "CMAKE_ARGS=-DGGML_METAL=on pip install llama-cpp-python --no-binary llama-cpp-python", "description": "Apple Metal (macOS)"},
                    {"name": "pip-vulkan", "command": "CMAKE_ARGS=-DGGML_VULKAN=on pip install llama-cpp-python --no-binary llama-cpp-python", "description": "Vulkan (AMD/Intel GPU)"},
                ],
                "requirements": "CMake, C++ compiler, Python 3.8+",
                "hardware_notes": "Runs on CPU, CUDA, Metal, Vulkan, OpenCL",
            },
            "mlc-llm": {
                "name": "MLC-LLM",
                "description": "Machine Learning Compilation for LLM deployment",
                "pip_package": "mlc-llm",
                "install_methods": [
                    {"name": "pip", "command": "pip install -U mlc-llm -f https://mlc.ai/wheels", "description": "From MLC wheels"},
                ],
                "requirements": "Python 3.10+, CUDA/Vulkan/Metal",
                "hardware_notes": "Supports NVIDIA, AMD, Apple GPUs",
            },
            "tgi": {
                "name": "HuggingFace TGI",
                "description": "Text Generation Inference server",
                "pip_package": "text-generation-inference",
                "install_methods": [
                    {"name": "docker", "command": "docker pull ghcr.io/huggingface/text-generation-inference:latest", "description": "Docker (recommended)"},
                    {"name": "binary", "command": "curl -L https://github.com/huggingface/text-generation-inference/releases/latest/download/text-generation-launcher -o tgi && chmod +x tgi", "description": "Pre-built binary"},
                ],
                "requirements": "Linux, CUDA 11.8+/12.1+, Python 3.10+",
                "hardware_notes": "Requires NVIDIA GPU",
            },
            "ollama": {
                "name": "Ollama",
                "description": "Local LLM runner with model management",
                "pip_package": "ollama",
                "install_methods": [
                    {"name": "official", "command": "curl -fsSL https://ollama.com/install.sh | sh", "description": "Official installer (Linux/macOS)"},
                    {"name": "winget", "command": "winget install Ollama.Ollama", "description": "Windows (winget)"},
                    {"name": "pip", "command": "pip install ollama", "description": "Python client only"},
                ],
                "requirements": "Linux/macOS/Windows",
                "hardware_notes": "CPU, CUDA, Metal, ROCm support",
            },
        }

        results = {}
        for key, info in backends.items():
            installed = False
            version = None
            install_method = None

            # Check if package is importable
            try:
                if key == "vllm":
                    import vllm
                    version = vllm.__version__
                    installed = True
                elif key == "tensorrt-llm":
                    import tensorrt_llm
                    version = getattr(tensorrt_llm, "__version__", "unknown")
                    installed = True
                elif key == "llamacpp":
                    import llama_cpp
                    version = getattr(llama_cpp, "__version__", "unknown")
                    installed = True
                elif key == "mlc-llm":
                    import mlc_llm
                    version = getattr(mlc_llm, "__version__", "unknown")
                    installed = True
                elif key == "tgi":
                    # TGI is usually a server, check if binary exists
                    try:
                        result = subprocess.run(["text-generation-launcher", "--version"], capture_output=True, text=True, timeout=5)
                        if result.returncode == 0:
                            version = result.stdout.strip()
                            installed = True
                    except Exception:
                        pass
                elif key == "ollama":
                    try:
                        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5)
                        if result.returncode == 0:
                            version = result.stdout.strip()
                            installed = True
                    except Exception:
                        pass
            except ImportError:
                pass

            # Check pip
            if not installed:
                try:
                    result = subprocess.run([sys.executable, "-m", "pip", "show", info["pip_package"]], capture_output=True, text=True, timeout=10)
                    if result.returncode == 0:
                        for line in result.stdout.split("\n"):
                            if line.startswith("Version:"):
                                version = line.split(":", 1)[1].strip()
                                break
                        installed = True
                except Exception:
                    pass

            results[key] = {
                **info,
                "installed": installed,
                "version": version,
                "key": key,
            }

        return results

    async def _check_dataset_availability(self):
        """Check dataset availability."""
        datasets = {
            "sharegpt": {"name": "ShareGPT", "description": "Multi-turn conversation dataset", "source": "HuggingFace (anon8231489123/ShareGPT_Vicuna_unfiltered)"},
            "mt-bench": {"name": "MT-Bench", "description": "Multi-turn benchmark for chat assistants", "source": "HuggingFace (HuggingFaceH4/mt_bench)"},
            "humaneval": {"name": "HumanEval", "description": "Code generation benchmark", "source": "HuggingFace (openai/humaneval)"},
            "gsm8k": {"name": "GSM8K", "description": "Grade school math reasoning", "source": "HuggingFace (openai/gsm8k)"},
            "mmlu": {"name": "MMLU", "description": "Massive multitask language understanding", "source": "HuggingFace (cais/mmlu)"},
            "longbench": {"name": "LongBench", "description": "Long context understanding benchmark", "source": "HuggingFace (THUDM/LongBench)"},
            "ruler": {"name": "RULER", "description": "Retrieval and reasoning benchmark", "source": "HuggingFace (hsyr/ruler)"},
        }

        results = {}
        for key, info in datasets.items():
            available = False
            try:
                # Try to import the dataset module
                if key == "sharegpt":
                    from datasets.sharegpt import ShareGPTDataset
                    available = True
                elif key == "mt-bench":
                    from datasets.mt_bench import MTBenchDataset
                    available = True
                elif key == "humaneval":
                    from datasets.humaneval import HumanEvalDataset
                    available = True
                elif key == "gsm8k":
                    from datasets.gsm8k import GSM8KDataset
                    available = True
                elif key == "mmlu":
                    from datasets.mmlu import MMLUDataset
                    available = True
                elif key == "longbench":
                    from datasets.longbench import LongBenchDataset
                    available = True
                elif key == "ruler":
                    from datasets.ruler import RULERDataset
                    available = True
            except Exception:
                pass

            results[key] = {
                **info,
                "available": available,
                "key": key,
            }

        return results

    async def _install_backend(self, backend: str, method: str = "pip"):
        """Install a backend package."""
        import subprocess
        import sys

        # Define install commands for each backend
        install_commands = {
            "vllm": {
                "pip": f"{sys.executable} -m pip install vllm",
            },
            "tensorrt-llm": {
                "pip": f"{sys.executable} -m pip install tensorrt_llm -U --pre --extra-index-url https://pypi.nvidia.com",
            },
            "llamacpp": {
                "pip-cpu": f"{sys.executable} -m pip install llama-cpp-python",
                "pip-cuda": f"CMAKE_ARGS=-DGGML_CUDA=on {sys.executable} -m pip install llama-cpp-python --no-binary llama-cpp-python",
            },
            "mlc-llm": {
                "pip": f"{sys.executable} -m pip install -U mlc-llm -f https://mlc.ai/wheels",
            },
            "ollama": {
                "pip": f"{sys.executable} -m pip install ollama",
            },
        }

        if backend not in install_commands:
            return {"success": False, "error": f"Unknown backend: {backend}"}

        if method not in install_commands[backend]:
            method = list(install_commands[backend].keys())[0]

        command = install_commands[backend][method]

        try:
            logger.info(f"Installing {backend} with command: {command}")
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()

            if process.returncode == 0:
                return {"success": True, "output": stdout.decode() if stdout else "Installation successful"}
            else:
                return {"success": False, "error": stderr.decode() if stderr else "Installation failed", "output": stdout.decode() if stdout else ""}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def start_benchmark_handler(self, request):
        """Start a new benchmark run."""
        if self.current_status and self.current_status.status == "running":
            return web.json_response({"error": "Benchmark already running"}, status=400)

        try:
            data = await request.json()
            config = self._create_benchmark_config(data)

            # Generate run ID
            self.run_id = f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
            config.output = str(self.results_dir / f"{self.run_id}.json")

            # Initialize status
            self.current_status = BenchmarkStatus(
                run_id=self.run_id,
                model=config.model,
                backend=config.backend,
                dataset=config.dataset,
                status="pending",
                total_prompts=config.num_prompts,
                metadata=asdict(config),
            )

            # Clear history
            self.metrics_history = MetricsHistory(self.config.max_history_points)

            # Start benchmark in background
            self.benchmark_task = asyncio.create_task(self._run_benchmark(config))

            await self._broadcast_status()
            return web.json_response({"run_id": self.run_id, "status": "started"})

        except Exception as e:
            logger.error(f"Failed to start benchmark: {e}", exc_info=True)
            return web.json_response({"error": str(e)}, status=500)

    async def stop_benchmark_handler(self, request):
        """Stop the current benchmark run."""
        if self.benchmark_task and not self.benchmark_task.done():
            self.benchmark_task.cancel()
            try:
                await self.benchmark_task
            except asyncio.CancelledError:
                pass

        if self.current_status:
            self.current_status.status = "cancelled"
            self.current_status.end_time = time.time()
            await self._broadcast_status()

        return web.json_response({"status": "stopped"})

    async def websocket_handler(self, request):
        """Handle WebSocket connections for real-time updates."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        self.websockets.add(ws)
        logger.info(f"WebSocket connected: {len(self.websockets)} clients")

        # Send initial state
        await self._send_ws_message(ws, "status", asdict(self.current_status) if self.current_status else {"status": "idle"})
        await self._send_ws_message(ws, "history", self.metrics_history.to_dict())

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    await self._handle_ws_message(ws, data)
                elif msg.type == WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {ws.exception()}")
        finally:
            self.websockets.discard(ws)
            logger.info(f"WebSocket disconnected: {len(self.websockets)} clients")

        return ws

    async def _handle_ws_message(self, ws: web.WebSocketResponse, data: Dict[str, Any]):
        """Handle incoming WebSocket messages."""
        msg_type = data.get("type")

        if msg_type == "ping":
            await self._send_ws_message(ws, "pong", {"timestamp": time.time()})
        elif msg_type == "subscribe":
            # Client wants specific updates
            pass
        elif msg_type == "get_config":
            await self._send_ws_message(ws, "config", {
                "models": self.models_config.get("models", {}),
                "hardware": self.hardware_config.get("hardware", {}),
                "benchmarks": self.benchmarks_config.get("benchmarks", {}),
            })

    async def _send_ws_message(self, ws: web.WebSocketResponse, msg_type: str, data: Any):
        """Send a message to a WebSocket client."""
        try:
            await ws.send_json({"type": msg_type, "data": data, "timestamp": time.time()})
        except Exception as e:
            logger.warning(f"Failed to send WS message: {e}")

    async def _broadcast(self, msg_type: str, data: Any):
        """Broadcast message to all connected WebSocket clients."""
        if not self.websockets:
            return

        message = json.dumps({"type": msg_type, "data": data, "timestamp": time.time()})
        for ws in list(self.websockets):
            try:
                await ws.send_str(message)
            except Exception:
                self.websockets.discard(ws)

    async def _broadcast_status(self):
        """Broadcast current status to all clients."""
        if self.current_status:
            await self._broadcast("status", asdict(self.current_status))

    async def _broadcast_metrics(self, metrics: LiveMetrics):
        """Broadcast metrics update to all clients."""
        await self._broadcast("metrics", asdict(metrics))

    async def _broadcast_progress(self, current: int, total: int):
        """Broadcast progress update."""
        if self.current_status:
            self.current_status.current_prompt = current
            self.current_status.progress = current / total if total > 0 else 0
            await self._broadcast_status()

    def _create_benchmark_config(self, data: Dict[str, Any]):
        """Create BenchmarkConfig from request data."""
        # Apply defaults from model config
        model_name = data.get("model")
        model_cfg = self.models_config.get("models", {}).get(model_name, {})

        BenchmarkConfig, _ = _import_benchmark()

        # Use hf_id from model config if available, otherwise use the model name directly
        model_id = model_cfg.get("hf_id", model_name)

        return BenchmarkConfig(
            model=model_id,
            backend=data.get("backend", "vllm"),
            dataset=data.get("dataset", "sharegpt"),
            num_prompts=data.get("num_prompts", 100),
            max_input_tokens=data.get("max_input_tokens", model_cfg.get("max_input_tokens", 2048)),
            max_output_tokens=data.get("max_output_tokens", model_cfg.get("max_output_tokens", 512)),
            temperature=data.get("temperature", 0.7),
            top_p=data.get("top_p", 0.9),
            quantization=data.get("quantization"),
            tensor_parallel_size=data.get("tensor_parallel_size", 1),
            pipeline_parallel_size=data.get("pipeline_parallel_size", 1),
            batch_size=data.get("batch_size", 1),
            enable_prefix_caching=data.get("enable_prefix_caching", False),
            enable_chunked_prefill=data.get("enable_chunked_prefill", False),
            profile=data.get("profile"),
            profile_duration=data.get("profile_duration", 60),
            monitor_interval_ms=data.get("monitor_interval_ms", 100),
            output_format="json",
            hardware_profile=data.get("hardware_profile"),
            seed=data.get("seed", 42),
            hf_token=data.get("hf_token"),
        )

    async def _run_benchmark(self, config):
        """Run the benchmark with live metrics updates."""
        _, BenchmarkRunner = _import_benchmark()

        self.current_status.status = "running"
        self.current_status.start_time = time.time()
        await self._broadcast_status()

        runner = BenchmarkRunner(config)
        self.current_run = runner

        try:
            # Override the runner's _run_benchmark to provide live updates
            original_run = runner._run_benchmark

            async def instrumented_run():
                await self._instrumented_benchmark_runner(runner, config)

            runner._run_benchmark = instrumented_run

            results = await runner.run()

            self.current_status.status = "completed"
            self.current_status.end_time = time.time()
            self.current_status.progress = 1.0
            self.current_status.current_prompt = config.num_prompts
            await self._broadcast_status()

            # Save results
            output_path = Path(config.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2, default=str)

            logger.info(f"Benchmark completed: {self.run_id}")

        except asyncio.CancelledError:
            self.current_status.status = "cancelled"
            self.current_status.end_time = time.time()
            await self._broadcast_status()
            raise
        except Exception as e:
            import traceback
            error_traceback = traceback.format_exc()
            logger.error(f"Benchmark failed: {e}", exc_info=True)
            self.current_status.status = "failed"
            self.current_status.end_time = time.time()
            self.current_status.error = str(e)
            self.current_status.metadata["error"] = str(e)
            self.current_status.metadata["traceback"] = error_traceback
            await self._broadcast_status()

            # Save error result
            output_path = Path(config.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            error_results = {
                "error": str(e),
                "traceback": error_traceback,
                "metadata": self.current_status.metadata,
            }
            with open(output_path, "w") as f:
                json.dump(error_results, f, indent=2, default=str)

        finally:
            self.current_run = None
            self.benchmark_task = None

    async def _instrumented_benchmark_runner(self, runner, config):
        """Instrumented benchmark runner that emits live metrics."""
        _, MetricsCollector, LatencyMetrics, ThroughputMetrics = _import_metrics()

        if not runner.backend or not runner.dataset:
            raise RuntimeError("Backend or dataset not initialized")

        prompts = runner.dataset.get_prompts()
        sampling_params = {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_output_tokens,
        }

        # Warmup
        logger.info("Running warmup...")
        warmup_prompts = prompts[:min(5, len(prompts))]
        await runner.backend.generate(warmup_prompts, sampling_params)

        # Benchmark
        logger.info(f"Running benchmark with {len(prompts)} prompts...")
        start_time = time.time()

        latency_metrics = LatencyMetrics()
        throughput_metrics = ThroughputMetrics()

        # Start system monitoring
        system_collector = MetricsCollector(interval_ms=config.monitor_interval_ms)
        monitor_task = asyncio.create_task(system_collector.start())

        # Process in batches
        for i in range(0, len(prompts), config.batch_size):
            batch = prompts[i:i + config.batch_size]

            batch_start = time.time()
            outputs = await runner.backend.generate(batch, sampling_params)
            batch_end = time.time()

            # Record latency per request
            for j, output in enumerate(outputs):
                ttft = output.get("ttft", 0)
                tpot = output.get("tpot", 0)
                e2e = batch_end - batch_start

                latency_metrics.record(ttft=ttft, tpot=tpot, e2e=e2e)
                throughput_metrics.record(
                    input_tokens=output.get("input_tokens", 0),
                    output_tokens=output.get("output_tokens", 0),
                    duration=e2e
                )

                # Emit live metrics every request
                live = LiveMetrics(
                    timestamp=time.time(),
                    run_id=self.run_id or "",
                    ttft_current=ttft,
                    ttft_mean=latency_metrics.compute().ttft["mean"],
                    ttft_p50=latency_metrics.compute().ttft["p50"],
                    ttft_p90=latency_metrics.compute().ttft["p90"],
                    ttft_p99=latency_metrics.compute().ttft["p99"],
                    tpot_current=tpot,
                    tpot_mean=latency_metrics.compute().tpot["mean"],
                    tpot_p50=latency_metrics.compute().tpot["p50"],
                    tpot_p90=latency_metrics.compute().tpot["p90"],
                    tpot_p99=latency_metrics.compute().tpot["p99"],
                    e2e_current=e2e,
                    e2e_mean=latency_metrics.compute().e2e["mean"],
                    requests_per_sec=throughput_metrics.compute(time.time() - start_time).requests_per_sec,
                    tokens_per_sec=throughput_metrics.compute(time.time() - start_time).tokens_per_sec,
                )

                self.metrics_history.add(live)
                await self._broadcast_metrics(live)

            # Update progress
            await self._broadcast_progress(i + len(batch), len(prompts))

            if (i // config.batch_size) % 5 == 0:
                logger.info(f"Progress: {i + len(batch)}/{len(prompts)}")

        total_time = time.time() - start_time

        # Stop monitoring
        system_metrics = await system_collector.stop()
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass

        # Final metrics
        final_latency = latency_metrics.compute()
        final_throughput = throughput_metrics.compute(total_time)

        runner.results["latency"] = asdict(final_latency)
        runner.results["throughput"] = asdict(final_throughput)
        runner.results["system"] = asdict(system_metrics)
        runner.results["metadata"] = {
            "model": config.model,
            "backend": config.backend,
            "dataset": config.dataset,
            "num_prompts": config.num_prompts,
            "max_input_tokens": config.max_input_tokens,
            "max_output_tokens": config.max_output_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "quantization": config.quantization,
            "tensor_parallel_size": config.tensor_parallel_size,
            "pipeline_parallel_size": config.pipeline_parallel_size,
            "batch_size": config.batch_size,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "total_benchmark_time_sec": total_time,
            "run_id": self.run_id,
        }

    def _get_dashboard_html(self) -> str:
        """Return the dashboard HTML."""
        return DASHBOARD_HTML


# Dashboard HTML Template
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="claude:viewport-fit-sides" content="cover">
    <title>LLM Inference Benchmark - Live Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns@3.0.0/dist/chartjs-adapter-date-fns.bundle.min.js"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            /* Dark theme (default) */
            --bg-deep: #0a0f14;
            --bg-base: #0d1117;
            --bg-elevated: #161b22;
            --bg-card: #1c2128;
            --fg-primary: #e6edf3;
            --fg-secondary: #8b949e;
            --fg-muted: #6e7681;
            --accent: #58a6ff;
            --accent-dim: #58a6ff33;
            --accent-strong: #79c0ff;
            --success: #3fb950;
            --success-dim: #3fb95033;
            --warning: #d29922;
            --warning-dim: #d2992233;
            --danger: #f85149;
            --danger-dim: #f8514933;
            --border: #30363d;
            --border-bright: #484f58;
            --overlay: rgba(10, 15, 20, 0.9);
            --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
            --shadow-md: 0 4px 12px rgba(0,0,0,0.4);
            --shadow-lg: 0 8px 24px rgba(0,0,0,0.5);
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 14px;
            --transition: 150ms ease;
        }

        @media (prefers-color-scheme: light) {
            :root {
                --bg-deep: #f6f8fa;
                --bg-base: #ffffff;
                --bg-elevated: #f6f8fa;
                --bg-card: #ffffff;
                --fg-primary: #1f2328;
                --fg-secondary: #57606a;
                --fg-muted: #8c959f;
                --accent: #0969da;
                --accent-dim: #0969da1a;
                --accent-strong: #0550ae;
                --success: #1a7f37;
                --success-dim: #1a7f371a;
                --warning: #9a6700;
                --warning-dim: #9a67001a;
                --danger: #cf222e;
                --danger-dim: #cf222e1a;
                --border: #d0d7de;
                --border-bright: #d8dee4;
                --overlay: rgba(255,255,255,0.9);
                --shadow-sm: 0 1px 2px rgba(0,0,0,0.08);
                --shadow-md: 0 4px 12px rgba(0,0,0,0.1);
                --shadow-lg: 0 8px 24px rgba(0,0,0,0.12);
            }
        }

        [data-theme="light"] {
            --bg-deep: #f6f8fa;
            --bg-base: #ffffff;
            --bg-elevated: #f6f8fa;
            --bg-card: #ffffff;
            --fg-primary: #1f2328;
            --fg-secondary: #57606a;
            --fg-muted: #8c959f;
            --accent: #0969da;
            --accent-dim: #0969da1a;
            --accent-strong: #0550ae;
            --success: #1a7f37;
            --success-dim: #1a7f371a;
            --warning: #9a6700;
            --warning-dim: #9a67001a;
            --danger: #cf222e;
            --danger-dim: #cf222e1a;
            --border: #d0d7de;
            --border-bright: #d8dee4;
            --overlay: rgba(255,255,255,0.9);
            --shadow-sm: 0 1px 2px rgba(0,0,0,0.08);
            --shadow-md: 0 4px 12px rgba(0,0,0,0.1);
            --shadow-lg: 0 8px 24px rgba(0,0,0,0.12);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        html, body {
            height: 100%;
            font-family: 'JetBrains Mono', 'SF Mono', 'Fira Code', monospace;
            background: var(--bg-base);
            color: var(--fg-primary);
            font-size: 13px;
            line-height: 1.5;
            -webkit-font-smoothing: antialiased;
        }

        /* Layout */
        .app {
            display: grid;
            grid-template-rows: auto 1fr auto;
            grid-template-columns: 280px 1fr;
            height: 100%;
            min-height: 100vh;
        }

        /* Header */
        .header {
            grid-column: 1 / -1;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 20px;
            background: var(--bg-elevated);
            border-bottom: 1px solid var(--border);
            position: sticky;
            top: 0;
            z-index: 100;
            backdrop-filter: blur(8px);
            background: var(--overlay);
        }

        .header-left { display: flex; align-items: center; gap: 16px; }
        .logo { display: flex; align-items: center; gap: 10px; }
        .logo-icon {
            width: 32px; height: 32px;
            background: linear-gradient(135deg, var(--accent), var(--accent-strong));
            border-radius: var(--radius-sm);
            display: flex; align-items: center; justify-content: center;
            font-weight: 700; font-size: 14px; color: #0a0f14;
        }
        .logo-text { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 16px; letter-spacing: -0.02em; }
        .logo-badge { font-size: 10px; font-weight: 600; padding: 2px 6px; border-radius: 4px; background: var(--accent-dim); color: var(--accent); text-transform: uppercase; letter-spacing: 0.05em; }

        .header-center { flex: 1; display: flex; justify-content: center; }
        .status-indicator { display: flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: var(--radius-md); background: var(--bg-card); border: 1px solid var(--border); }
        .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--fg-muted); transition: background var(--transition); }
        .status-dot.running { background: var(--accent); box-shadow: 0 0 8px var(--accent); animation: pulse 2s infinite; }
        .status-dot.completed { background: var(--success); }
        .status-dot.failed { background: var(--danger); }
        .status-text { font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }

        .header-right { display: flex; align-items: center; gap: 12px; }
        .theme-toggle {
            width: 40px; height: 40px; border: none; border-radius: var(--radius-md);
            background: var(--bg-card); color: var(--fg-secondary);
            cursor: pointer; display: flex; align-items: center; justify-content: center;
            border: 1px solid var(--border); transition: all var(--transition);
        }
        .theme-toggle:hover { background: var(--bg-elevated); color: var(--fg-primary); border-color: var(--border-bright); }

        /* Sidebar */
        .sidebar {
            background: var(--bg-elevated);
            border-right: 1px solid var(--border);
            padding: 20px;
            overflow-y: auto;
            display: flex; flex-direction: column; gap: 20px;
        }
        .sidebar-section { display: flex; flex-direction: column; gap: 10px; }
        .sidebar-label { font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; color: var(--fg-muted); }
        .form-group { display: flex; flex-direction: column; gap: 6px; }
        .form-label { font-size: 11px; color: var(--fg-secondary); }
        .form-select, .form-input {
            background: var(--bg-card); border: 1px solid var(--border);
            color: var(--fg-primary); padding: 8px 12px; border-radius: var(--radius-sm);
            font-family: inherit; font-size: 12px; transition: all var(--transition);
        }
        .form-select:focus, .form-input:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-dim); }
        .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
        .form-help { font-size: 10px; color: var(--fg-muted); }

        .btn { display: inline-flex; align-items: center; justify-content: center; gap: 8px; padding: 10px 16px; border-radius: var(--radius-sm); font-family: inherit; font-size: 12px; font-weight: 500; cursor: pointer; border: none; transition: all var(--transition); }
        .btn-primary { background: var(--accent); color: #0a0f14; }
        .btn-primary:hover { background: var(--accent-strong); transform: translateY(-1px); box-shadow: var(--shadow-md); }
        .btn-primary:disabled { background: var(--border); color: var(--fg-muted); cursor: not-allowed; transform: none; box-shadow: none; }
        .btn-secondary { background: var(--bg-card); color: var(--fg-primary); border: 1px solid var(--border); }
        .btn-secondary:hover { background: var(--bg-elevated); border-color: var(--border-bright); }
        .btn-danger { background: var(--danger-dim); color: var(--danger); border: 1px solid var(--danger); }
        .btn-danger:hover { background: var(--danger); color: #fff; }
        .btn-full { width: 100%; }

        /* Main Content */
        .main { display: grid; grid-template-rows: auto 1fr; overflow: hidden; }
        .tabs { display: flex; gap: 4px; padding: 12px 20px; background: var(--bg-elevated); border-bottom: 1px solid var(--border); overflow-x: auto; }
        .tab { padding: 8px 16px; border-radius: var(--radius-sm); background: transparent; color: var(--fg-secondary); font-family: inherit; font-size: 12px; font-weight: 500; cursor: pointer; border: none; white-space: nowrap; transition: all var(--transition); }
        .tab:hover { background: var(--bg-card); color: var(--fg-primary); }
        .tab.active { background: var(--accent-dim); color: var(--accent); }

        .tab-panel { display: none; height: 100%; overflow: auto; padding: 20px; }
        .tab-panel.active { display: block; }

        /* Cards */
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
        .card {
            background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-md);
            padding: 20px; box-shadow: var(--shadow-sm);
        }
        .card-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; }
        .card-title { font-family: 'Space Grotesk', sans-serif; font-size: 14px; font-weight: 600; }
        .card-subtitle { font-size: 11px; color: var(--fg-muted); }

        /* Stat Cards */
        .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; }
        .stat-card {
            background: var(--bg-base); border: 1px solid var(--border); border-radius: var(--radius-sm);
            padding: 16px; text-align: center;
        }
        .stat-value { font-size: 28px; font-weight: 700; font-family: 'Space Grotesk', sans-serif; line-height: 1.2; }
        .stat-label { font-size: 10px; color: var(--fg-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-top: 4px; }
        .stat-card.accent .stat-value { color: var(--accent); }
        .stat-card.success .stat-value { color: var(--success); }
        .stat-card.warning .stat-value { color: var(--warning); }
        .stat-card.danger .stat-value { color: var(--danger); }

        /* Charts */
        .chart-wrapper { position: relative; height: 280px; }
        .chart-wrapper.small { height: 200px; }
        .chart-legend { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
        .legend-item { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--fg-secondary); }
        .legend-color { width: 12px; height: 12px; border-radius: 3px; }

        /* Tables */
        .table-wrapper { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; font-size: 12px; }
        th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }
        th { color: var(--fg-muted); font-weight: 600; font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; background: var(--bg-base); position: sticky; top: 0; }
        tr:hover td { background: var(--bg-base); }
        .badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 4px; font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.02em; }
        .badge-running { background: var(--accent-dim); color: var(--accent); }
        .badge-completed { background: var(--success-dim); color: var(--success); }
        .badge-failed { background: var(--danger-dim); color: var(--danger); }
        .badge-pending { background: var(--warning-dim); color: var(--warning); }

        /* Progress */
        .progress-bar { height: 6px; background: var(--bg-base); border-radius: 3px; overflow: hidden; margin-top: 8px; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-strong)); border-radius: 3px; transition: width 300ms ease; }

        /* Footer */
        .footer { grid-column: 1 / -1; padding: 10px 20px; background: var(--bg-elevated); border-top: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; font-size: 11px; color: var(--fg-muted); }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: var(--border-bright); }

        /* Responsive */
        @media (max-width: 1024px) {
            .app { grid-template-columns: 1fr; grid-template-rows: auto auto 1fr auto; }
            .sidebar { border-right: none; border-bottom: 1px solid var(--border); padding: 16px; flex-direction: row; flex-wrap: wrap; align-items: flex-start; }
            .sidebar-section { flex: 1; min-width: 200px; }
        }
        @media (max-width: 640px) {
            .header { padding: 10px 12px; }
            .header-center { display: none; }
            .tabs { padding: 8px 12px; }
            .tab-panel { padding: 12px; }
            .card { padding: 16px; }
            .stat-value { font-size: 22px; }
        }
    </style>
</head>
<body>
    <div class="app">
        <!-- Header -->
        <header class="header">
            <div class="header-left">
                <div class="logo">
                    <div class="logo-icon">◆</div>
                    <span class="logo-text">Inference Benchmark</span>
                    <span class="logo-badge">Live</span>
                </div>
            </div>
            <div class="header-center">
                <div class="status-indicator">
                    <span class="status-dot" id="statusDot"></span>
                    <span class="status-text" id="statusText">Idle</span>
                </div>
            </div>
            <div class="header-right">
                <button class="theme-toggle" id="themeToggle" aria-label="Toggle theme" title="Toggle theme">
                    <svg id="themeIconSun" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="display:none;">
                        <circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
                    </svg>
                    <svg id="themeIconMoon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
                    </svg>
                </button>
            </div>
        </header>

        <!-- Sidebar -->
        <aside class="sidebar" id="sidebar">
            <div class="sidebar-section">
                <span class="sidebar-label">Model</span>
                <div class="form-group">
                    <label class="form-label" for="modelSelect">Model</label>
                    <select class="form-select" id="modelSelect"></select>
                </div>
                <div class="form-group">
                    <label class="form-label" for="backendSelect">Backend</label>
                    <select class="form-select" id="backendSelect"></select>
                </div>
                <div class="form-group">
                    <label class="form-label" for="quantizationSelect">Quantization</label>
                    <select class="form-select" id="quantizationSelect"></select>
                </div>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Dataset</span>
                <div class="form-group">
                    <label class="form-label" for="datasetSelect">Dataset</label>
                    <select class="form-select" id="datasetSelect"></select>
                </div>
                <div class="form-row">
                    <div class="form-group">
                        <label class="form-label" for="numPromptsInput">Prompts</label>
                        <input type="number" class="form-input" id="numPromptsInput" value="100" min="1" max="10000">
                    </div>
                    <div class="form-group">
                        <label class="form-label" for="batchSizeInput">Batch Size</label>
                        <input type="number" class="form-input" id="batchSizeInput" value="1" min="1" max="256">
                    </div>
                </div>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Generation</span>
                <div class="form-row">
                    <div class="form-group">
                        <label class="form-label" for="maxInputTokensInput">Max Input Tokens</label>
                        <input type="number" class="form-input" id="maxInputTokensInput" value="2048" min="1" max="128000">
                    </div>
                    <div class="form-group">
                        <label class="form-label" for="maxOutputTokensInput">Max Output Tokens</label>
                        <input type="number" class="form-input" id="maxOutputTokensInput" value="512" min="1" max="32768">
                    </div>
                </div>
                <div class="form-row">
                    <div class="form-group">
                        <label class="form-label" for="temperatureInput">Temperature</label>
                        <input type="number" class="form-input" id="temperatureInput" value="0.7" min="0" max="2" step="0.1">
                    </div>
                    <div class="form-group">
                        <label class="form-label" for="topPInput">Top-p</label>
                        <input type="number" class="form-input" id="topPInput" value="0.9" min="0" max="1" step="0.05">
                    </div>
                </div>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Parallelism</span>
                <div class="form-row">
                    <div class="form-group">
                        <label class="form-label" for="tpSizeInput">Tensor Parallel</label>
                        <input type="number" class="form-input" id="tpSizeInput" value="1" min="1" max="8">
                    </div>
                    <div class="form-group">
                        <label class="form-label" for="ppSizeInput">Pipeline Parallel</label>
                        <input type="number" class="form-input" id="ppSizeInput" value="1" min="1" max="8">
                    </div>
                </div>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Optimization</span>
                <div class="form-group">
                    <label class="form-label"><input type="checkbox" id="prefixCachingInput"> Enable Prefix Caching</label>
                </div>
                <div class="form-group">
                    <label class="form-label"><input type="checkbox" id="chunkedPrefillInput"> Enable Chunked Prefill</label>
                </div>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Authentication</span>
                <div class="form-group">
                    <label class="form-label" for="hfTokenInput">HF Token (for private models)</label>
                    <input type="password" class="form-input" id="hfTokenInput" placeholder="hf_xxxxxxxxxxxxxxxxxxxxx" autocomplete="off">
                    <small style="color: var(--fg-muted); font-size: 10px;">Set HF_TOKEN env var or enter here. Not stored.</small>
                </div>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Hardware Profile</span>
                <div class="form-group">
                    <select class="form-select" id="hardwareProfileSelect"></select>
                </div>
            </div>

            <div class="sidebar-section">
                <button class="btn btn-primary btn-full" id="startBtn">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21"></polygon></svg>
                    Start Benchmark
                </button>
                <button class="btn btn-danger btn-full" id="stopBtn" disabled>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect></svg>
                    Stop Benchmark
                </button>
            </div>

            <div class="sidebar-section">
                <span class="sidebar-label">Progress</span>
                <div class="progress-bar" id="progressBar">
                    <div class="progress-fill" id="progressFill" style="width: 0%"></div>
                </div>
                <div style="display:flex; justify-content:space-between; margin-top:6px; font-size:11px; color:var(--fg-secondary);">
                    <span id="progressCurrent">0</span>
                    <span id="progressTotal">0</span>
                </div>
            </div>
        </aside>

        <!-- Main Content -->
        <main class="main">
            <nav class="tabs" id="tabs">
                <button class="tab active" data-tab="overview">Overview</button>
                <button class="tab" data-tab="latency">Latency</button>
                <button class="tab" data-tab="throughput">Throughput</button>
                <button class="tab" data-tab="memory">Memory</button>
                <button class="tab" data-tab="system">System</button>
                <button class="tab" data-tab="history">History</button>
                <button class="tab" data-tab="error">Error Details</button>
                <button class="tab" data-tab="environment">Environment</button>
            </nav>

            <div class="tab-panel active" id="panel-overview">
                <div class="grid" id="overviewStats"></div>

                <div class="card" style="margin-top: 16px;">
                    <div class="card-header"><span class="card-title">Live Latency Chart</span></div>
                    <div class="chart-wrapper">
                        <canvas id="overviewLatencyChart"></canvas>
                    </div>
                    <div class="chart-legend" id="overviewLatencyLegend"></div>
                </div>

                <div class="card">
                    <div class="card-header"><span class="card-title">Live Throughput Chart</span></div>
                    <div class="chart-wrapper">
                        <canvas id="overviewThroughputChart"></canvas>
                    </div>
                    <div class="chart-legend" id="overviewThroughputLegend"></div>
                </div>
            </div>

            <div class="tab-panel" id="panel-latency">
                <div class="grid">
                    <div class="card">
                        <div class="card-header"><span class="card-title">Time to First Token (TTFT)</span></div>
                        <div class="chart-wrapper"><canvas id="ttftChart"></canvas></div>
                        <div class="chart-legend" id="ttftLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">Time Per Output Token (TPOT)</span></div>
                        <div class="chart-wrapper"><canvas id="tpotChart"></canvas></div>
                        <div class="chart-legend" id="tpotLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">End-to-End Latency</span></div>
                        <div class="chart-wrapper"><canvas id="e2eChart"></canvas></div>
                        <div class="chart-legend" id="e2eLegend"></div>
                    </div>
                </div>
            </div>

            <div class="tab-panel" id="panel-throughput">
                <div class="grid">
                    <div class="card">
                        <div class="card-header"><span class="card-title">Requests per Second</span></div>
                        <div class="chart-wrapper"><canvas id="rpsChart"></canvas></div>
                        <div class="chart-legend" id="rpsLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">Tokens per Second</span></div>
                        <div class="chart-wrapper"><canvas id="tpsChart"></canvas></div>
                        <div class="chart-legend" id="tpsLegend"></div>
                    </div>
                </div>
            </div>

            <div class="tab-panel" id="panel-memory">
                <div class="grid">
                    <div class="card">
                        <div class="card-header"><span class="card-title">GPU Memory Usage</span></div>
                        <div class="chart-wrapper"><canvas id="gpuMemChart"></canvas></div>
                        <div class="chart-legend" id="gpuMemLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">KV Cache Usage</span></div>
                        <div class="chart-wrapper"><canvas id="kvCacheChart"></canvas></div>
                        <div class="chart-legend" id="kvCacheLegend"></div>
                    </div>
                </div>
            </div>

            <div class="tab-panel" id="panel-system">
                <div class="grid">
                    <div class="card">
                        <div class="card-header"><span class="card-title">GPU Utilization</span></div>
                        <div class="chart-wrapper small"><canvas id="gpuUtilChart"></canvas></div>
                        <div class="chart-legend" id="gpuUtilLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">GPU Temperature</span></div>
                        <div class="chart-wrapper small"><canvas id="gpuTempChart"></canvas></div>
                        <div class="chart-legend" id="gpuTempLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">GPU Power</span></div>
                        <div class="chart-wrapper small"><canvas id="gpuPowerChart"></canvas></div>
                        <div class="chart-legend" id="gpuPowerLegend"></div>
                    </div>
                    <div class="card">
                        <div class="card-header"><span class="card-title">CPU Utilization</span></div>
                        <div class="chart-wrapper small"><canvas id="cpuUtilChart"></canvas></div>
                        <div class="chart-legend" id="cpuUtilLegend"></div>
                    </div>
                </div>
            </div>

            <div class="tab-panel" id="panel-history">
                <div class="card">
                    <div class="card-header"><span class="card-title">Benchmark History</span></div>
                    <div class="table-wrapper">
                        <table id="historyTable">
                            <thead>
                                <tr>
                                    <th>Run ID</th>
                                    <th>Model</th>
                                    <th>Backend</th>
                                    <th>Dataset</th>
                                    <th>TTFT P50 (ms)</th>
                                    <th>TPOT P50 (ms)</th>
                                    <th>Throughput (req/s)</th>
                                    <th>Tokens/s</th>
                                    <th>GPU Mem (GB)</th>
                                    <th>Status</th>
                                    <th>Time</th>
                                </tr>
                            </thead>
                            <tbody></tbody>
                        </table>
                    </div>
                </div>
            </div>

            <div class="tab-panel" id="panel-error">
                <div class="card" id="errorCard" style="display: none;">
                    <div class="card-header"><span class="card-title">Error Details</span></div>
                    <div class="grid" style="gap: 12px;">
                        <div class="card" style="border-color: var(--danger); background: var(--danger-dim);">
                            <div class="card-header"><span class="card-title" style="color: var(--danger);">Error Message</span></div>
                            <pre id="errorMessage" style="white-space: pre-wrap; font-family: inherit; color: var(--danger); padding: 12px; margin: 0;"></pre>
                        </div>
                        <div class="card" style="border-color: var(--warning); background: var(--warning-dim);">
                            <div class="card-header"><span class="card-title" style="color: var(--warning);">Stack Trace</span></div>
                            <pre id="errorTraceback" style="white-space: pre-wrap; font-family: inherit; color: var(--fg-secondary); padding: 12px; margin: 0; font-size: 11px; max-height: 400px; overflow: auto;"></pre>
                        </div>
                    </div>
                    <div class="grid" style="gap: 12px; margin-top: 16px;">
                        <div class="card">
                            <div class="card-header"><span class="card-title">Run Configuration</span></div>
                            <table style="width: 100%; font-size: 12px;">
                                <tbody id="errorConfigTable"></tbody>
                            </table>
                        </div>
                        <div class="card">
                            <div class="card-header"><span class="card-title">Suggested Fixes</span></div>
                            <ul id="errorSuggestions" style="margin: 0; padding-left: 20px; color: var(--fg-secondary); font-size: 12px; line-height: 1.8;"></ul>
                        </div>
                    </div>
                </div>
                <div id="errorEmpty" style="text-align: center; padding: 60px 20px; color: var(--fg-muted);">
                    <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" style="margin-bottom: 16px; opacity: 0.5;">
                        <circle cx="12" cy="12" r="10"></circle>
                        <line x1="12" y1="8" x2="12" y2="12"></line>
                        <line x1="12" y1="16" x2="12.01" y2="16"></line>
                    </svg>
                    <p style="font-size: 14px;">No error details available</p>
                    <p style="font-size: 12px; margin-top: 8px;">Select a failed run from the History tab to view error details</p>
                </div>
            </div>

            <div class="tab-panel" id="panel-environment">
                <div class="card" style="margin-bottom: 16px;">
                    <div class="card-header">
                        <span class="card-title">System Information</span>
                    </div>
                    <div class="grid" id="systemInfoGrid"></div>
                </div>

                <div class="card" style="margin-bottom: 16px;">
                    <div class="card-header">
                        <span class="card-title">Backend Availability</span>
                        <button class="btn btn-secondary" id="refreshBackendsBtn" style="font-size: 11px; padding: 6px 12px;">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <polyline points="23 4 23 10 17 10"></polyline>
                                <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
                            </svg>
                            Refresh
                        </button>
                    </div>
                    <div class="table-wrapper">
                        <table id="backendTable">
                            <thead>
                                <tr>
                                    <th>Backend</th>
                                    <th>Status</th>
                                    <th>Version</th>
                                    <th>Installation Method</th>
                                    <th>Requirements</th>
                                    <th>Action</th>
                                </tr>
                            </thead>
                            <tbody id="backendTableBody"></tbody>
                        </table>
                    </div>
                </div>

                <div class="card" style="margin-bottom: 16px;">
                    <div class="card-header">
                        <span class="card-title">Dataset Availability</span>
                    </div>
                    <div class="table-wrapper">
                        <table id="datasetTable">
                            <thead>
                                <tr>
                                    <th>Dataset</th>
                                    <th>Status</th>
                                    <th>Description</th>
                                    <th>Action</th>
                                </tr>
                            </thead>
                            <tbody id="datasetTableBody"></tbody>
                        </table>
                    </div>
                </div>

                <div class="card">
                    <div class="card-header">
                        <span class="card-title">GPU & Hardware</span>
                    </div>
                    <div class="grid" id="gpuInfoGrid"></div>
                </div>
            </div>
        </main>

        <!-- Footer -->
        <footer class="footer">
            <span>LLM Inference Benchmark Dashboard</span>
            <span id="wsStatus">Connecting...</span>
        </footer>
    </div>

    <script>
        // ==================== STATE ====================
        const state = {
            ws: null,
            reconnectAttempts: 0,
            maxReconnectAttempts: 10,
            charts: {},
            config: {},
            history: [],
            currentRunId: null,
        };

        const colorPalette = [
            '#58a6ff', '#bc8cff', '#3fb950', '#f78166', '#d29922', '#a371f7',
            '#79c0ff', '#d2a8ff', '#5cd171', '#ffa657', '#e3b341', '#c4a5ff'
        ];

        // ==================== DOM ELEMENTS ====================
        const els = {
            statusDot: document.getElementById('statusDot'),
            statusText: document.getElementById('statusText'),
            themeToggle: document.getElementById('themeToggle'),
            themeIconSun: document.getElementById('themeIconSun'),
            themeIconMoon: document.getElementById('themeIconMoon'),
            modelSelect: document.getElementById('modelSelect'),
            backendSelect: document.getElementById('backendSelect'),
            quantizationSelect: document.getElementById('quantizationSelect'),
            datasetSelect: document.getElementById('datasetSelect'),
            numPromptsInput: document.getElementById('numPromptsInput'),
            batchSizeInput: document.getElementById('batchSizeInput'),
            maxInputTokensInput: document.getElementById('maxInputTokensInput'),
            maxOutputTokensInput: document.getElementById('maxOutputTokensInput'),
            temperatureInput: document.getElementById('temperatureInput'),
            topPInput: document.getElementById('topPInput'),
            tpSizeInput: document.getElementById('tpSizeInput'),
            ppSizeInput: document.getElementById('ppSizeInput'),
            prefixCachingInput: document.getElementById('prefixCachingInput'),
            chunkedPrefillInput: document.getElementById('chunkedPrefillInput'),
            hardwareProfileSelect: document.getElementById('hardwareProfileSelect'),
            hfTokenInput: document.getElementById('hfTokenInput'),
            startBtn: document.getElementById('startBtn'),
            stopBtn: document.getElementById('stopBtn'),
            progressFill: document.getElementById('progressFill'),
            progressCurrent: document.getElementById('progressCurrent'),
            progressTotal: document.getElementById('progressTotal'),
            tabs: document.getElementById('tabs'),
            wsStatus: document.getElementById('wsStatus'),
        };

        // ==================== INITIALIZATION ====================
        document.addEventListener('DOMContentLoaded', async () => {
            initTheme();
            await loadConfig();
            connectWebSocket();
            setupEventListeners();
            initCharts();
            loadHistory();
        });

        // ==================== THEME ====================
        function initTheme() {
            const saved = localStorage.getItem('theme');
            const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
            const isDark = saved ? saved === 'dark' : prefersDark;
            document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
            updateThemeIcons(isDark);
        }

        function toggleTheme() {
            const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
            document.documentElement.setAttribute('data-theme', isDark ? 'light' : 'dark');
            localStorage.setItem('theme', isDark ? 'light' : 'dark');
            updateThemeIcons(!isDark);
            updateChartThemes();
        }

        function updateThemeIcons(isDark) {
            els.themeIconSun.style.display = isDark ? 'block' : 'none';
            els.themeIconMoon.style.display = isDark ? 'none' : 'block';
        }

        // ==================== WEBSOCKET ====================
        function connectWebSocket() {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${protocol}//${window.location.host}/ws`;
            state.ws = new WebSocket(wsUrl);

            state.ws.onopen = () => {
                console.log('WebSocket connected');
                state.reconnectAttempts = 0;
                els.wsStatus.textContent = '● Connected';
                els.wsStatus.style.color = 'var(--success)';
                // Request initial state
                state.ws.send(JSON.stringify({ type: 'get_config' }));
            };

            state.ws.onmessage = (event) => {
                const msg = JSON.parse(event.data);
                handleWebSocketMessage(msg);
            };

            state.ws.onclose = () => {
                console.log('WebSocket disconnected');
                els.wsStatus.textContent = '○ Disconnected';
                els.wsStatus.style.color = 'var(--fg-muted)';
                attemptReconnect();
            };

            state.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
            };
        }

        function attemptReconnect() {
            if (state.reconnectAttempts >= state.maxReconnectAttempts) {
                els.wsStatus.textContent = '✗ Failed to reconnect';
                els.wsStatus.style.color = 'var(--danger)';
                return;
            }
            state.reconnectAttempts++;
            els.wsStatus.textContent = `⟳ Reconnecting... (${state.reconnectAttempts})`;
            els.wsStatus.style.color = 'var(--warning)';
            setTimeout(connectWebSocket, 1000 * Math.min(state.reconnectAttempts, 5));
        }

        function handleWebSocketMessage(msg) {
            switch (msg.type) {
                case 'config':
                    state.config = msg.data;
                    populateConfigDropdowns();
                    break;
                case 'status':
                    updateStatus(msg.data);
                    break;
                case 'metrics':
                    updateMetrics(msg.data);
                    break;
                case 'history':
                    updateHistoryCharts(msg.data);
                    break;
                case 'pong':
                    // Heartbeat response
                    break;
            }
        }

        // ==================== CONFIG LOADING ====================
        async function loadConfig() {
            try {
                const resp = await fetch('/api/config');
                state.config = await resp.json();
                populateConfigDropdowns();
            } catch (e) {
                console.error('Failed to load config:', e);
            }
        }

        function populateConfigDropdowns() {
            // Models
            const models = state.config.models || {};
            els.modelSelect.innerHTML = Object.entries(models).map(([key, val]) =>
                `<option value="${key}">${val.name || key}</option>`
            ).join('');

            // Backends
            const backends = state.config.backends || ['vllm', 'tensorrt-llm', 'llamacpp', 'mlc-llm', 'tgi', 'ollama'];
            els.backendSelect.innerHTML = backends.map(b => `<option value="${b}">${b}</option>`).join('');

            // Quantization
            const quant = state.config.quantization || ['none', 'awq', 'gptq', 'fp8', 'int8', 'int4', 'gguf-q4_k_m', 'gguf-q8_0'];
            els.quantizationSelect.innerHTML = quant.map(q => `<option value="${q}">${q}</option>`).join('');

            // Datasets
            const datasets = state.config.datasets || ['sharegpt', 'mt-bench', 'humaneval', 'gsm8k', 'mmlu', 'longbench', 'ruler'];
            els.datasetSelect.innerHTML = datasets.map(d => `<option value="${d}">${d}</option>`).join('');

            // Hardware profiles
            const hardware = state.config.hardware || {};
            els.hardwareProfileSelect.innerHTML = '<option value="">Auto-detect</option>' +
                Object.entries(hardware).map(([key, val]) =>
                    `<option value="${key}">${val.name || key}</option>`
                ).join('');
        }

        // ==================== STATUS UPDATES ====================
        function updateStatus(status) {
            if (!status || status.status === 'idle') {
                els.statusDot.className = 'status-dot';
                els.statusText.textContent = 'Idle';
                els.startBtn.disabled = false;
                els.stopBtn.disabled = true;
                els.progressFill.style.width = '0%';
                els.progressCurrent.textContent = '0';
                els.progressTotal.textContent = '0';
                state.currentRunId = null;
                return;
            }

            state.currentRunId = status.run_id;

            switch (status.status) {
                case 'pending':
                    els.statusDot.className = 'status-dot';
                    els.statusText.textContent = 'Pending';
                    break;
                case 'running':
                    els.statusDot.className = 'status-dot running';
                    els.statusText.textContent = 'Running';
                    els.startBtn.disabled = true;
                    els.stopBtn.disabled = false;
                    break;
                case 'completed':
                    els.statusDot.className = 'status-dot completed';
                    els.statusText.textContent = 'Completed';
                    els.startBtn.disabled = false;
                    els.stopBtn.disabled = true;
                    break;
                case 'failed':
                    els.statusDot.className = 'status-dot failed';
                    els.statusText.textContent = 'Failed';
                    els.startBtn.disabled = false;
                    els.stopBtn.disabled = true;
                    break;
                case 'cancelled':
                    els.statusDot.className = 'status-dot';
                    els.statusText.textContent = 'Cancelled';
                    els.startBtn.disabled = false;
                    els.stopBtn.disabled = true;
                    break;
            }

            if (status.total_prompts > 0) {
                const pct = (status.progress * 100).toFixed(1);
                els.progressFill.style.width = `${pct}%`;
                els.progressCurrent.textContent = status.current_prompt;
                els.progressTotal.textContent = status.total_prompts;
            }

            if (status.error) {
                console.error('Benchmark error:', status.error);
            }
        }

        // ==================== METRICS UPDATES ====================
        function updateMetrics(metrics) {
            // Update overview stats
            updateOverviewStats(metrics);

            // Update charts
            updateLiveCharts(metrics);
        }

        function updateOverviewStats(m) {
            const statsHtml = `
                <div class="stat-card accent"><div class="stat-value">${m.ttft_mean.toFixed(1)}</div><div class="stat-label">TTFT Mean (ms)</div></div>
                <div class="stat-card accent"><div class="stat-value">${m.ttft_p50.toFixed(1)}</div><div class="stat-label">TTFT P50 (ms)</div></div>
                <div class="stat-card accent"><div class="stat-value">${m.ttft_p99.toFixed(1)}</div><div class="stat-label">TTFT P99 (ms)</div></div>
                <div class="stat-card accent"><div class="stat-value">${m.tpot_mean.toFixed(1)}</div><div class="stat-label">TPOT Mean (ms)</div></div>
                <div class="stat-card success"><div class="stat-value">${m.requests_per_sec.toFixed(1)}</div><div class="stat-label">Req/s</div></div>
                <div class="stat-card success"><div class="stat-value">${(m.tokens_per_sec/1000).toFixed(1)}k</div><div class="stat-label">Tok/s (k)</div></div>
                <div class="stat-card warning"><div class="stat-value">${m.gpu_memory_used_gb.toFixed(1)}</div><div class="stat-label">GPU Mem (GB)</div></div>
                <div class="stat-card warning"><div class="stat-value">${m.gpu_utilization.toFixed(0)}%</div><div class="stat-label">GPU Util</div></div>
            `;
            document.getElementById('overviewStats').innerHTML = statsHtml;
        }

        // ==================== CHARTS ====================
        function initCharts() {
            const chartDefaults = {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 300, easing: 'easeOutQuart' },
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: 'var(--bg-card)',
                        titleColor: 'var(--fg-primary)',
                        bodyColor: 'var(--fg-secondary)',
                        borderColor: 'var(--border)',
                        borderWidth: 1,
                        padding: 12,
                        cornerRadius: 8,
                        displayColors: true,
                    }
                },
                scales: {
                    x: {
                        type: 'time',
                        time: { unit: 'second', displayFormats: { second: 'HH:mm:ss' } },
                        grid: { color: 'var(--border)', drawBorder: false },
                        ticks: { color: 'var(--fg-muted)', font: { size: 10, family: 'JetBrains Mono' }, maxRotation: 0 },
                        border: { color: 'var(--border)' },
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: 'var(--border)', drawBorder: false },
                        ticks: { color: 'var(--fg-muted)', font: { size: 10, family: 'JetBrains Mono' } },
                        border: { display: false },
                    }
                },
            };

            // Overview Latency Chart
            state.charts.overviewLatency = new Chart(document.getElementById('overviewLatencyChart'), {
                type: 'line',
                data: { datasets: [] },
                options: { ...chartDefaults, scales: { ...chartDefaults.scales, y: { ...chartDefaults.scales.y, title: { display: true, text: 'Latency (ms)', color: 'var(--fg-muted)', font: { size: 10 } } } } }
            });
            createLegend('overviewLatencyLegend', ['TTFT Mean', 'TTFT P99', 'TPOT Mean', 'E2E Mean'], colorPalette);

            // Overview Throughput Chart
            state.charts.overviewThroughput = new Chart(document.getElementById('overviewThroughputChart'), {
                type: 'line',
                data: { datasets: [] },
                options: { ...chartDefaults, scales: { ...chartDefaults.scales, y: { ...chartDefaults.scales.y, title: { display: true, text: 'Throughput', color: 'var(--fg-muted)', font: { size: 10 } } } } }
            });
            createLegend('overviewThroughputLegend', ['Req/s', 'Tok/s (k)'], [colorPalette[0], colorPalette[2]]);

            // Latency Charts
            state.charts.ttft = createLineChart('ttftChart', 'ttftLegend', ['TTFT Current', 'TTFT Mean', 'TTFT P50', 'TTFT P90', 'TTFT P99']);
            state.charts.tpot = createLineChart('tpotChart', 'tpotLegend', ['TPOT Current', 'TPOT Mean', 'TPOT P50', 'TPOT P90', 'TPOT P99']);
            state.charts.e2e = createLineChart('e2eChart', 'e2eLegend', ['E2E Current', 'E2E Mean']);

            // Throughput Charts
            state.charts.rps = createLineChart('rpsChart', 'rpsLegend', ['Requests/s']);
            state.charts.tps = createLineChart('tpsChart', 'tpsLegend', ['Tokens/s']);

            // Memory Charts
            state.charts.gpuMem = createLineChart('gpuMemChart', 'gpuMemLegend', ['GPU Used (GB)', 'GPU Peak (GB)']);
            state.charts.kvCache = createLineChart('kvCacheChart', 'kvCacheLegend', ['KV Cache (GB)', 'Hit Rate']);

            // System Charts
            state.charts.gpuUtil = createLineChart('gpuUtilChart', 'gpuUtilLegend', ['GPU Util (%)']);
            state.charts.gpuTemp = createLineChart('gpuTempChart', 'gpuTempLegend', ['GPU Temp (°C)']);
            state.charts.gpuPower = createLineChart('gpuPowerChart', 'gpuPowerLegend', ['GPU Power (W)']);
            state.charts.cpuUtil = createLineChart('cpuUtilChart', 'cpuUtilLegend', ['CPU Util (%)']);
        }

        function createLineChart(canvasId, legendId, labels) {
            const ctx = document.getElementById(canvasId).getContext('2d');
            const datasets = labels.map((label, i) => ({
                label, data: [], borderColor: colorPalette[i % colorPalette.length],
                backgroundColor: colorPalette[i % colorPalette.length] + '22',
                borderWidth: 2, fill: true, tension: 0.3, pointRadius: 0,
            }));
            createLegend(legendId, labels, colorPalette);
            return new Chart(ctx, {
                type: 'line',
                data: { datasets },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: { duration: 200, easing: 'easeOutQuart' },
                    interaction: { mode: 'index', intersect: false },
                    plugins: { legend: { display: false }, tooltip: { backgroundColor: 'var(--bg-card)', titleColor: 'var(--fg-primary)', bodyColor: 'var(--fg-secondary)', borderColor: 'var(--border)', borderWidth: 1, padding: 12, cornerRadius: 8 } },
                    scales: {
                        x: { type: 'time', time: { unit: 'second' }, grid: { color: 'var(--border)' }, ticks: { color: 'var(--fg-muted)', font: { size: 10 } } },
                        y: { beginAtZero: true, grid: { color: 'var(--border)' }, ticks: { color: 'var(--fg-muted)', font: { size: 10 } } }
                    }
                }
            });
        }

        function createLegend(containerId, labels, colors) {
            const container = document.getElementById(containerId);
            container.innerHTML = labels.map((label, i) => `
                <span class="legend-item">
                    <span class="legend-color" style="background:${colors[i % colors.length]}"></span>
                    ${label}
                </span>
            `).join('');
        }

        function updateLiveCharts(m) {
            const ts = m.timestamp * 1000; // Chart.js expects ms
            const maxPoints = 300;

            // Overview Latency
            addChartPoint(state.charts.overviewLatency, 0, ts, m.ttft_mean, maxPoints);
            addChartPoint(state.charts.overviewLatency, 1, ts, m.ttft_p99, maxPoints);
            addChartPoint(state.charts.overviewLatency, 2, ts, m.tpot_mean, maxPoints);
            addChartPoint(state.charts.overviewLatency, 3, ts, m.e2e_mean, maxPoints);

            // Overview Throughput
            addChartPoint(state.charts.overviewThroughput, 0, ts, m.requests_per_sec, maxPoints);
            addChartPoint(state.charts.overviewThroughput, 1, ts, m.tokens_per_sec / 1000, maxPoints);

            // Latency charts
            addChartPoint(state.charts.ttft, 0, ts, m.ttft_current, maxPoints);
            addChartPoint(state.charts.ttft, 1, ts, m.ttft_mean, maxPoints);
            addChartPoint(state.charts.ttft, 2, ts, m.ttft_p50, maxPoints);
            addChartPoint(state.charts.ttft, 3, ts, m.ttft_p90, maxPoints);
            addChartPoint(state.charts.ttft, 4, ts, m.ttft_p99, maxPoints);

            addChartPoint(state.charts.tpot, 0, ts, m.tpot_current, maxPoints);
            addChartPoint(state.charts.tpot, 1, ts, m.tpot_mean, maxPoints);
            addChartPoint(state.charts.tpot, 2, ts, m.tpot_p50, maxPoints);
            addChartPoint(state.charts.tpot, 3, ts, m.tpot_p90, maxPoints);
            addChartPoint(state.charts.tpot, 4, ts, m.tpot_p99, maxPoints);

            addChartPoint(state.charts.e2e, 0, ts, m.e2e_current, maxPoints);
            addChartPoint(state.charts.e2e, 1, ts, m.e2e_mean, maxPoints);

            // Throughput
            addChartPoint(state.charts.rps, 0, ts, m.requests_per_sec, maxPoints);
            addChartPoint(state.charts.tps, 0, ts, m.tokens_per_sec, maxPoints);

            // Memory
            addChartPoint(state.charts.gpuMem, 0, ts, m.gpu_memory_used_gb, maxPoints);
            addChartPoint(state.charts.gpuMem, 1, ts, m.gpu_memory_peak_gb, maxPoints);
            addChartPoint(state.charts.kvCache, 0, ts, m.kv_cache_used_gb, maxPoints);
            addChartPoint(state.charts.kvCache, 1, ts, m.kv_cache_hit_rate * 100, maxPoints);

            // System
            addChartPoint(state.charts.gpuUtil, 0, ts, m.gpu_utilization, maxPoints);
            addChartPoint(state.charts.gpuTemp, 0, ts, m.gpu_temperature, maxPoints);
            addChartPoint(state.charts.gpuPower, 0, ts, m.gpu_power_watts, maxPoints);
            addChartPoint(state.charts.cpuUtil, 0, ts, m.cpu_utilization, maxPoints);

            // Update all charts
            Object.values(state.charts).forEach(c => c.update('none'));
        }

        function addChartPoint(chart, datasetIndex, timestamp, value, maxPoints) {
            if (!chart.data.datasets[datasetIndex]) return;
            const data = chart.data.datasets[datasetIndex].data;
            data.push({ x: timestamp, y: value });
            if (data.length > maxPoints) data.shift();
        }

        function updateHistoryCharts(history) {
            if (!history || !history.timestamp || history.timestamp.length === 0) return;
            // Could populate charts with historical data here
        }

        function updateChartThemes() {
            Object.values(state.charts).forEach(chart => {
                chart.options.scales.x.ticks.color = getComputedStyle(document.documentElement).getPropertyValue('--fg-muted').trim();
                chart.options.scales.y.ticks.color = getComputedStyle(document.documentElement).getPropertyValue('--fg-muted').trim();
                chart.options.scales.x.grid.color = getComputedStyle(document.documentElement).getPropertyValue('--border').trim();
                chart.options.scales.y.grid.color = getComputedStyle(document.documentElement).getPropertyValue('--border').trim();
                chart.options.plugins.tooltip.backgroundColor = getComputedStyle(document.documentElement).getPropertyValue('--bg-card').trim();
                chart.options.plugins.tooltip.titleColor = getComputedStyle(document.documentElement).getPropertyValue('--fg-primary').trim();
                chart.options.plugins.tooltip.bodyColor = getComputedStyle(document.documentElement).getPropertyValue('--fg-secondary').trim();
                chart.options.plugins.tooltip.borderColor = getComputedStyle(document.documentElement).getPropertyValue('--border').trim();
                chart.update();
            });
        }

        // ==================== HISTORY ====================
        async function loadHistory() {
            try {
                const resp = await fetch('/api/results');
                const data = await resp.json();
                state.history = data.results || [];
                renderHistoryTable();
            } catch (e) {
                console.error('Failed to load history:', e);
            }
        }

        // ==================== ENVIRONMENT ====================
        async function loadEnvironment() {
            try {
                const resp = await fetch('/api/environment');
                const env = await resp.json();
                renderSystemInfo(env.system, env.gpu);
                renderBackendTable(env.backends);
                renderDatasetTable(env.datasets);
            } catch (e) {
                console.error('Failed to load environment:', e);
            }
        }

        function renderSystemInfo(system, gpu) {
            const grid = document.getElementById('systemInfoGrid');
            if (!grid) return;

            const info = [
                { label: 'Platform', value: system?.platform || 'Unknown' },
                { label: 'Python Version', value: system?.python_version?.split(' ')[0] || 'Unknown' },
                { label: 'Python Executable', value: system?.python_executable || 'Unknown' },
            ];

            if (gpu?.available && gpu.devices?.length > 0) {
                gpu.devices.forEach((dev, i) => {
                    info.push({ label: `GPU ${i}`, value: `${dev.name} (${dev.memory_total_mb} MB)` });
                });
                if (gpu.driver_version) info.push({ label: 'NVIDIA Driver', value: gpu.driver_version });
                if (gpu.cuda_version) info.push({ label: 'CUDA Version', value: gpu.cuda_version });
            } else {
                info.push({ label: 'GPU', value: 'Not detected' });
            }

            grid.innerHTML = info.map(item => `
                <div class="stat-card" style="text-align: left; min-width: 200px;">
                    <div class="stat-label">${item.label}</div>
                    <div class="stat-value" style="font-size: 14px;">${item.value}</div>
                </div>
            `).join('');
        }

        function renderBackendTable(backends) {
            const tbody = document.getElementById('backendTableBody');
            if (!tbody) return;

            tbody.innerHTML = Object.entries(backends).map(([key, b]) => {
                const statusBadge = b.installed
                    ? `<span class="badge badge-completed">Installed</span>`
                    : `<span class="badge badge-failed">Missing</span>`;

                let version = b.version || 'N/A';
                let installBtn = '';
                if (!b.installed) {
                    const methods = b.install_methods || [];
                    const method = methods[0];
                    installBtn = `
                        <button class="btn btn-primary" onclick="installBackend('${key}', '${method.name}')" style="font-size: 11px; padding: 4px 8px;">
                            Install (${method.name})
                        </button>
                    `;
                } else {
                    installBtn = '<span style="color: var(--fg-muted); font-size: 11px;">✓ Ready</span>';
                }

                const methods = b.install_methods || [];
                const methodsHtml = methods.map(m => `<code style="font-size: 10px;">${m.command}</code>`).join('<br>');

                return `
                    <tr>
                        <td><strong>${b.name}</strong><br><span style="color: var(--fg-muted); font-size: 11px;">${b.description}</span></td>
                        <td>${statusBadge}</td>
                        <td><code>${version}</code></td>
                        <td><div style="max-height: 100px; overflow: auto; font-size: 10px;">${methodsHtml}</div></td>
                        <td style="color: var(--fg-muted); font-size: 11px;">${b.requirements}<br>${b.hardware_notes}</td>
                        <td>${installBtn}</td>
                    </tr>
                `;
            }).join('');
        }

        function renderDatasetTable(datasets) {
            const tbody = document.getElementById('datasetTableBody');
            if (!tbody) return;

            tbody.innerHTML = Object.entries(datasets).map(([key, d]) => {
                const statusBadge = d.available
                    ? `<span class="badge badge-completed">Available</span>`
                    : `<span class="badge badge-failed">Missing</span>`;

                let actionBtn = '';
                if (!d.available) {
                    actionBtn = `<button class="btn btn-secondary" onclick="installDataset('${key}')" style="font-size: 11px; padding: 4px 8px;">Auto-install on use</button>`;
                } else {
                    actionBtn = '<span style="color: var(--fg-muted); font-size: 11px;">✓ Ready</span>';
                }

                return `
                    <tr>
                        <td><strong>${d.name}</strong><br><span style="color: var(--fg-muted); font-size: 11px;">${d.description}</span></td>
                        <td>${statusBadge}</td>
                        <td style="color: var(--fg-secondary); font-size: 11px;">${d.source}</td>
                        <td>${actionBtn}</td>
                    </tr>
                `;
            }).join('');
        }

        async function installBackend(backend, method) {
            const btn = event.target;
            btn.disabled = true;
            btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" style="animation:spin 1s linear infinite;"><circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="3" fill="none" stroke-dasharray="30" stroke-dashoffset="30"></circle></svg> Installing...';

            try {
                const resp = await fetch('/api/environment/install', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ backend, method }),
                });
                const result = await resp.json();

                if (result.success) {
                    btn.innerHTML = '<span style="color: var(--success);">✓ Installed</span>';
                    setTimeout(() => loadEnvironment(), 1000);
                } else {
                    btn.disabled = false;
                    btn.innerHTML = `Retry (${method})`;
                    alert('Installation failed: ' + (result.error || 'Unknown error'));
                }
            } catch (e) {
                btn.disabled = false;
                btn.innerHTML = `Retry (${method})`;
                alert('Installation failed: ' + e.message);
            }
        }

        function installDataset(dataset) {
            alert('Datasets are automatically downloaded from Hugging Face when a benchmark runs. No manual installation needed.');
        }

        function renderHistoryTable() {
            const tbody = document.querySelector('#historyTable tbody');
            tbody.innerHTML = state.history.map(r => `
                <tr data-run-id="${r.run_id}" style="cursor: pointer;" onclick="showErrorDetails('${r.run_id}')">
                    <td><code>${r.run_id}</code></td>
                    <td>${r.model || 'N/A'}</td>
                    <td><span class="badge badge-${r.backend?.replace('_', '-') || 'completed'}">${r.backend || 'N/A'}</span></td>
                    <td>${r.dataset || 'N/A'}</td>
                    <td>-</td><td>-</td><td>-</td><td>-</td><td>-</td>
                    <td><span class="badge badge-${r.status}">${r.status}</span></td>
                    <td>${r.timestamp ? new Date(r.timestamp).toLocaleString() : 'N/A'}</td>
                </tr>
            `).join('');
        }

        async function showErrorDetails(runId) {
            // Update active row
            document.querySelectorAll('#historyTable tbody tr').forEach(tr => tr.style.background = '');
            const row = document.querySelector(`#historyTable tbody tr[data-run-id="${runId}"]`);
            if (row) row.style.background = 'var(--accent-dim)';

            // Check if run has error
            const run = state.history.find(r => r.run_id === runId);
            if (!run || run.status !== 'failed') {
                document.getElementById('errorCard').style.display = 'none';
                document.getElementById('errorEmpty').style.display = 'block';
                return;
            }

            try {
                const resp = await fetch(`/api/error/${runId}`);
                const errorData = await resp.json();

                document.getElementById('errorCard').style.display = 'block';
                document.getElementById('errorEmpty').style.display = 'none';

                // Error message
                document.getElementById('errorMessage').textContent = errorData.error || 'Unknown error';

                // Stack trace
                document.getElementById('errorTraceback').textContent = errorData.traceback || 'No traceback available';

                // Configuration
                const configTable = document.getElementById('errorConfigTable');
                const config = errorData.config || {};
                configTable.innerHTML = Object.entries(config).map(([key, value]) => `
                    <tr>
                        <td style="padding: 4px 12px 4px 0; color: var(--fg-muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; width: 30%;">${key}</td>
                        <td style="padding: 4px 0; font-family: 'JetBrains Mono', monospace; font-size: 11px;">${value}</td>
                    </tr>
                `).join('');

                // Suggested fixes
                const suggestions = generateErrorSuggestions(errorData);
                document.getElementById('errorSuggestions').innerHTML = suggestions.map(s => `<li>${s}</li>`).join('');

            } catch (e) {
                console.error('Failed to load error details:', e);
            }
        }

        function generateErrorSuggestions(errorData) {
            const suggestions = [];
            const error = (errorData.error || '').toLowerCase();
            const model = errorData.model || '';

            if (error.includes('authentication') || error.includes('hf_token') || error.includes('401') || error.includes('403')) {
                suggestions.push('Set HF_TOKEN environment variable with your Hugging Face token');
                suggestions.push('Run: export HF_TOKEN="your_token_here" (Linux/Mac) or set HF_TOKEN=your_token_here (Windows)');
                suggestions.push('Or use a public model like "Qwen/Qwen2.5-1.5B-Instruct" or "microsoft/Phi-3-mini-4k-instruct"');
            }
            if (error.includes('cuda') || error.includes('gpu') || error.includes('out of memory') || error.includes('oom')) {
                suggestions.push('Reduce batch size (--batch-size 1)');
                suggestions.push('Use quantization (--quantization int4 or --quantization gguf-q4_k_m)');
                suggestions.push('Reduce max input/output tokens');
                suggestions.push('Try llama.cpp backend for CPU inference');
            }
            if (error.includes('model') && error.includes('not found')) {
                suggestions.push('Check model name spelling');
                suggestions.push('Ensure model exists on Hugging Face Hub');
                suggestions.push('Try a known model like "Qwen/Qwen2.5-1.5B-Instruct"');
            }
            if (error.includes('connection') || error.includes('timeout') || error.includes('refused')) {
                suggestions.push('Check if backend server is running (vLLM, TGI, Ollama)');
                suggestions.push('Verify port and host configuration');
                suggestions.push('Check firewall/network settings');
            }
            if (error.includes('quantization') || error.includes('unsupported')) {
                suggestions.push('Try a different quantization method');
                suggestions.push('Some backends only support specific quantization formats');
                suggestions.push('Use "none" for no quantization');
            }
            if (error.includes('tensorrt') || error.includes('trtllm')) {
                suggestions.push('Ensure TensorRT-LLM is properly installed');
                suggestions.push('Check model compatibility with TensorRT-LLM');
                suggestions.push('Try vLLM backend as alternative');
            }

            if (suggestions.length === 0) {
                suggestions.push('Check the full error message and traceback above');
                suggestions.push('Consult backend documentation for specific error codes');
                suggestions.push('Try running with a simpler configuration first');
            }

            return suggestions;
        }

        // ==================== EVENT LISTENERS ====================
        function setupEventListeners() {
            // Theme toggle
            els.themeToggle.addEventListener('click', toggleTheme);

            // Tab switching
            els.tabs.addEventListener('click', (e) => {
                const tab = e.target.closest('.tab');
                if (!tab) return;
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
                tab.classList.add('active');
                document.getElementById(`panel-${tab.dataset.tab}`).classList.add('active');
            });

            // Start benchmark
            els.startBtn.addEventListener('click', startBenchmark);

            // Stop benchmark
            els.stopBtn.addEventListener('click', stopBenchmark);

            // Model change -> update defaults
            els.modelSelect.addEventListener('change', async () => {
                const model = els.modelSelect.value;
                const modelCfg = state.config.models?.[model];
                if (modelCfg) {
                    els.maxInputTokensInput.value = modelCfg.max_input_tokens || 2048;
                    els.maxOutputTokensInput.value = modelCfg.max_output_tokens || 512;
                }
            });

            // Environment tab - load on first click
            let environmentLoaded = false;
            document.querySelector('[data-tab="environment"]').addEventListener('click', async () => {
                if (!environmentLoaded) {
                    await loadEnvironment();
                    environmentLoaded = true;
                }
            });

            // Refresh backends button
            const refreshBtn = document.getElementById('refreshBackendsBtn');
            if (refreshBtn) {
                refreshBtn.addEventListener('click', async () => {
                    await loadEnvironment();
                });
            }
        }

        async function startBenchmark() {
            const hfToken = els.hfTokenInput?.value?.trim();
            const config = {
                model: els.modelSelect.value,
                backend: els.backendSelect.value,
                dataset: els.datasetSelect.value,
                num_prompts: parseInt(els.numPromptsInput.value),
                batch_size: parseInt(els.batchSizeInput.value),
                max_input_tokens: parseInt(els.maxInputTokensInput.value),
                max_output_tokens: parseInt(els.maxOutputTokensInput.value),
                temperature: parseFloat(els.temperatureInput.value),
                top_p: parseFloat(els.topPInput.value),
                quantization: els.quantizationSelect.value || null,
                tensor_parallel_size: parseInt(els.tpSizeInput.value),
                pipeline_parallel_size: parseInt(els.ppSizeInput.value),
                enable_prefix_caching: els.prefixCachingInput.checked,
                enable_chunked_prefill: els.chunkedPrefillInput.checked,
                hardware_profile: els.hardwareProfileSelect.value || null,
                hf_token: hfToken || null,
            };

            try {
                els.startBtn.disabled = true;
                els.startBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" style="animation:spin 1s linear infinite;"><circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="3" fill="none" stroke-dasharray="30" stroke-dashoffset="30"></circle></svg> Starting...`;
                const resp = await fetch('/api/benchmark/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(config),
                });
                const result = await resp.json();
                if (!resp.ok) throw new Error(result.error || 'Failed to start');
                console.log('Benchmark started:', result.run_id);
            } catch (e) {
                console.error('Start failed:', e);
                alert('Failed to start benchmark: ' + e.message);
                els.startBtn.disabled = false;
                els.startBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21"></polygon></svg> Start Benchmark`;
            }
        }

        async function stopBenchmark() {
            try {
                await fetch('/api/benchmark/stop', { method: 'POST' });
            } catch (e) {
                console.error('Stop failed:', e);
            }
        }

        // Spin animation for loading
        const style = document.createElement('style');
        style.textContent = '@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }';
        document.head.appendChild(style);
    </script>
</body>
</html>
"""


async def create_dashboard_app(config: DashboardConfig = None) -> web.Application:
    """Create and configure the dashboard application."""
    config = config or DashboardConfig()
    server = DashboardServer(config)
    return server.app


async def run_dashboard(config: DashboardConfig = None):
    """Run the dashboard server."""
    config = config or DashboardConfig()
    app = await create_dashboard_app(config)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, config.host, config.port)
    await site.start()

    logger.info(f"Dashboard running at http://{config.host}:{config.port}")

    # Handle shutdown
    loop = asyncio.get_event_loop()
    stop_event = asyncio.Event()

    def signal_handler():
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, signal_handler)
        except NotImplementedError:
            pass  # Windows

    await stop_event.wait()

    await runner.cleanup()
    logger.info("Dashboard stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = DashboardConfig()
    asyncio.run(run_dashboard(config))