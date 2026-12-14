#!/usr/bin/env python3
"""
LLM Inference Benchmark - Main Entry Point

Benchmark LLM inference across multiple backends with comprehensive metrics.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from backends import get_backend, BaseBackend, BackendConfig
from datasets import get_dataset, BaseDataset
from metrics import MetricsCollector, LatencyMetrics, ThroughputMetrics, SystemMetrics
from deployment import ModelDownloader, Quantizer, ServerManager
from reporting import JSONReporter, HTMLReporter, PrometheusExporter, run_dashboard, DashboardConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    model: str
    backend: str
    dataset: str
    num_prompts: int = 100
    max_input_tokens: int = 2048
    max_output_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    quantization: Optional[str] = None
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    batch_size: int = 1
    enable_prefix_caching: bool = False
    enable_chunked_prefill: bool = False
    profile: Optional[str] = None  # nsight, ncu, nvml
    profile_duration: int = 60  # seconds
    monitor_interval_ms: int = 100
    output: str = "results.json"
    output_format: str = "json"  # json, csv, html, prometheus
    config_file: Optional[str] = None
    hardware_profile: Optional[str] = None
    seed: int = 42
    hf_token: Optional[str] = None  # Hugging Face token for private/gated models


class BenchmarkRunner:
    """Orchestrates the full benchmark workflow."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.backend: Optional[BaseBackend] = None
        self.dataset: Optional[BaseDataset] = None
        self.metrics_collector: Optional[MetricsCollector] = None
        self.server_manager: Optional[ServerManager] = None
        self.results: Dict[str, Any] = {}

    async def run(self) -> Dict[str, Any]:
        """Execute the complete benchmark workflow."""
        logger.info(f"Starting benchmark: {self.config.model} on {self.config.backend}")

        try:
            # 1. Load configurations
            await self._load_configs()

            # 2. Prepare model (download, quantize if needed)
            model_path = await self._prepare_model()

            # 3. Initialize backend
            await self._initialize_backend(model_path)

            # 4. Load dataset
            await self._load_dataset()

            # 5. Start profiling if requested
            profiler_task = None
            if self.config.profile:
                profiler_task = await self._start_profiling()

            # 6. Start system monitoring
            monitor_task = await self._start_monitoring()

            # 7. Run benchmark
            await self._run_benchmark()

            # 8. Stop monitoring
            await self._stop_monitoring(monitor_task)

            # 9. Stop profiling
            if profiler_task:
                await self._stop_profiling(profiler_task)

            # 10. Generate report
            await self._generate_report()

            logger.info("Benchmark completed successfully")
            return self.results

        except Exception as e:
            import traceback
            error_traceback = traceback.format_exc()
            logger.error(f"Benchmark failed: {e}", exc_info=True)

            # Save error result before raising
            self.results["error"] = str(e)
            self.results["traceback"] = error_traceback
            if "metadata" not in self.results:
                self.results["metadata"] = {}
            self.results["metadata"].update({
                "model": self.config.model,
                "backend": self.config.backend,
                "dataset": self.config.dataset,
                "num_prompts": self.config.num_prompts,
                "max_input_tokens": self.config.max_input_tokens,
                "max_output_tokens": self.config.max_output_tokens,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "quantization": self.config.quantization,
                "tensor_parallel_size": self.config.tensor_parallel_size,
                "pipeline_parallel_size": self.config.pipeline_parallel_size,
                "batch_size": self.config.batch_size,
                "timestamp": datetime.utcnow().isoformat() + "Z",
            })

            # Write error to output file
            output_path = Path(self.config.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if self.config.output_format in ("json", "all"):
                import json
                with open(output_path, "w") as f:
                    json.dump(self.results, f, indent=2, default=str)

            raise
        finally:
            await self._cleanup()

    async def _load_configs(self):
        """Load model, hardware, and benchmark configurations."""
        config_dir = Path(__file__).parent.parent / "configs"

        if self.config.config_file:
            with open(self.config.config_file) as f:
                user_config = yaml.safe_load(f)
                # Merge with CLI args (CLI takes precedence)
                for key, value in user_config.items():
                    if not hasattr(self.config, key) or getattr(self.config, key) is None:
                        setattr(self.config, key, value)

        # Load model config
        models_config = config_dir / "models.yaml"
        if models_config.exists():
            with open(models_config) as f:
                models = yaml.safe_load(f)
                if self.config.model in models.get("models", {}):
                    model_cfg = models["models"][self.config.model]
                    # Apply defaults from model config
                    for key, value in model_cfg.items():
                        if not hasattr(self.config, key) or getattr(self.config, key) is None:
                            setattr(self.config, key, value)

        # Load hardware profile
        if self.config.hardware_profile:
            hw_config = config_dir / "hardware.yaml"
            if hw_config.exists():
                with open(hw_config) as f:
                    hw = yaml.safe_load(f)
                    if self.config.hardware_profile in hw.get("hardware", {}):
                        self.results["hardware"] = hw["hardware"][self.config.hardware_profile]

    async def _prepare_model(self) -> str:
        """Download and optionally quantize the model."""
        downloader = ModelDownloader(cache_dir=Path.home() / ".cache" / "inference-benchmark" / "models")
        model_path = await downloader.download(self.config.model, token=self.config.hf_token)

        # Skip local quantization for pre-quantized models from HF
        prequant_markers = ["AWQ", "GPTQ", "FP8", "INT8", "INT4", "awq", "gptq", "fp8", "int8", "int4"]
        is_prequantized = any(marker in self.config.model for marker in prequant_markers)

        if self.config.quantization and self.config.quantization != "none" and not is_prequantized:
            quantizer = Quantizer()
            model_path = await quantizer.quantize(
                model_path=model_path,
                method=self.config.quantization,
                backend=self.config.backend
            )
        elif is_prequantized and self.config.quantization and self.config.quantization != "none":
            logger.info(f"Model appears pre-quantized ({self.config.model}), skipping local quantization")

        return model_path

    async def _initialize_backend(self, model_path: str):
        """Initialize the inference backend."""
        backend_config = BackendConfig(
            model_path=model_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            pipeline_parallel_size=self.config.pipeline_parallel_size,
            max_model_len=self.config.max_input_tokens + self.config.max_output_tokens,
            enable_prefix_caching=self.config.enable_prefix_caching,
            enable_chunked_prefill=self.config.enable_chunked_prefill,
            quantization=self.config.quantization,
            gpu_memory_utilization=0.9,
        )

        self.backend = get_backend(self.config.backend, backend_config)
        await self.backend.initialize()
        logger.info(f"Backend {self.config.backend} initialized")

    async def _load_dataset(self):
        """Load the benchmark dataset."""
        self.dataset = get_dataset(self.config.dataset)
        await self.dataset.prepare(
            num_samples=self.config.num_prompts,
            max_input_tokens=self.config.max_input_tokens,
            seed=self.config.seed
        )
        logger.info(f"Dataset {self.config.dataset} loaded with {len(self.dataset)} samples")

    async def _start_profiling(self) -> asyncio.Task:
        """Start hardware profiling."""
        from metrics.profiler import Profiler

        profiler = Profiler(
            backend=self.config.profile,
            output_dir=Path(self.config.output).parent / "traces",
            duration=self.config.profile_duration
        )
        task = asyncio.create_task(profiler.start())
        logger.info(f"Started {self.config.profile} profiling")
        return task

    async def _stop_profiling(self, task: asyncio.Task):
        """Stop hardware profiling."""
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        logger.info("Profiling stopped")

    async def _start_monitoring(self) -> asyncio.Task:
        """Start system metrics monitoring."""
        self.metrics_collector = MetricsCollector(
            interval_ms=self.config.monitor_interval_ms
        )
        task = asyncio.create_task(self.metrics_collector.start())
        return task

    async def _stop_monitoring(self, task: asyncio.Task):
        """Stop system metrics monitoring."""
        if self.metrics_collector:
            system_metrics = await self.metrics_collector.stop()
            self.results["system"] = asdict(system_metrics)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _run_benchmark(self):
        """Execute the benchmark iterations."""
        if not self.backend or not self.dataset:
            raise RuntimeError("Backend or dataset not initialized")

        prompts = self.dataset.get_prompts()
        sampling_params = {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_output_tokens,
        }

        # Warmup
        logger.info("Running warmup...")
        warmup_prompts = prompts[:min(5, len(prompts))]
        await self.backend.generate(warmup_prompts, sampling_params)

        # Benchmark
        logger.info(f"Running benchmark with {len(prompts)} prompts...")
        start_time = time.time()

        latency_metrics = LatencyMetrics()
        throughput_metrics = ThroughputMetrics()

        # Process in batches
        for i in range(0, len(prompts), self.config.batch_size):
            batch = prompts[i:i + self.config.batch_size]

            batch_start = time.time()
            outputs = await self.backend.generate(batch, sampling_params)
            batch_end = time.time()

            # Record latency per request
            for j, output in enumerate(outputs):
                ttft = output.get("ttft", 0)
                tpot = output.get("tpot", 0)
                e2e = batch_end - batch_start  # Approximate

                latency_metrics.record(ttft=ttft, tpot=tpot, e2e=e2e)
                throughput_metrics.record(
                    input_tokens=output.get("input_tokens", 0),
                    output_tokens=output.get("output_tokens", 0),
                    duration=e2e
                )

            if (i // self.config.batch_size) % 10 == 0:
                logger.info(f"Progress: {i + len(batch)}/{len(prompts)}")

        total_time = time.time() - start_time

        self.results["latency"] = asdict(latency_metrics.compute())
        self.results["throughput"] = asdict(throughput_metrics.compute(total_time))
        self.results["metadata"] = {
            "model": self.config.model,
            "backend": self.config.backend,
            "dataset": self.config.dataset,
            "num_prompts": self.config.num_prompts,
            "max_input_tokens": self.config.max_input_tokens,
            "max_output_tokens": self.config.max_output_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "quantization": self.config.quantization,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "pipeline_parallel_size": self.config.pipeline_parallel_size,
            "batch_size": self.config.batch_size,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "total_benchmark_time_sec": total_time,
        }

    async def _generate_report(self):
        """Generate output report in specified format."""
        output_path = Path(self.config.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Add metadata if not present
        if "metadata" not in self.results:
            self.results["metadata"] = {
                "model": self.config.model,
                "backend": self.config.backend,
                "dataset": self.config.dataset,
                "num_prompts": self.config.num_prompts,
                "max_input_tokens": self.config.max_input_tokens,
                "max_output_tokens": self.config.max_output_tokens,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "quantization": self.config.quantization,
                "tensor_parallel_size": self.config.tensor_parallel_size,
                "pipeline_parallel_size": self.config.pipeline_parallel_size,
                "batch_size": self.config.batch_size,
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }

        if self.config.output_format in ("json", "all"):
            reporter = JSONReporter()
            await reporter.write(self.results, output_path)
            logger.info(f"JSON report written to {output_path}")

        if self.config.output_format in ("html", "all"):
            html_path = output_path.with_suffix(".html")
            reporter = HTMLReporter()
            await reporter.write(self.results, html_path)
            logger.info(f"HTML report written to {html_path}")

        if self.config.output_format in ("prometheus", "all"):
            exporter = PrometheusExporter()
            await exporter.write(self.results, output_path.with_suffix(".prom"))
            logger.info(f"Prometheus metrics written")

    async def _cleanup(self):
        """Clean up resources."""
        if self.backend:
            await self.backend.shutdown()
        if self.server_manager:
            await self.server_manager.stop_all()


def parse_args() -> BenchmarkConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="LLM Inference Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Model & Backend
    parser.add_argument("--model", required=True, help="Model name or path (HF ID or local path)")
    parser.add_argument("--backend", default="vllm", choices=[
        "vllm", "tensorrt-llm", "llamacpp", "mlc-llm", "tgi", "ollama"
    ], help="Inference backend")
    parser.add_argument("--quantization", choices=[
        "none", "awq", "gptq", "fp8", "int8", "int4", "q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q6_k", "q8_0"
    ], help="Quantization method")

    # Dataset
    parser.add_argument("--dataset", default="sharegpt", choices=[
        "sharegpt", "mt-bench", "humaneval", "gsm8k", "mmlu", "longbench", "ruler"
    ], help="Benchmark dataset")
    parser.add_argument("--num-prompts", type=int, default=100, help="Number of prompts to benchmark")

    # Generation params
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)

    # Parallelism
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)

    # Optimization flags
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enable-chunked-prefill", action="store_true")

    # Profiling
    parser.add_argument("--profile", choices=["nsight", "ncu", "nvml"], help="Profiler to use")
    parser.add_argument("--profile-duration", type=int, default=60, help="Profiling duration in seconds")
    parser.add_argument("--monitor-interval-ms", type=int, default=100)

    # Output
    parser.add_argument("--output", default="results.json", help="Output file path")
    parser.add_argument("--output-format", default="json", choices=["json", "csv", "html", "prometheus", "all"])
    parser.add_argument("--config-file", help="YAML config file")
    parser.add_argument("--hardware-profile", help="Hardware profile name from configs/hardware.yaml")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    return BenchmarkConfig(**vars(args))


async def main():
    config = parse_args()
    runner = BenchmarkRunner(config)
    results = await runner.run()

    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    print(f"Model: {results['metadata']['model']}")
    print(f"Backend: {results['metadata']['backend']}")
    print(f"Dataset: {results['metadata']['dataset']}")
    print(f"Prompts: {results['metadata']['num_prompts']}")
    print("-"*60)
    print(f"TTFT (ms): mean={results['latency']['ttft']['mean']:.1f}, "
          f"p50={results['latency']['ttft']['p50']:.1f}, "
          f"p90={results['latency']['ttft']['p90']:.1f}, "
          f"p99={results['latency']['ttft']['p99']:.1f}")
    print(f"TPOT (ms): mean={results['latency']['tpot']['mean']:.1f}, "
          f"p50={results['latency']['tpot']['p50']:.1f}, "
          f"p90={results['latency']['tpot']['p90']:.1f}, "
          f"p99={results['latency']['tpot']['p99']:.1f}")
    print(f"Throughput: {results['throughput']['requests_per_sec']:.1f} req/s, "
          f"{results['throughput']['tokens_per_sec']:.0f} tok/s")
    print(f"GPU Memory: {results['system'].get('gpu_memory_peak_gb', 'N/A')} GB peak")
    print("="*60)


async def run_dashboard_cmd():
    """Run the live dashboard server."""
    import argparse
    parser = argparse.ArgumentParser(description="Live Dashboard for LLM Inference Benchmark")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind to")
    parser.add_argument("--results-dir", default="benchmark_results", help="Results directory")
    parser.add_argument("--max-history", type=int, default=1000, help="Max history points")
    parser.add_argument("--update-interval", type=int, default=500, help="Update interval in ms")
    args = parser.parse_args(sys.argv[2:])

    config = DashboardConfig(
        host=args.host,
        port=args.port,
        results_dir=Path(args.results_dir),
        max_history_points=args.max_history,
        update_interval_ms=args.update_interval,
    )
    await run_dashboard(config)


def parse_args() -> BenchmarkConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="LLM Inference Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Benchmark command (default)
    bench_parser = subparsers.add_parser("bench", help="Run benchmark")
    _add_benchmark_args(bench_parser)

    # Dashboard command
    dash_parser = subparsers.add_parser("dashboard", help="Run live dashboard")
    dash_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    dash_parser.add_argument("--port", type=int, default=8080, help="Port to bind to")
    dash_parser.add_argument("--results-dir", default="benchmark_results", help="Results directory")
    dash_parser.add_argument("--max-history", type=int, default=1000, help="Max history points")
    dash_parser.add_argument("--update-interval", type=int, default=500, help="Update interval in ms")

    # If no subcommand, default to benchmark for backward compatibility
    if len(sys.argv) > 1 and sys.argv[1] not in ("bench", "dashboard", "-h", "--help"):
        sys.argv.insert(1, "bench")

    args = parser.parse_args()

    if args.command == "dashboard":
        asyncio.run(run_dashboard_cmd())
        sys.exit(0)

    # Filter out 'command' from args since it's not in BenchmarkConfig
    bench_args = {k: v for k, v in vars(args).items() if k != 'command'}
    return BenchmarkConfig(**bench_args)


def _add_benchmark_args(parser):
    """Add benchmark arguments to a parser."""
    # Model & Backend
    parser.add_argument("--model", required=True, help="Model name or path (HF ID or local path)")
    parser.add_argument("--backend", default="vllm", choices=[
        "vllm", "tensorrt-llm", "llamacpp", "mlc-llm", "tgi", "ollama"
    ], help="Inference backend")
    parser.add_argument("--quantization", choices=[
        "none", "awq", "gptq", "fp8", "int8", "int4", "q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q6_k", "q8_0"
    ], help="Quantization method")

    # Dataset
    parser.add_argument("--dataset", default="sharegpt", choices=[
        "sharegpt", "mt-bench", "humaneval", "gsm8k", "mmlu", "longbench", "ruler"
    ], help="Benchmark dataset")
    parser.add_argument("--num-prompts", type=int, default=100, help="Number of prompts to benchmark")

    # Generation params
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)

    # Parallelism
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)

    # Optimization flags
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enable-chunked-prefill", action="store_true")

    # Profiling
    parser.add_argument("--profile", choices=["nsight", "ncu", "nvml"], help="Profiler to use")
    parser.add_argument("--profile-duration", type=int, default=60, help="Profiling duration in seconds")
    parser.add_argument("--monitor-interval-ms", type=int, default=100)

    # Output
    parser.add_argument("--output", default="results.json", help="Output file path")
    parser.add_argument("--output-format", default="json", choices=["json", "csv", "html", "prometheus", "all"])
    parser.add_argument("--config-file", help="YAML config file")
    parser.add_argument("--hardware-profile", help="Hardware profile name from configs/hardware.yaml")
    parser.add_argument("--seed", type=int, default=42)


if __name__ == "__main__":
    # Need to handle the command before main()
    if len(sys.argv) > 1 and sys.argv[1] == "dashboard":
        asyncio.run(run_dashboard_cmd())
    else:
        asyncio.run(main())