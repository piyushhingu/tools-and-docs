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
from reporting import JSONReporter, HTMLReporter, PrometheusExporter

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
            logger.error(f"Benchmark failed: {e}", exc_info=True)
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
        model_path = await downloader.download(self.config.model)

        if self.config.quantization and self.config.quantization != "none":
            quantizer = Quantizer()
            model_path = await quantizer.quantize(
                model_path=model_path,
                method=self.config.quantization,
                backend=self.config.backend
            )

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
        "none", "awq", "gptq", "fp8", "int8", "int4", "gguf-q4_k_m", "gguf-q8_0"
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


if __name__ == "__main__":
    asyncio.run(main())