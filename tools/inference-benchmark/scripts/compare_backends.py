#!/usr/bin/env python3
"""Compare inference backends across multiple metrics."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def run_backend_comparison(
    models: List[str],
    backends: List[str],
    dataset: str = "sharegpt",
    concurrency: List[int] = None,
    max_tokens: int = 512,
    output_dir: Path = None,
    **kwargs
) -> Dict[str, Any]:
    """Run comparison across backends."""
    from src.benchmark import BenchmarkRunner
    from src.datasets import get_dataset

    concurrency = concurrency or [1, 4, 8]
    output_dir = output_dir or Path.cwd() / "comparison_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    dataset_obj = get_dataset(dataset)
    prompts = dataset_obj.get_prompts(num_samples=100)

    results = {}

    for model in models:
        logger.info(f"Testing model: {model}")
        results[model] = {}

        for backend in backends:
            logger.info(f"  Backend: {backend}")
            results[model][backend] = {}

            runner = BenchmarkRunner(
                model=model,
                backend=backend,
                **kwargs
            )

            for conc in concurrency:
                logger.info(f"    Concurrency: {conc}")
                try:
                    result = await runner.run(
                        prompts=prompts,
                        concurrency=conc,
                        max_tokens=max_tokens,
                        warmup=3,
                        num_requests=50,
                    )
                    results[model][backend][conc] = result
                except Exception as e:
                    logger.error(f"    Failed: {e}")
                    results[model][backend][conc] = {"error": str(e)}

            await runner.cleanup()

    # Save results
    output_file = output_dir / f"comparison_{dataset}_{max_tokens}t.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to {output_file}")
    return results


def print_comparison_table(results: Dict[str, Any]):
    """Print formatted comparison table."""
    print("\n" + "=" * 120)
    print("BACKEND COMPARISON RESULTS")
    print("=" * 120)

    for model, backends in results.items():
        print(f"\nModel: {model}")
        print("-" * 120)

        # Header
        print(f"{'Backend':<20} {'Concurrency':<12} {'TTFT P50 (ms)':<15} {'TPOT P50 (ms)':<15} {'E2E Lat (ms)':<15} {'Req/s':<10} {'Tok/s':<10} {'GPU Mem (GB)':<15}")
        print("-" * 120)

        for backend, concurrency_results in backends.items():
            for conc, result in concurrency_results.items():
                if "error" in result:
                    print(f"{backend:<20} {conc:<12} {'ERROR: ' + result['error'][:50]}")
                    continue

                metrics = result.get("metrics", {})
                ttft = metrics.get("ttft_p50", "N/A")
                tpot = metrics.get("tpot_p50", "N/A")
                e2e = metrics.get("mean_latency", "N/A")
                rps = metrics.get("requests_per_second", "N/A")
                tps = metrics.get("tokens_per_second", "N/A")
                mem = metrics.get("peak_gpu_memory_gb", "N/A")

                def fmt(v):
                    return f"{v:.2f}" if isinstance(v, (int, float)) else str(v)

                print(f"{backend:<20} {conc:<12} {fmt(ttft):<15} {fmt(tpot):<15} {fmt(e2e):<15} {fmt(rps):<10} {fmt(tps):<10} {fmt(mem):<15}")


def generate_comparison_report(results: Dict[str, Any], output_path: Path):
    """Generate HTML comparison report."""
    from src.reporting.html_reporter import HTMLReporter

    # Flatten results for HTML reporter
    flat_results = []
    for model, backends in results.items():
        for backend, concurrency_results in backends.items():
            for conc, result in concurrency_results.items():
                if "error" not in result:
                    r = result.copy()
                    r["model"] = model
                    r["backend"] = backend
                    r["concurrency"] = conc
                    flat_results.append(r)

    reporter = HTMLReporter(output_dir=output_path.parent)
    reporter.generate(
        results=flat_results,
        metadata={"comparison": True, "dataset": "sharegpt"},
        output_name=output_path.stem
    )


async def main():
    parser = argparse.ArgumentParser(description="Compare inference backends")
    parser.add_argument("--models", nargs="+", required=True, help="Models to test")
    parser.add_argument("--backends", nargs="+", default=["vllm", "llamacpp", "tensorrt-llm"], help="Backends to compare")
    parser.add_argument("--dataset", default="sharegpt", help="Dataset to use")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8], help="Concurrency levels")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max output tokens")
    parser.add_argument("--output-dir", type=Path, default=Path("comparison_results"), help="Output directory")
    parser.add_argument("--device", default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--quantization", default="none", help="Quantization method")
    parser.add_argument("--tensor-parallel", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--pipeline-parallel", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument("--html-report", action="store_true", help="Generate HTML report")
    parser.add_argument("--table", action="store_true", help="Print comparison table")

    args = parser.parse_args()

    results = await run_backend_comparison(
        models=args.models,
        backends=args.backends,
        dataset=args.dataset,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        output_dir=args.output_dir,
        device=args.device,
        quantization=args.quantization,
        tensor_parallel_size=args.tensor_parallel,
        pipeline_parallel_size=args.pipeline_parallel,
    )

    if args.table:
        print_comparison_table(results)

    if args.html_report:
        report_path = args.output_dir / f"comparison_report.html"
        generate_comparison_report(results, report_path)
        print(f"\nHTML report: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())