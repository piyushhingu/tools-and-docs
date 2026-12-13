#!/usr/bin/env python3
"""Profile KV cache usage and PagedAttention behavior."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def profile_kv_cache(
    model: str,
    backend: str,
    context_lengths: List[int] = None,
    batch_sizes: List[int] = None,
    num_layers: int = None,
    hidden_size: int = None,
    num_kv_heads: int = None,
    head_dim: int = None,
    output_dir: Path = None,
    **kwargs
) -> Dict[str, Any]:
    """Profile KV cache memory usage and performance."""
    from src.benchmark import BenchmarkRunner
    from src.metrics.kv_cache import KVCacheTracker
    from src.metrics.memory import GPUMemoryTracker

    context_lengths = context_lengths or [1024, 2048, 4096, 8192, 16384, 32768]
    batch_sizes = batch_sizes or [1, 2, 4, 8, 16]
    output_dir = output_dir or Path.cwd() / "kv_cache_profile"
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = BenchmarkRunner(
        model=model,
        backend=backend,
        **kwargs
    )

    results = {
        "model": model,
        "backend": backend,
        "config": {
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
        },
        "context_lengths": context_lengths,
        "batch_sizes": batch_sizes,
        "measurements": [],
    }

    # Theoretical KV cache calculation
    if all(v is not None for v in [num_layers, hidden_size, num_kv_heads, head_dim]):
        bytes_per_token = num_layers * num_kv_heads * head_dim * 2 * 2  # K+V, FP16=2 bytes
        logger.info(f"Theoretical KV cache: {bytes_per_token} bytes/token ({bytes_per_token/1024:.2f} KB/token)")

    for ctx_len in context_lengths:
        for batch_size in batch_sizes:
            logger.info(f"Profiling: context={ctx_len}, batch={batch_size}")

            # Generate prompts with specific context length
            prompts = ["x " * (ctx_len // 2)] * batch_size

            # Initialize trackers
            kv_tracker = KVCacheTracker(
                num_layers=num_layers or 32,
                num_kv_heads=num_kv_heads or 32,
                head_dim=head_dim or 128,
                block_size=16,
            )

            mem_tracker = GPUMemoryTracker(device_ids=[0], interval=0.01)
            mem_tracker.start()
            kv_tracker.start()

            try:
                result = await runner.run(
                    prompts=prompts,
                    concurrency=batch_size,
                    max_tokens=128,
                    warmup=1,
                    num_requests=batch_size,
                )

                mem_stats = mem_tracker.stop()
                kv_stats = kv_tracker.get_stats()

                measurement = {
                    "context_length": ctx_len,
                    "batch_size": batch_size,
                    "theoretical_kv_gb": (bytes_per_token * ctx_len * batch_size / 1024**3) if 'bytes_per_token' in locals() else None,
                    "measured_peak_gpu_gb": mem_stats.get("peak_gb", 0),
                    "measured_avg_gpu_gb": mem_stats.get("mean_gb", 0),
                    "kv_cache_stats": kv_stats,
                    "benchmark_metrics": result.get("metrics", {}),
                }

                results["measurements"].append(measurement)

            except Exception as e:
                logger.error(f"Failed: {e}")
                results["measurements"].append({
                    "context_length": ctx_len,
                    "batch_size": batch_size,
                    "error": str(e),
                })

            await asyncio.sleep(1)  # Cool down

    await runner.cleanup()

    # Save results
    output_file = output_dir / f"kv_cache_{model.replace('/', '_')}_{backend}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"KV cache profile saved to {output_file}")
    return results


def print_kv_cache_analysis(results: Dict[str, Any]):
    """Print KV cache analysis."""
    print("\n" + "=" * 100)
    print(f"KV CACHE PROFILE: {results['model']} on {results['backend']}")
    print("=" * 100)

    config = results.get("config", {})
    if config.get("num_layers"):
        print(f"Model Config: {config['num_layers']} layers, {config['hidden_size']} hidden, "
              f"{config['num_kv_heads']} KV heads, {config['head_dim']} head dim")

    print(f"\n{'Context':<12} {'Batch':<8} {'Theoretical (GB)':<18} {'Measured Peak (GB)':<20} {'Measured Avg (GB)':<18} {'Efficiency':<12}")
    print("-" * 100)

    for m in results["measurements"]:
        if "error" in m:
            print(f"{m['context_length']:<12} {m['batch_size']:<8} {'ERROR: ' + m['error'][:50]}")
            continue

        theoretical = m.get("theoretical_kv_gb")
        peak = m.get("measured_peak_gpu_gb")
        avg = m.get("measured_avg_gpu_gb")

        efficiency = ""
        if theoretical and peak:
            eff = (theoretical / peak) * 100
            efficiency = f"{eff:.1f}%"

        print(f"{m['context_length']:<12} {m['batch_size']:<8} "
              f"{f'{theoretical:.3f}' if theoretical else 'N/A':<18} "
              f"{f'{peak:.3f}' if peak else 'N/A':<20} "
              f"{f'{avg:.3f}' if avg else 'N/A':<18} "
              f"{efficiency:<12}")


def generate_kv_cache_charts(results: Dict[str, Any], output_path: Path):
    """Generate KV cache visualization charts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    measurements = [m for m in results["measurements"] if "error" not in m]
    if not measurements:
        logger.warning("No valid measurements for charts")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'KV Cache Profile: {results["model"]} on {results["backend"]}', fontsize=14)

    # 1. Memory vs Context Length
    ax = axes[0, 0]
    contexts = sorted(set(m["context_length"] for m in measurements))
    for batch in sorted(set(m["batch_size"] for m in measurements)):
        ctx_vals = []
        peak_vals = []
        for m in measurements:
            if m["batch_size"] == batch:
                ctx_vals.append(m["context_length"])
                peak_vals.append(m.get("measured_peak_gpu_gb", 0))
        if ctx_vals:
            ax.plot(ctx_vals, peak_vals, 'o-', label=f'Batch {batch}')

    # Theoretical line
    if measurements[0].get("theoretical_kv_gb"):
        theo_vals = [m["theoretical_kv_gb"] for m in measurements if m["batch_size"] == 1]
        if theo_vals:
            ax.plot(contexts, theo_vals, 'k--', label='Theoretical (batch=1)')

    ax.set_xlabel('Context Length (tokens)')
    ax.set_ylabel('GPU Memory (GB)')
    ax.set_title('Peak Memory vs Context Length')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)

    # 2. Memory vs Batch Size
    ax = axes[0, 1]
    batches = sorted(set(m["batch_size"] for m in measurements))
    for ctx in contexts[-3:]:  # Last 3 context lengths
        batch_vals = []
        peak_vals = []
        for m in measurements:
            if m["context_length"] == ctx:
                batch_vals.append(m["batch_size"])
                peak_vals.append(m.get("measured_peak_gpu_gb", 0))
        if batch_vals:
            ax.plot(batch_vals, peak_vals, 'o-', label=f'Ctx {ctx}')

    ax.set_xlabel('Batch Size')
    ax.set_ylabel('GPU Memory (GB)')
    ax.set_title('Peak Memory vs Batch Size')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Memory Efficiency
    ax = axes[1, 0]
    for batch in sorted(set(m["batch_size"] for m in measurements)):
        ctx_vals = []
        eff_vals = []
        for m in measurements:
            if m["batch_size"] == batch and m.get("theoretical_kv_gb") and m.get("measured_peak_gpu_gb"):
                ctx_vals.append(m["context_length"])
                eff = (m["theoretical_kv_gb"] / m["measured_peak_gpu_gb"]) * 100
                eff_vals.append(eff)
        if ctx_vals:
            ax.plot(ctx_vals, eff_vals, 'o-', label=f'Batch {batch}')

    ax.set_xlabel('Context Length (tokens)')
    ax.set_ylabel('Efficiency (%)')
    ax.set_title('KV Cache Memory Efficiency')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)
    ax.axhline(y=100, color='k', linestyle='--', alpha=0.3)

    # 4. Latency vs Context Length
    ax = axes[1, 1]
    for batch in sorted(set(m["batch_size"] for m in measurements)):
        ctx_vals = []
        lat_vals = []
        for m in measurements:
            if m["batch_size"] == batch:
                metrics = m.get("benchmark_metrics", {})
                lat = metrics.get("mean_latency")
                if lat:
                    ctx_vals.append(m["context_length"])
                    lat_vals.append(lat)
        if ctx_vals:
            ax.plot(ctx_vals, lat_vals, 'o-', label=f'Batch {batch}')

    ax.set_xlabel('Context Length (tokens)')
    ax.set_ylabel('Latency (ms)')
    ax.set_title('Latency vs Context Length')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Charts saved to {output_path}")


async def main():
    parser = argparse.ArgumentParser(description="Profile KV cache usage")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--backend", default="vllm", help="Backend to profile")
    parser.add_argument("--context-lengths", nargs="+", type=int,
                        default=[1024, 2048, 4096, 8192, 16384, 32768],
                        help="Context lengths to test")
    parser.add_argument("--batch-sizes", nargs="+", type=int,
                        default=[1, 2, 4, 8, 16],
                        help="Batch sizes to test")
    parser.add_argument("--num-layers", type=int, help="Number of layers")
    parser.add_argument("--hidden-size", type=int, help="Hidden size")
    parser.add_argument("--num-kv-heads", type=int, help="Number of KV heads")
    parser.add_argument("--head-dim", type=int, help="Head dimension")
    parser.add_argument("--output-dir", type=Path, default=Path("kv_cache_profile"), help="Output directory")
    parser.add_argument("--device", default="auto", help="Device")
    parser.add_argument("--quantization", default="none", help="Quantization")
    parser.add_argument("--tensor-parallel", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--print-table", action="store_true", help="Print analysis table")
    parser.add_argument("--charts", action="store_true", help="Generate charts")

    args = parser.parse_args()

    results = await profile_kv_cache(
        model=args.model,
        backend=args.backend,
        context_lengths=args.context_lengths,
        batch_sizes=args.batch_sizes,
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        output_dir=args.output_dir,
        device=args.device,
        quantization=args.quantization,
        tensor_parallel_size=args.tensor_parallel,
    )

    if args.print_table:
        print_kv_cache_analysis(results)

    if args.charts:
        chart_path = args.output_dir / f"kv_cache_{args.model.replace('/', '_')}_{args.backend}.png"
        generate_kv_cache_charts(results, chart_path)


if __name__ == "__main__":
    asyncio.run(main())