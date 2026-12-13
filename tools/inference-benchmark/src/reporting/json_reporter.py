"""JSON reporter for benchmark results."""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkReport:
    """Complete benchmark report."""
    metadata: Dict[str, Any]
    results: List[Dict[str, Any]]
    summary: Dict[str, Any]
    hardware_info: Dict[str, Any]
    software_info: Dict[str, Any]


class JSONReporter:
    """Generates JSON reports from benchmark results."""

    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or Path.cwd() / "benchmark_results"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        results: List[Dict[str, Any]],
        metadata: Dict[str, Any] = None,
        hardware_info: Dict[str, Any] = None,
        software_info: Dict[str, Any] = None,
        output_name: str = None
    ) -> Path:
        """Generate JSON report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = output_name or f"benchmark_{timestamp}"
        output_path = self.output_dir / f"{output_name}.json"

        # Prepare metadata
        meta = metadata or {}
        meta.update({
            "generated_at": datetime.now().isoformat(),
            "total_benchmarks": len(results),
        })

        # Compute summary
        summary = self._compute_summary(results)

        # Build report
        report = BenchmarkReport(
            metadata=meta,
            results=results,
            summary=summary,
            hardware_info=hardware_info or {},
            software_info=software_info or {},
        )

        # Write JSON
        with open(output_path, 'w') as f:
            json.dump(asdict(report), f, indent=2, default=str)

        logger.info(f"JSON report saved to {output_path}")
        return output_path

    def _compute_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute aggregate summary statistics."""
        if not results:
            return {}

        # Group by backend
        by_backend = {}
        for r in results:
            backend = r.get("backend", "unknown")
            if backend not in by_backend:
                by_backend[backend] = []
            by_backend[backend].append(r)

        summary = {
            "by_backend": {},
            "overall": {
                "total_requests": sum(r.get("total_requests", 0) for r in results),
                "successful_requests": sum(r.get("successful_requests", 0) for r in results),
                "failed_requests": sum(r.get("failed_requests", 0) for r in results),
            }
        }

        # Per-backend stats
        for backend, benchmarks in by_backend.items():
            latencies = []
            throughputs = []
            ttfts = []
            tpots = []

            for b in benchmarks:
                metrics = b.get("metrics", {})
                if "mean_latency" in metrics:
                    latencies.append(metrics["mean_latency"])
                if "requests_per_second" in metrics:
                    throughputs.append(metrics["requests_per_second"])
                if "ttft_p50" in metrics:
                    ttfts.append(metrics["ttft_p50"])
                if "tpot_p50" in metrics:
                    tpots.append(metrics["tpot_p50"])

            summary["by_backend"][backend] = {
                "benchmarks_count": len(benchmarks),
                "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
                "avg_throughput_rps": sum(throughputs) / len(throughputs) if throughputs else None,
                "avg_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else None,
                "avg_tpot_ms": sum(tpots) / len(tpots) if tpots else None,
                "models_tested": list(set(b.get("model") for b in benchmarks if b.get("model"))),
            }

        # Overall averages
        all_latencies = [m for b in by_backend.values() for m in
                        [r.get("metrics", {}).get("mean_latency") for r in b if r.get("metrics", {}).get("mean_latency")]]
        summary["overall"]["avg_latency_ms"] = sum(all_latencies) / len(all_latencies) if all_latencies else None

        return summary

    def load(self, path: Path) -> BenchmarkReport:
        """Load report from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return BenchmarkReport(**data)

    def merge(self, report_paths: List[Path], output_name: str = None) -> Path:
        """Merge multiple JSON reports into one."""
        all_results = []
        all_metadata = {}

        for path in report_paths:
            report = self.load(path)
            all_results.extend(report.results)
            if not all_metadata:
                all_metadata = report.metadata

        return self.generate(
            results=all_results,
            metadata=all_metadata,
            output_name=output_name or f"merged_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )