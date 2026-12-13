"""Prometheus exporter for benchmark metrics."""

import asyncio
from typing import Dict, Any, List, Optional
from pathlib import Path
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PrometheusMetric:
    """A single Prometheus metric."""
    name: str
    value: float
    labels: Dict[str, str]
    metric_type: str = "gauge"  # gauge, counter, histogram, summary
    help_text: str = ""


class PrometheusExporter:
    """Exports benchmark metrics to Prometheus format."""

    def __init__(self, port: int = 9090, pushgateway_url: str = None):
        self.port = port
        self.pushgateway_url = pushgateway_url
        self.metrics: List[PrometheusMetric] = []
        self._server = None

    def add_metric(
        self,
        name: str,
        value: float,
        labels: Dict[str, str] = None,
        metric_type: str = "gauge",
        help_text: str = ""
    ):
        """Add a metric to export."""
        self.metrics.append(PrometheusMetric(
            name=name,
            value=value,
            labels=labels or {},
            metric_type=metric_type,
            help_text=help_text
        ))

    def add_benchmark_results(self, results: List[Dict[str, Any]], job_name: str = "inference_benchmark"):
        """Add all metrics from benchmark results."""
        for result in results:
            backend = result.get("backend", "unknown")
            model = result.get("model", "unknown")
            dataset = result.get("dataset", "unknown")
            metrics = result.get("metrics", {})

            base_labels = {
                "job": job_name,
                "backend": backend,
                "model": model,
                "dataset": dataset,
            }

            # Latency metrics
            if "mean_latency" in metrics:
                self.add_metric(
                    "inference_latency_mean_ms",
                    metrics["mean_latency"],
                    base_labels,
                    help_text="Mean end-to-end latency in milliseconds"
                )

            if "ttft_p50" in metrics:
                self.add_metric(
                    "inference_ttft_p50_ms",
                    metrics["ttft_p50"],
                    base_labels,
                    help_text="Time to first token P50 in milliseconds"
                )

            if "ttft_p95" in metrics:
                self.add_metric(
                    "inference_ttft_p95_ms",
                    metrics["ttft_p95"],
                    base_labels,
                    help_text="Time to first token P95 in milliseconds"
                )

            if "ttft_p99" in metrics:
                self.add_metric(
                    "inference_ttft_p99_ms",
                    metrics["ttft_p99"],
                    base_labels,
                    help_text="Time to first token P99 in milliseconds"
                )

            if "tpot_p50" in metrics:
                self.add_metric(
                    "inference_tpot_p50_ms",
                    metrics["tpot_p50"],
                    base_labels,
                    help_text="Time per output token P50 in milliseconds"
                )

            if "tpot_p95" in metrics:
                self.add_metric(
                    "inference_tpot_p95_ms",
                    metrics["tpot_p95"],
                    base_labels,
                    help_text="Time per output token P95 in milliseconds"
                )

            # Throughput metrics
            if "requests_per_second" in metrics:
                self.add_metric(
                    "inference_requests_per_second",
                    metrics["requests_per_second"],
                    base_labels,
                    help_text="Request throughput in requests per second"
                )

            if "tokens_per_second" in metrics:
                self.add_metric(
                    "inference_tokens_per_second",
                    metrics["tokens_per_second"],
                    base_labels,
                    help_text="Token throughput in tokens per second"
                )

            # Memory metrics
            if "peak_gpu_memory_gb" in metrics:
                self.add_metric(
                    "inference_peak_gpu_memory_gb",
                    metrics["peak_gpu_memory_gb"],
                    base_labels,
                    help_text="Peak GPU memory usage in GB"
                )

            if "avg_gpu_memory_gb" in metrics:
                self.add_metric(
                    "inference_avg_gpu_memory_gb",
                    metrics["avg_gpu_memory_gb"],
                    base_labels,
                    help_text="Average GPU memory usage in GB"
                )

            # KV Cache metrics
            if "kv_cache_usage_gb" in metrics:
                self.add_metric(
                    "inference_kv_cache_usage_gb",
                    metrics["kv_cache_usage_gb"],
                    base_labels,
                    help_text="KV cache memory usage in GB"
                )

            if "kv_cache_hit_rate" in metrics:
                self.add_metric(
                    "inference_kv_cache_hit_rate",
                    metrics["kv_cache_hit_rate"],
                    base_labels,
                    help_text="KV cache hit rate (0-1)"
                )

            # Request counts
            if "total_requests" in result:
                self.add_metric(
                    "inference_total_requests",
                    result["total_requests"],
                    base_labels,
                    metric_type="counter",
                    help_text="Total requests processed"
                )

            if "successful_requests" in result:
                self.add_metric(
                    "inference_successful_requests",
                    result["successful_requests"],
                    base_labels,
                    metric_type="counter",
                    help_text="Successful requests"
                )

            if "failed_requests" in result:
                self.add_metric(
                    "inference_failed_requests",
                    result["failed_requests"],
                    base_labels,
                    metric_type="counter",
                    help_text="Failed requests"
                )

            # Error rate
            total = result.get("total_requests", 0)
            failed = result.get("failed_requests", 0)
            if total > 0:
                self.add_metric(
                    "inference_error_rate",
                    failed / total,
                    base_labels,
                    help_text="Request error rate (0-1)"
                )

    def to_prometheus_text(self) -> str:
        """Generate Prometheus text format output."""
        lines = []

        # Group by metric name for help/type
        by_name = {}
        for m in self.metrics:
            if m.name not in by_name:
                by_name[m.name] = []
            by_name[m.name].append(m)

        for name, metrics in by_name.items():
            # Help and type (from first metric)
            first = metrics[0]
            lines.append(f"# HELP {name} {first.help_text or name}")
            lines.append(f"# TYPE {name} {first.metric_type}")

            for m in metrics:
                labels_str = ",".join(f'{k}="{v}"' for k, v in sorted(m.labels.items()))
                if labels_str:
                    lines.append(f"{name}{{{labels_str}}} {m.value}")
                else:
                    lines.append(f"{name} {m.value}")

        return "\n".join(lines) + "\n"

    def write_to_file(self, path: Path):
        """Write metrics to file in Prometheus format."""
        path.write_text(self.to_prometheus_text())
        logger.info(f"Prometheus metrics written to {path}")

    async def push_to_gateway(self, job_name: str = "inference_benchmark"):
        """Push metrics to Pushgateway."""
        if not self.pushgateway_url:
            raise ValueError("Pushgateway URL not configured")

        import aiohttp

        text = self.to_prometheus_text()
        url = f"{self.pushgateway_url}/metrics/job/{job_name}"

        async with aiohttp.ClientSession() as session:
            async with session.post(url, data=text) as resp:
                if resp.status not in (200, 202):
                    raise RuntimeError(f"Pushgateway push failed: {resp.status}")

        logger.info(f"Metrics pushed to {self.pushgateway_url}")

    async def start_http_server(self):
        """Start HTTP server for Prometheus scraping."""
        from aiohttp import web

        async def metrics_handler(request):
            return web.Response(
                text=self.to_prometheus_text(),
                content_type="text/plain; version=0.0.4; charset=utf-8"
            )

        app = web.Application()
        app.router.add_get("/metrics", metrics_handler)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()

        self._server = runner
        logger.info(f"Prometheus metrics server started on port {self.port}")

    async def stop_http_server(self):
        """Stop HTTP server."""
        if self._server:
            await self._server.cleanup()
            self._server = None
            logger.info("Prometheus metrics server stopped")

    def clear(self):
        """Clear all metrics."""
        self.metrics.clear()


class PrometheusBenchmarkExporter:
    """High-level exporter for benchmark runs."""

    def __init__(self, port: int = 9090, pushgateway_url: str = None):
        self.exporter = PrometheusExporter(port, pushgateway_url)

    def export_run(self, run_data: Dict[str, Any]) -> str:
        """Export a complete benchmark run."""
        self.exporter.clear()

        # Add run metadata
        self.exporter.add_metric(
            "inference_benchmark_run_timestamp",
            run_data.get("timestamp", 0),
            {"run_id": run_data.get("run_id", "unknown")},
            metric_type="gauge",
            help_text="Benchmark run timestamp"
        )

        # Add results
        results = run_data.get("results", [])
        self.exporter.add_benchmark_results(results)

        # Add summary
        summary = run_data.get("summary", {})
        if "overall" in summary:
            overall = summary["overall"]
            self.exporter.add_metric(
                "inference_benchmark_total_requests",
                overall.get("total_requests", 0),
                {"run_id": run_data.get("run_id", "unknown")},
                metric_type="counter",
            )
            self.exporter.add_metric(
                "inference_benchmark_avg_latency_ms",
                overall.get("avg_latency_ms", 0),
                {"run_id": run_data.get("run_id", "unknown")},
            )

        return self.exporter.to_prometheus_text()

    def write_run(self, run_data: Dict[str, Any], output_path: Path):
        """Write run metrics to file."""
        text = self.export_run(run_data)
        output_path.write_text(text)
        logger.info(f"Run metrics written to {output_path}")

    async def serve_run(self, run_data: Dict[str, Any]):
        """Serve run metrics via HTTP."""
        self.export_run(run_data)
        await self.exporter.start_http_server()

    async def push_run(self, run_data: Dict[str, Any], job_name: str = None):
        """Push run metrics to Pushgateway."""
        self.export_run(run_data)
        await self.exporter.push_to_gateway(job_name or "inference_benchmark")


def create_prometheus_config(
    scrape_configs: List[Dict[str, Any]] = None,
    global_config: Dict[str, Any] = None
) -> str:
    """Generate Prometheus YAML configuration."""
    import yaml

    config = {
        "global": global_config or {
            "scrape_interval": "15s",
            "evaluation_interval": "15s",
        },
        "scrape_configs": scrape_configs or [
            {
                "job_name": "inference_benchmark",
                "static_configs": [
                    {"targets": ["localhost:9090"]}
                ]
            }
        ]
    }

    return yaml.dump(config, default_flow_style=False)