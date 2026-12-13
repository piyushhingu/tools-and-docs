"""Throughput metrics collection and computation."""

from dataclasses import dataclass, field
from typing import Dict, Any
import numpy as np


@dataclass
class ThroughputMetrics:
    """Collects and computes throughput metrics."""

    request_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_time: float = 0.0  # seconds
    batch_times: list = field(default_factory=list)
    batch_input_tokens: list = field(default_factory=list)
    batch_output_tokens: list = field(default_factory=list)

    def record(self, input_tokens: int, output_tokens: int, duration: float) -> None:
        """Record a batch/request metrics."""
        self.request_count += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_time += duration
        self.batch_times.append(duration)
        self.batch_input_tokens.append(input_tokens)
        self.batch_output_tokens.append(output_tokens)

    def compute(self, total_benchmark_time: float = None) -> Dict[str, Any]:
        """Compute throughput statistics."""
        if total_benchmark_time is None:
            total_benchmark_time = self.total_time

        if total_benchmark_time <= 0:
            return {
                "requests_per_sec": 0,
                "tokens_per_sec": 0,
                "input_tokens_per_sec": 0,
                "output_tokens_per_sec": 0,
                "decode_tokens_per_sec": 0,
            }

        # Overall throughput
        requests_per_sec = self.request_count / total_benchmark_time
        tokens_per_sec = (self.total_input_tokens + self.total_output_tokens) / total_benchmark_time
        input_tokens_per_sec = self.total_input_tokens / total_benchmark_time
        output_tokens_per_sec = self.total_output_tokens / total_benchmark_time

        # Decode-only throughput (exclude prefill)
        # Approximate: assume prefill tokens are processed at different rate
        # This is a rough estimate without token-level timing
        decode_tokens_per_sec = output_tokens_per_sec

        # Batch-level stats
        batch_stats = {}
        if self.batch_times:
            arr = np.array(self.batch_times)
            batch_stats = {
                "batch_time_mean": float(np.mean(arr)),
                "batch_time_p50": float(np.percentile(arr, 50)),
                "batch_time_p90": float(np.percentile(arr, 90)),
                "batch_time_p99": float(np.percentile(arr, 99)),
            }

        return {
            "requests_per_sec": requests_per_sec,
            "tokens_per_sec": tokens_per_sec,
            "input_tokens_per_sec": input_tokens_per_sec,
            "output_tokens_per_sec": output_tokens_per_sec,
            "decode_tokens_per_sec": decode_tokens_per_sec,
            "total_requests": self.request_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_benchmark_time_sec": total_benchmark_time,
            **batch_stats,
        }

    def get_concurrency_stats(self) -> Dict[str, float]:
        """Estimate concurrency from batch processing."""
        if not self.batch_times:
            return {}

        # If we know batch size and time, we can estimate concurrency
        # This is useful for understanding pipeline utilization
        return {
            "avg_batch_latency_ms": np.mean(self.batch_times) * 1000,
            "avg_batch_throughput": np.mean(self.batch_output_tokens) / np.mean(self.batch_times) if np.mean(self.batch_times) > 0 else 0,
        }


@dataclass
class StreamingThroughputMetrics:
    """Throughput metrics for streaming generation."""

    # Time to first token for each request
    ttft_values: list = field(default_factory=list)
    # Token generation rate after first token
    decode_rates: list = field(default_factory=list)  # tokens/sec per request
    # Total tokens per request
    output_token_counts: list = field(default_factory=list)

    def record_request(self, ttft: float, decode_time: float, output_tokens: int) -> None:
        """Record streaming metrics for one request."""
        if ttft > 0:
            self.ttft_values.append(ttft)
        if decode_time > 0 and output_tokens > 0:
            self.decode_rates.append(output_tokens / decode_time)
        if output_tokens > 0:
            self.output_token_counts.append(output_tokens)

    def compute(self) -> Dict[str, Any]:
        """Compute streaming throughput stats."""
        import numpy as np

        result = {}

        if self.ttft_values:
            arr = np.array(self.ttft_values)
            result["ttft"] = {
                "mean_ms": float(np.mean(arr)),
                "p50_ms": float(np.percentile(arr, 50)),
                "p90_ms": float(np.percentile(arr, 90)),
                "p99_ms": float(np.percentile(arr, 99)),
            }

        if self.decode_rates:
            arr = np.array(self.decode_rates)
            result["decode_throughput"] = {
                "mean_tok_per_sec": float(np.mean(arr)),
                "p50_tok_per_sec": float(np.percentile(arr, 50)),
                "p90_tok_per_sec": float(np.percentile(arr, 90)),
            }

        if self.output_token_counts:
            arr = np.array(self.output_token_counts)
            result["output_length"] = {
                "mean": float(np.mean(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
            }

        return result