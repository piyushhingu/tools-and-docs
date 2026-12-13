"""Latency metrics collection and computation."""

from dataclasses import dataclass, field
from typing import List, Dict, Any
import numpy as np


@dataclass
class LatencyMetrics:
    """Collects and computes latency metrics (TTFT, TPOT, E2E)."""

    ttft_values: List[float] = field(default_factory=list)
    tpot_values: List[float] = field(default_factory=list)
    e2e_values: List[float] = field(default_factory=list)

    def record(self, ttft: float, tpot: float, e2e: float) -> None:
        """Record a single request's latency metrics."""
        if ttft > 0:
            self.ttft_values.append(ttft)
        if tpot > 0:
            self.tpot_values.append(tpot)
        if e2e > 0:
            self.e2e_values.append(e2e)

    def compute(self) -> Dict[str, Dict[str, float]]:
        """Compute percentile statistics."""
        def percentiles(values: List[float]) -> Dict[str, float]:
            if not values:
                return {"mean": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "min": 0, "max": 0, "std": 0}
            arr = np.array(values)
            return {
                "mean": float(np.mean(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "std": float(np.std(arr)),
                "count": len(arr),
            }

        return {
            "ttft": percentiles(self.ttft_values),
            "tpot": percentiles(self.tpot_values),
            "e2e": percentiles(self.e2e_values),
        }

    def summary(self) -> Dict[str, float]:
        """Get summary statistics."""
        stats = self.compute()
        return {
            "ttft_mean": stats["ttft"]["mean"],
            "ttft_p99": stats["ttft"]["p99"],
            "tpot_mean": stats["tpot"]["mean"],
            "tpot_p99": stats["tpot"]["p99"],
            "e2e_mean": stats["e2e"]["mean"],
            "e2e_p99": stats["e2e"]["p99"],
        }


@dataclass
class TokenLevelLatency:
    """Token-level latency tracking for detailed analysis."""

    # Per-request token timestamps (relative to request start)
    request_token_timestamps: List[List[float]] = field(default_factory=list)

    def record_request(self, timestamps: List[float]) -> None:
        """Record token timestamps for a single request."""
        if timestamps:
            # Convert to relative timestamps
            start = timestamps[0]
            relative = [t - start for t in timestamps]
            self.request_token_timestamps.append(relative)

    def compute_inter_token_latency(self) -> Dict[str, Any]:
        """Compute inter-token latency distribution."""
        all_intervals = []
        for timestamps in self.request_token_timestamps:
            if len(timestamps) > 1:
                intervals = np.diff(timestamps)
                all_intervals.extend(intervals)

        if not all_intervals:
            return {}

        arr = np.array(all_intervals)
        return {
            "mean": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "std": float(np.std(arr)),
        }

    def compute_prefill_decode_split(self) -> Dict[str, Any]:
        """Estimate prefill vs decode latency from token timestamps."""
        # First token = end of prefill, rest = decode
        prefill_times = []
        decode_times = []

        for timestamps in self.request_token_timestamps:
            if len(timestamps) >= 1:
                prefill_times.append(timestamps[0])  # Time to first token
            if len(timestamps) > 1:
                decode_times.append(timestamps[-1] - timestamps[0])  # Total decode time

        result = {}
        if prefill_times:
            arr = np.array(prefill_times)
            result["prefill"] = {
                "mean": float(np.mean(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p99": float(np.percentile(arr, 99)),
            }
        if decode_times:
            arr = np.array(decode_times)
            result["decode"] = {
                "mean": float(np.mean(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p99": float(np.percentile(arr, 99)),
            }

        return result