"""System metrics collector combining all metric types."""

import asyncio
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

from .latency import LatencyMetrics
from .throughput import ThroughputMetrics
from .memory import MemoryTracker, MemoryMetrics
from .kv_cache import KVCacheMetrics
from .profiler import NVMLSampler


@dataclass
class SystemMetrics:
    """Combined system metrics snapshot."""

    # Latency
    latency: Optional[Dict[str, Any]] = None

    # Throughput
    throughput: Optional[Dict[str, Any]] = None

    # Memory
    memory: Optional[Dict[str, Any]] = None
    memory_tracker_summary: Optional[Dict[str, Any]] = None

    # KV Cache
    kv_cache: Optional[Dict[str, Any]] = None

    # Profiling
    nvml_summary: Optional[Dict[str, Any]] = None

    # Timing
    benchmark_start_time: float = 0
    benchmark_end_time: float = 0
    total_duration: float = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, excluding None values."""
        result = {}
        for key, value in asdict(self).items():
            if value is not None:
                result[key] = value
        return result


class MetricsCollector:
    """Collects all system metrics during benchmark."""

    def __init__(
        self,
        interval_ms: int = 100,
        gpu_indices: List[int] = None,
        enable_memory_tracking: bool = True,
        enable_nvml_sampling: bool = True,
        enable_kv_cache_tracking: bool = True,
    ):
        self.interval_ms = interval_ms
        self.gpu_indices = gpu_indices
        self.enable_memory_tracking = enable_memory_tracking
        self.enable_nvml_sampling = enable_nvml_sampling
        self.enable_kv_cache_tracking = enable_kv_cache_tracking

        # Metric collectors
        self.latency = LatencyMetrics()
        self.throughput = ThroughputMetrics()
        self.memory_tracker = MemoryTracker(interval_sec=interval_ms/1000.0, gpu_indices=gpu_indices) if enable_memory_tracking else None
        self.kv_cache = KVCacheMetrics() if enable_kv_cache_tracking else None
        self.nvml_sampler = NVMLSampler(interval_ms=interval_ms, gpu_indices=gpu_indices) if enable_nvml_sampling else None

        # State
        self._running = False
        self._start_time = 0
        self._end_time = 0

    async def start(self):
        """Start all metric collection."""
        self._running = True
        self._start_time = time.time()

        if self.memory_tracker:
            self.memory_tracker.start()

        if self.nvml_sampler:
            await self.nvml_sampler.start()

    async def stop(self) -> SystemMetrics:
        """Stop all metric collection and return combined metrics."""
        self._running = False
        self._end_time = time.time()

        # Stop trackers
        memory_snapshots = []
        if self.memory_tracker:
            memory_snapshots = self.memory_tracker.stop()

        nvml_samples = []
        if self.nvml_sampler:
            nvml_samples = await self.nvml_sampler.stop()

        # Build combined metrics
        metrics = SystemMetrics(
            latency=self.latency.compute(),
            throughput=self.throughput.compute(self._end_time - self._start_time),
            memory=memory_snapshots[-1].to_dict() if memory_snapshots else None,
            memory_tracker_summary=self.memory_tracker.get_summary() if self.memory_tracker else None,
            kv_cache=self.kv_cache.compute() if self.kv_cache else None,
            nvml_summary=self.nvml_sampler.get_summary() if self.nvml_sampler else None,
            benchmark_start_time=self._start_time,
            benchmark_end_time=self._end_time,
            total_duration=self._end_time - self._start_time,
        )

        return metrics

    def record_latency(self, ttft: float, tpot: float, e2e: float):
        """Record latency metrics."""
        self.latency.record(ttft, tpot, e2e)

    def record_throughput(self, input_tokens: int, output_tokens: int, duration: float):
        """Record throughput metrics."""
        self.throughput.record(input_tokens, output_tokens, duration)

    def record_kv_cache(self, used_tokens: int, capacity_tokens: int, hit_rate: float = 0.0, prefix_hit_rate: float = 0.0):
        """Record KV cache metrics."""
        if self.kv_cache:
            self.kv_cache.record_request(used_tokens, capacity_tokens, hit_rate, prefix_hit_rate)

    def record_kv_blocks(self, total: int, used: int, free: int, block_size: int = 16):
        """Record KV cache block metrics."""
        if self.kv_cache:
            self.kv_cache.record_blocks(total, used, free, block_size)


# Convenience function for quick metrics capture
async def capture_system_snapshot(gpu_indices: List[int] = None) -> Dict[str, Any]:
    """Capture a single system snapshot."""
    from .memory import MemoryMetrics, get_gpu_info
    from .kv_cache import estimate_kv_cache_size, get_model_kv_config

    snapshot = {
        "timestamp": time.time(),
        "gpu_info": get_gpu_info(),
        "memory": MemoryMetrics.capture(gpu_indices).to_dict() if gpu_indices else None,
    }

    return snapshot