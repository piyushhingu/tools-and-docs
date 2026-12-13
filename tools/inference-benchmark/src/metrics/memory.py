"""Memory metrics collection for GPU/CPU memory tracking."""

from dataclasses import dataclass, field
from typing import Dict, Any, List
import time
import threading

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False


@dataclass
class MemoryMetrics:
    """GPU memory metrics snapshot."""

    # Per-GPU metrics
    gpu_memory_allocated: List[int] = field(default_factory=list)  # bytes
    gpu_memory_reserved: List[int] = field(default_factory=list)   # bytes
    gpu_memory_free: List[int] = field(default_factory=list)       # bytes
    gpu_memory_total: List[int] = field(default_factory=list)      # bytes

    # Peak values
    peak_allocated: int = 0
    peak_reserved: int = 0

    # Timestamp
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def capture(cls, gpu_indices: List[int] = None) -> "MemoryMetrics":
        """Capture current GPU memory state."""
        if not PYNVML_AVAILABLE:
            return cls()

        if gpu_indices is None:
            gpu_indices = list(range(pynvml.nvmlDeviceGetCount()))

        metrics = cls()

        for idx in gpu_indices:
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            metrics.gpu_memory_allocated.append(info.used)
            metrics.gpu_memory_reserved.append(info.used)  # NVML doesn't distinguish reserved
            metrics.gpu_memory_free.append(info.free)
            metrics.gpu_memory_total.append(info.total)

            if info.used > metrics.peak_allocated:
                metrics.peak_allocated = info.used

        return metrics

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "gpu_memory_allocated_mb": [m / 1024**2 for m in self.gpu_memory_allocated],
            "gpu_memory_reserved_mb": [m / 1024**2 for m in self.gpu_memory_reserved],
            "gpu_memory_free_mb": [m / 1024**2 for m in self.gpu_memory_free],
            "gpu_memory_total_mb": [m / 1024**2 for m in self.gpu_memory_total],
            "peak_allocated_mb": self.peak_allocated / 1024**2,
            "peak_reserved_mb": self.peak_reserved / 1024**2,
            "timestamp": self.timestamp,
        }


@dataclass
class MemoryTracker:
    """Continuous memory tracking during benchmark."""

    interval_sec: float = 1.0
    gpu_indices: List[int] = field(default_factory=list)
    snapshots: List[MemoryMetrics] = field(default_factory=list)
    _running: bool = False
    _thread: threading.Thread = None

    def start(self):
        """Start memory tracking in background thread."""
        if not PYNVML_AVAILABLE:
            return

        if not self.gpu_indices:
            self.gpu_indices = list(range(pynvml.nvmlDeviceGetCount()))

        self._running = True
        self._thread = threading.Thread(target=self._track_loop, daemon=True)
        self._thread.start()

    def stop(self) -> List[MemoryMetrics]:
        """Stop tracking and return snapshots."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        return self.snapshots

    def _track_loop(self):
        """Background tracking loop."""
        while self._running:
            snapshot = MemoryMetrics.capture(self.gpu_indices)
            self.snapshots.append(snapshot)
            time.sleep(self.interval_sec)

    def get_summary(self) -> Dict[str, Any]:
        """Get memory usage summary."""
        if not self.snapshots:
            return {}

        # Peak across all GPUs and time
        peak_allocated = max(
            max(s.gpu_memory_allocated) if s.gpu_memory_allocated else 0
            for s in self.snapshots
        )

        # Average
        avg_allocated = []
        for i in range(len(self.gpu_indices)):
            vals = [s.gpu_memory_allocated[i] for s in self.snapshots if i < len(s.gpu_memory_allocated)]
            if vals:
                avg_allocated.append(sum(vals) / len(vals))

        return {
            "peak_allocated_mb": peak_allocated / 1024**2,
            "avg_allocated_per_gpu_mb": [m / 1024**2 for m in avg_allocated],
            "num_snapshots": len(self.snapshots),
            "tracking_duration_sec": len(self.snapshots) * self.interval_sec,
        }


def get_gpu_info() -> Dict[str, Any]:
    """Get static GPU information."""
    if not PYNVML_AVAILABLE:
        return {"available": False}

    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()

        gpus = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle).decode('utf-8')
            uuid = pynvml.nvmlDeviceGetUUID(handle).decode('utf-8')

            # Memory info
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            # Compute capability
            try:
                cc_major = pynvml.nvmlDeviceGetCudaComputeCapability(handle)[0]
                cc_minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)[1]
            except:
                cc_major, cc_minor = 0, 0

            gpus.append({
                "index": i,
                "name": name,
                "uuid": uuid,
                "memory_total_mb": mem_info.total / 1024**2,
                "compute_capability": f"{cc_major}.{cc_minor}",
            })

        return {
            "available": True,
            "driver_version": pynvml.nvmlSystemGetDriverVersion().decode('utf-8'),
            "gpu_count": count,
            "gpus": gpus,
        }
    except Exception as e:
        return {"available": False, "error": str(e)}