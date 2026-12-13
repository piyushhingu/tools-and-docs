"""Hardware profiling integration (Nsight Systems, Nsight Compute, NVML)."""

import asyncio
import subprocess
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field


@dataclass
class Profiler:
    """Hardware profiler wrapper for Nsight Systems, Nsight Compute, NVML."""

    backend: str  # "nsight", "ncu", "nvml"
    output_dir: Path
    duration: int = 60  # seconds
    kernels: List[str] = field(default_factory=list)  # For NCU: specific kernels to profile

    _process: Optional[asyncio.subprocess.Process] = None
    _output_file: Optional[Path] = None

    async def start(self) -> Path:
        """Start profiling."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        if self.backend == "nsight":
            return await self._start_nsight_systems(timestamp)
        elif self.backend == "ncu":
            return await self._start_nsight_compute(timestamp)
        elif self.backend == "nvml":
            return await self._start_nvml_sampling(timestamp)
        else:
            raise ValueError(f"Unknown profiler backend: {self.backend}")

    async def _start_nsight_systems(self, timestamp: str) -> Path:
        """Start NVIDIA Nsight Systems profiling."""
        self._output_file = self.output_dir / f"nsight_trace_{timestamp}.qdstrm"

        # Nsight Systems CLI
        cmd = [
            "nsys", "profile",
            "--duration", str(self.duration),
            "--output", str(self._output_file),
            "--trace", "cuda,nvtx,osrt,cudnn,cublas",
            "--capture-range", "cudaProfilerApi",
            "--capture-range-end", "stop",
            "--cpuctxsw", "true",
            "--sample", "cpu",
            # Target process will be attached via --pid or we launch the benchmark under nsys
        ]

        # Note: For benchmark integration, we typically launch the benchmark under nsys
        # This profiler just prepares the command
        self._nsys_cmd = cmd
        return self._output_file

    async def _start_nsight_compute(self, timestamp: str) -> Path:
        """Start NVIDIA Nsight Compute profiling."""
        self._output_file = self.output_dir / f"ncu_report_{timestamp}"

        # Kernel filter
        kernel_filter = ""
        if self.kernels:
            kernel_filter = "--kernel-id " + " --kernel-id ".join(self.kernels)

        cmd = [
            "ncu",
            "--target-processes", "all",
            "--set", "full",
            "--kernel-id", "::",  # All kernels by default
            "--export", str(self._output_file),
            "--force-overwrite", "true",
        ]

        if kernel_filter:
            cmd.extend(kernel_filter.split())

        self._ncu_cmd = cmd
        return self._output_file

    async def _start_nvml_sampling(self, timestamp: str) -> Path:
        """Start continuous NVML sampling."""
        self._output_file = self.output_dir / f"nvml_samples_{timestamp}.csv"

        # This would run a background sampling loop
        # For now, return the file path where samples will be written
        return self._output_file

    def get_nsys_command(self, benchmark_cmd: List[str]) -> List[str]:
        """Get full nsys command to run benchmark under profiler."""
        if not hasattr(self, '_nsys_cmd'):
            return benchmark_cmd

        # Insert benchmark command after nsys profile options
        # nsys profile [options] -- <benchmark_cmd>
        cmd = self._nsys_cmd + ["--"] + benchmark_cmd
        return cmd

    def get_ncu_command(self, benchmark_cmd: List[str]) -> List[str]:
        """Get full ncu command to run benchmark under profiler."""
        if not hasattr(self, '_ncu_cmd'):
            return benchmark_cmd

        # ncu [options] -- <benchmark_cmd>
        cmd = self._ncu_cmd + ["--"] + benchmark_cmd
        return cmd

    async def stop(self) -> Dict[str, Any]:
        """Stop profiling and return result info."""
        result = {
            "backend": self.backend,
            "output_file": str(self._output_file) if self._output_file else None,
            "duration": self.duration,
        }

        if self._process:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=10)
            except asyncio.TimeoutError:
                self._process.kill()
                await self._process.wait()

        return result


class NVMLSampler:
    """Continuous NVML metric sampling for real-time monitoring."""

    def __init__(
        self,
        interval_ms: int = 100,
        gpu_indices: List[int] = None,
        metrics: List[str] = None
    ):
        self.interval_ms = interval_ms
        self.gpu_indices = gpu_indices or list(range(self._get_gpu_count()))
        self.metrics = metrics or [
            "gpu_util", "mem_util", "encoder_util", "decoder_util",
            "power", "temperature", "clock_sm", "clock_mem",
            "fb_used", "fb_free", "bar1_used", "bar1_free"
        ]
        self._running = False
        self._task = None
        self.samples = []

    def _get_gpu_count(self) -> int:
        try:
            import pynvml
            pynvml.nvmlInit()
            return pynvml.nvmlDeviceGetCount()
        except:
            return 0

    async def start(self):
        """Start sampling."""
        self._running = True
        self._task = asyncio.create_task(self._sample_loop())

    async def stop(self) -> List[Dict[str, Any]]:
        """Stop sampling and return collected samples."""
        self._running = False
        if self._task:
            await self._task
        return self.samples

    async def _sample_loop(self):
        """Background sampling loop."""
        import pynvml

        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices]

        while self._running:
            timestamp = time.time()
            sample = {"timestamp": timestamp, "gpus": []}

            for idx, handle in zip(self.gpu_indices, handles):
                gpu_data = {"index": idx}

                try:
                    # Utilization
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_data["gpu_util"] = util.gpu
                    gpu_data["mem_util"] = util.memory

                    # Memory
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_data["fb_used"] = mem.used
                    gpu_data["fb_free"] = mem.free
                    gpu_data["fb_total"] = mem.total

                    # Power
                    try:
                        gpu_data["power"] = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW to W
                    except:
                        pass

                    # Temperature
                    try:
                        gpu_data["temperature"] = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    except:
                        pass

                    # Clocks
                    try:
                        gpu_data["clock_sm"] = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                        gpu_data["clock_mem"] = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                    except:
                        pass

                    sample["gpus"].append(gpu_data)

                except Exception as e:
                    sample["gpus"].append({"index": idx, "error": str(e)})

            self.samples.append(sample)
            await asyncio.sleep(self.interval_ms / 1000.0)

    def get_summary(self) -> Dict[str, Any]:
        """Compute summary statistics from samples."""
        if not self.samples:
            return {}

        import numpy as np

        summary = {"duration_sec": self.samples[-1]["timestamp"] - self.samples[0]["timestamp"]}

        # Per-GPU summaries
        gpu_summaries = {}
        for gpu_idx in self.gpu_indices:
            gpu_data = {}

            # Collect time series for each metric
            metrics_data = {}
            for sample in self.samples:
                for gpu in sample.get("gpus", []):
                    if gpu.get("index") == gpu_idx:
                        for key, value in gpu.items():
                            if key != "index" and isinstance(value, (int, float)):
                                if key not in metrics_data:
                                    metrics_data[key] = []
                                metrics_data[key].append(value)

            # Compute stats
            for metric, values in metrics_data.items():
                arr = np.array(values)
                gpu_data[metric] = {
                    "mean": float(np.mean(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "std": float(np.std(arr)),
                    "p50": float(np.percentile(arr, 50)),
                    "p90": float(np.percentile(arr, 90)),
                    "p99": float(np.percentile(arr, 99)),
                }

            gpu_summaries[gpu_idx] = gpu_data

        summary["gpus"] = gpu_summaries
        return summary


def generate_nsys_report(qdstrm_path: Path, output_dir: Path) -> Dict[str, Path]:
    """Generate analysis reports from Nsight Systems trace."""
    reports = {}

    # SQLite export for custom analysis
    sqlite_path = output_dir / f"{qdstrm_path.stem}.sqlite"
    subprocess.run(["nsys", "export", "--type", "sqlite", "--output", str(sqlite_path), str(qdstrm_path)])
    reports["sqlite"] = sqlite_path

    # CSV export for key tables
    csv_dir = output_dir / f"{qdstrm_path.stem}_csv"
    subprocess.run(["nsys", "export", "--type", "csv", "--output", str(csv_dir), str(qdstrm_path)])
    reports["csv_dir"] = csv_dir

    # Summary report
    summary_path = output_dir / f"{qdstrm_path.stem}_summary.txt"
    with open(summary_path, "w") as f:
        subprocess.run(["nsys", "stats", "--report", "gpukernsum,gpumemtimesum,nvtxsum", str(qdstrm_path)], stdout=f)
    reports["summary"] = summary_path

    return reports


def generate_ncu_log_analysis(ncu_log_path: Path) -> Dict[str, Any]:
    """Parse Nsight Compute log for key metrics."""
    # NCU logs are typically SQLite or CSV
    # This is a placeholder for parsing logic
    return {
        "log_path": str(ncu_log_path),
        "parsed": False,
        "note": "Implement SQLite parsing for detailed kernel metrics"
    }