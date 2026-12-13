"""KV Cache metrics for tracking cache usage and efficiency."""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np


@dataclass
class KVCacheMetrics:
    """KV Cache usage metrics."""

    # Per-request metrics
    kv_cache_used_tokens: List[int] = field(default_factory=list)
    kv_cache_capacity_tokens: List[int] = field(default_factory=list)
    kv_cache_hit_rate: List[float] = field(default_factory=list)
    prefix_cache_hit_rate: List[float] = field(default_factory=list)

    # Aggregate
    total_blocks: int = 0
    used_blocks: int = 0
    free_blocks: int = 0
    block_size: int = 16  # tokens per block (typical for PagedAttention)

    def record_request(
        self,
        used_tokens: int,
        capacity_tokens: int,
        hit_rate: float = 0.0,
        prefix_hit_rate: float = 0.0
    ) -> None:
        """Record KV cache metrics for a request."""
        self.kv_cache_used_tokens.append(used_tokens)
        self.kv_cache_capacity_tokens.append(capacity_tokens)
        self.kv_cache_hit_rate.append(hit_rate)
        self.prefix_cache_hit_rate.append(prefix_hit_rate)

    def record_blocks(self, total: int, used: int, free: int, block_size: int = 16) -> None:
        """Record block-level metrics."""
        self.total_blocks = total
        self.used_blocks = used
        self.free_blocks = free
        self.block_size = block_size

    def compute(self) -> Dict[str, Any]:
        """Compute KV cache statistics."""
        if not self.kv_cache_used_tokens:
            return {
                "usage_percent": 0,
                "hit_rate_mean": 0,
                "prefix_hit_rate_mean": 0,
                "fragmentation": 0,
            }

        # Usage percentage
        used_arr = np.array(self.kv_cache_used_tokens)
        cap_arr = np.array(self.kv_cache_capacity_tokens)
        usage_pct = (used_arr / cap_arr * 100).mean() if cap_arr.mean() > 0 else 0

        # Hit rates
        hit_rate_mean = np.mean(self.kv_cache_hit_rate) if self.kv_cache_hit_rate else 0
        prefix_hit_mean = np.mean(self.prefix_cache_hit_rate) if self.prefix_cache_hit_rate else 0

        # Fragmentation (free blocks / total blocks)
        fragmentation = 0
        if self.total_blocks > 0:
            fragmentation = self.free_blocks / self.total_blocks

        return {
            "usage_percent": float(usage_pct),
            "hit_rate_mean": float(hit_rate_mean),
            "hit_rate_p50": float(np.percentile(self.kv_cache_hit_rate, 50)) if self.kv_cache_hit_rate else 0,
            "hit_rate_p90": float(np.percentile(self.kv_cache_hit_rate, 90)) if self.kv_cache_hit_rate else 0,
            "prefix_hit_rate_mean": float(prefix_hit_mean),
            "fragmentation": float(fragmentation),
            "total_blocks": self.total_blocks,
            "used_blocks": self.used_blocks,
            "free_blocks": self.free_blocks,
            "block_size": self.block_size,
            "total_capacity_tokens": self.total_blocks * self.block_size,
            "used_tokens_mean": float(np.mean(used_arr)),
            "used_tokens_max": float(np.max(used_arr)),
        }


@dataclass
class PagedAttentionMetrics:
    """PagedAttention specific metrics (vLLM style)."""

    num_blocks: int = 0
    block_size: int = 16
    gpu_blocks: int = 0
    cpu_blocks: int = 0
    free_gpu_blocks: int = 0
    free_cpu_blocks: int = 0

    # Per-iteration
    gpu_cache_usage: List[float] = field(default_factory=list)
    cpu_cache_usage: List[float] = field(default_factory=list)
    swap_events: int = 0  # GPU <-> CPU swaps

    def record(self, gpu_usage: float, cpu_usage: float) -> None:
        """Record cache usage for an iteration."""
        self.gpu_cache_usage.append(gpu_usage)
        self.cpu_cache_usage.append(cpu_usage)

    def record_swap(self):
        """Record a swap event."""
        self.swap_events += 1

    def compute(self) -> Dict[str, Any]:
        import numpy as np

        return {
            "gpu_cache_usage_mean": float(np.mean(self.gpu_cache_usage)) if self.gpu_cache_usage else 0,
            "gpu_cache_usage_max": float(np.max(self.gpu_cache_usage)) if self.gpu_cache_usage else 0,
            "cpu_cache_usage_mean": float(np.mean(self.cpu_cache_usage)) if self.cpu_cache_usage else 0,
            "swap_events": self.swap_events,
            "total_gpu_blocks": self.gpu_blocks,
            "total_cpu_blocks": self.cpu_blocks,
            "block_size": self.block_size,
        }


def estimate_kv_cache_size(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    max_seq_len: int,
    batch_size: int,
    dtype: str = "float16"
) -> Dict[str, Any]:
    """Estimate KV cache memory requirements."""

    dtype_bytes = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1, "fp8": 1}.get(dtype, 2)

    # KV cache per token per layer: 2 * num_heads * head_dim (K + V)
    bytes_per_token_per_layer = 2 * num_heads * head_dim * dtype_bytes

    # Total for sequence
    bytes_per_sequence = bytes_per_token_per_layer * num_layers * max_seq_len

    # Total for batch
    total_bytes = bytes_per_sequence * batch_size

    return {
        "bytes_per_token_per_layer": bytes_per_token_per_layer,
        "bytes_per_sequence_mb": bytes_per_sequence / 1024**2,
        "total_mb": total_bytes / 1024**2,
        "total_gb": total_bytes / 1024**3,
        "dtype": dtype,
        "config": {
            "num_layers": num_layers,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "max_seq_len": max_seq_len,
            "batch_size": batch_size,
        }
    }


# Common model configurations
MODEL_KV_CONFIGS = {
    "llama-7b": {"num_layers": 32, "num_heads": 32, "head_dim": 128},
    "llama-13b": {"num_layers": 40, "num_heads": 40, "head_dim": 128},
    "llama-30b": {"num_layers": 60, "num_heads": 52, "head_dim": 128},
    "llama-65b": {"num_layers": 80, "num_heads": 64, "head_dim": 128},
    "llama-3-8b": {"num_layers": 32, "num_heads": 32, "head_dim": 128},
    "llama-3-70b": {"num_layers": 80, "num_heads": 64, "head_dim": 128},
    "mistral-7b": {"num_layers": 32, "num_heads": 32, "head_dim": 128},
    "mixtral-8x7b": {"num_layers": 32, "num_heads": 32, "head_dim": 128},  # MoE
    "qwen-7b": {"num_layers": 32, "num_heads": 32, "head_dim": 128},
    "qwen-14b": {"num_layers": 40, "num_heads": 40, "head_dim": 128},
    "qwen-72b": {"num_layers": 80, "num_heads": 64, "head_dim": 128},
    "gemma-7b": {"num_layers": 28, "num_heads": 16, "head_dim": 256},  # GQA
    "phi-3-mini": {"num_layers": 32, "num_heads": 32, "head_dim": 96},
}


def get_model_kv_config(model_name: str) -> Dict[str, int]:
    """Get KV cache config for a known model."""
    model_lower = model_name.lower()
    for key, config in MODEL_KV_CONFIGS.items():
        if key in model_lower:
            return config
    # Default to Llama-7B config
    return MODEL_KV_CONFIGS["llama-7b"]