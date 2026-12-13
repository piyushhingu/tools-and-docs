"""Base backend interface for LLM inference."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class BackendConfig:
    """Configuration for inference backend."""
    model_path: str
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    max_model_len: int = 4096
    enable_prefix_caching: bool = False
    enable_chunked_prefill: bool = False
    quantization: Optional[str] = None
    gpu_memory_utilization: float = 0.9
    dtype: str = "auto"  # auto, float16, bfloat16, float32
    trust_remote_code: bool = True
    # Backend-specific extra args
    extra_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BackendOutput:
    """Output from a generation request."""
    text: str
    input_tokens: int
    output_tokens: int
    ttft: float = 0.0  # Time to first token (ms)
    tpot: float = 0.0  # Time per output token (ms)
    finish_reason: str = "stop"
    # Optional: token-level timing for detailed analysis
    token_timestamps: List[float] = field(default_factory=list)
    # Optional: metadata
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseBackend(ABC):
    """Abstract base class for inference backends."""

    def __init__(self, config: BackendConfig):
        self.config = config
        self.initialized = False
        self.engine = None

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the backend engine."""
        pass

    @abstractmethod
    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions for a batch of prompts."""
        pass

    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the backend and release resources."""
        pass

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        pass

    async def warmup(self, num_requests: int = 5) -> None:
        """Run warmup requests."""
        prompts = ["Hello, how are you?"] * num_requests
        sampling_params = {"max_tokens": 10, "temperature": 0.0}
        await self.generate(prompts, sampling_params)
        logger.info(f"Warmup completed with {num_requests} requests")


# Utility functions for common backend operations
def format_prompt(prompt: str, template: str = "chat") -> str:
    """Format prompt according to model's chat template."""
    if template == "chat":
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    elif template == "llama3":
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    elif template == "mistral":
        return f"<s>[INST] {prompt} [/INST]"
    elif template == "gemma":
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    elif template == "qwen":
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    elif template == "phi3":
        return f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
    return prompt


def detect_chat_template(model_path: str) -> str:
    """Detect chat template from model path/name."""
    model_lower = model_path.lower()
    if "llama-3" in model_lower or "llama3" in model_lower:
        return "llama3"
    elif "mistral" in model_lower or "mixtral" in model_lower:
        return "mistral"
    elif "gemma" in model_lower:
        return "gemma"
    elif "qwen" in model_lower:
        return "qwen"
    elif "phi-3" in model_lower or "phi3" in model_lower:
        return "phi3"
    return "chat"