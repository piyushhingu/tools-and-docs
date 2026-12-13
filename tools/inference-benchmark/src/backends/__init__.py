"""Backend package for inference benchmark."""

from .base_backend import BaseBackend, BackendConfig, BackendOutput
from .vllm_backend import VLLMBackend
from .tensorrt_llm_backend import TensorRTLLMBackend
from .llamacpp_backend import LlamaCppBackend
from .mlc_llm_backend import MLCLLMBackend
from .tgi_backend import TGIBackend
from .ollama_backend import OllamaBackend

_BACKENDS = {
    "vllm": VLLMBackend,
    "tensorrt-llm": TensorRTLLMBackend,
    "tensorrt_llm": TensorRTLLMBackend,
    "llamacpp": LlamaCppBackend,
    "llama.cpp": LlamaCppBackend,
    "mlc-llm": MLCLLMBackend,
    "mlc_llm": MLCLLMBackend,
    "tgi": TGIBackend,
    "ollama": OllamaBackend,
}


def get_backend(name: str, config: BackendConfig) -> BaseBackend:
    """Get backend instance by name."""
    name_lower = name.lower().replace("-", "_")
    if name_lower not in _BACKENDS:
        raise ValueError(f"Unknown backend: {name}. Available: {list(_BACKENDS.keys())}")
    return _BACKENDS[name_lower](config)


__all__ = [
    "BaseBackend",
    "BackendConfig",
    "BackendOutput",
    "get_backend",
    "VLLMBackend",
    "TensorRTLLMBackend",
    "LlamaCppBackend",
    "MLCLLMBackend",
    "TGIBackend",
    "OllamaBackend",
]