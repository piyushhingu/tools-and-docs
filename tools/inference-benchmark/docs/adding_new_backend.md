# Adding a New Backend

This guide explains how to add a new inference backend to the benchmark tool.

## Architecture Overview

The benchmark tool uses a plugin architecture for backends. Each backend implements the `BaseBackend` abstract class.

```
src/backends/
├── __init__.py          # Backend registry
├── base_backend.py      # Abstract base class
├── vllm_backend.py      # vLLM implementation
├── llamacpp_backend.py  # llama.cpp implementation
├── tensorrt_llm_backend.py
├── mlc_llm_backend.py
├── tgi_backend.py
└── ollama_backend.py
```

## Step-by-Step Guide

### 1. Create Backend Module

Create `src/backends/my_backend.py`:

```python
"""MyBackend implementation for inference benchmarking."""

import asyncio
from typing import AsyncIterator, Dict, Any, List, Optional
from pathlib import Path
import logging

from .base_backend import BaseBackend, GenerationRequest, GenerationResult, ModelInfo

logger = logging.getLogger(__name__)


class MyBackend(BaseBackend):
    """Backend for MyInferenceEngine."""
    
    # Backend identifier (must be unique)
    backend_name = "my_backend"
    
    # Supported model formats
    supported_formats = ["hf", "safetensors", "custom_format"]
    
    # Default generation parameters
    default_params = {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
    }
    
    def __init__(
        self,
        model: str,
        device: str = "auto",
        quantization: str = "none",
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        **kwargs
    ):
        super().__init__(
            model=model,
            device=device,
            quantization=quantization,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            **kwargs
        )
        self.engine = None
        self.tokenizer = None
    
    async def load_model(self) -> None:
        """Load the model and tokenizer."""
        logger.info(f"Loading model {self.model} on {self.backend_name}")
        
        # Import your backend's libraries here
        # from my_inference_engine import Engine, Tokenizer
        
        # Example loading logic:
        # self.tokenizer = Tokenizer.from_pretrained(self.model)
        # self.engine = Engine.from_pretrained(
        #     self.model,
        #     device=self.device,
        #     quantization=self.quantization,
        #     tensor_parallel_size=self.tensor_parallel_size,
        # )
        
        # Warmup
        # await self._warmup()
        
        logger.info(f"Model loaded successfully")
    
    async def _warmup(self) -> None:
        """Run warmup requests."""
        warmup_prompts = ["Hello", "The quick brown fox"]
        for prompt in warmup_prompts:
            async for _ in self.generate(prompt, max_tokens=10):
                pass
    
    async def generate(
        self,
        request: GenerationRequest
    ) -> AsyncIterator[GenerationResult]:
        """Generate tokens for a request."""
        # Convert request to your engine's format
        # engine_request = self._convert_request(request)
        
        # Generate
        # async for token in self.engine.generate_stream(engine_request):
        #     yield GenerationResult(
        #         token_id=token.id,
        #         token_text=token.text,
        #         logprobs=token.logprobs,
        #         finish_reason=token.finish_reason,
        #         metrics=token.metrics,  # Optional: timing info
        #     )
        
        # Placeholder implementation
        yield GenerationResult(
            token_id=0,
            token_text="[Not implemented]",
            finish_reason="error",
        )
    
    async def generate_batch(
        self,
        requests: List[GenerationRequest]
    ) -> List[AsyncIterator[GenerationResult]]:
        """Generate for multiple requests (for continuous batching backends)."""
        # If your backend supports native batching, implement here
        # Otherwise, fall back to sequential
        return [self.generate(req) for req in requests]
    
    def get_model_info(self) -> ModelInfo:
        """Get model information."""
        return ModelInfo(
            name=self.model,
            backend=self.backend_name,
            quantization=self.quantization,
            tensor_parallel_size=self.tensor_parallel_size,
            pipeline_parallel_size=self.pipeline_parallel_size,
            # Add backend-specific info
            # context_length=self.engine.config.max_seq_len,
            # vocab_size=self.engine.config.vocab_size,
            # num_layers=self.engine.config.num_layers,
            # hidden_size=self.engine.config.hidden_size,
        )
    
    async def cleanup(self) -> None:
        """Cleanup resources."""
        if self.engine:
            # self.engine.shutdown()
            self.engine = None
        logger.info(f"Backend {self.backend_name} cleaned up")
    
    # Optional: Override for backend-specific features
    
    def supports_feature(self, feature: str) -> bool:
        """Check if backend supports a feature."""
        features = {
            "streaming": True,
            "batch_generation": False,
            "prefix_caching": False,
            "chunked_prefill": False,
            "speculative_decoding": False,
            "quantization_fp8": False,
            "quantization_int8": False,
            "quantization_int4": False,
            "quantization_awq": False,
            "quantization_gptq": False,
            "quantization_gguf": False,
        }
        return features.get(feature, False)
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check endpoint."""
        return {
            "status": "healthy" if self.engine else "not_loaded",
            "backend": self.backend_name,
            "model": self.model,
        }
```

### 2. Register the Backend

Edit `src/backends/__init__.py`:

```python
"""Backend registry for inference engines."""

from .base_backend import BaseBackend, GenerationRequest, GenerationResult, ModelInfo
from .vllm_backend import VLLMBackend, VLLMAsyncBackend
from .llamacpp_backend import LlamaCppBackend, LlamaCppServerBackend
from .tensorrt_llm_backend import TensorRTLLMBackend, TensorRTLLMTritonBackend
from .mlc_llm_backend import MLCBackend, MLCChatBackend
from .tgi_backend import TGIBackend, TGIServerManager
from .ollama_backend import OllamaBackend, OllamaServerManager
from .my_backend import MyBackend  # ADD THIS

# Backend registry
BACKENDS = {
    "vllm": VLLMBackend,
    "vllm-async": VLLMAsyncBackend,
    "llamacpp": LlamaCppBackend,
    "llamacpp-server": LlamaCppServerBackend,
    "tensorrt-llm": TensorRTLLMBackend,
    "tensorrt-llm-triton": TensorRTLLMTritonBackend,
    "mlc-llm": MLCBackend,
    "mlc-chat": MLCChatBackend,
    "tgi": TGIBackend,
    "ollama": OllamaBackend,
    "my_backend": MyBackend,  # ADD THIS
}

# Server managers
SERVER_MANAGERS = {
    "tgi": TGIServerManager,
    "ollama": OllamaServerManager,
}


def get_backend(name: str) -> type:
    """Get backend class by name."""
    if name not in BACKENDS:
        available = ", ".join(BACKENDS.keys())
        raise ValueError(f"Unknown backend: {name}. Available: {available}")
    return BACKENDS[name]


def list_backends() -> Dict[str, str]:
    """List all available backends."""
    return {name: cls.__doc__ or "No description" for name, cls in BACKENDS.items()}


def create_backend(name: str, **kwargs) -> BaseBackend:
    """Create backend instance."""
    backend_class = get_backend(name)
    return backend_class(**kwargs)


__all__ = [
    "BaseBackend",
    "GenerationRequest",
    "GenerationResult",
    "ModelInfo",
    "BACKENDS",
    "SERVER_MANAGERS",
    "get_backend",
    "list_backends",
    "create_backend",
]
```

### 3. Add Configuration

Edit `configs/models.yaml` to add models for your backend:

```yaml
models:
  - name: "my-model-7b"
    hf_id: "my-org/my-model-7b"
    size_params: "7B"
    context_length: 4096
    architecture: "my_arch"
    backend: "my_backend"  # Specify default backend
    tags: ["custom", "chat"]

presets:
  my_backend_models:
    - "my-model-7b"
```

Edit `configs/benchmarks.yaml` to add your backend to suites:

```yaml
suites:
  standard:
    backends: ["vllm", "llamacpp", "tensorrt-llm", "my_backend"]  # ADD
    models: ["llama-3.1-8b", "mistral-7b", "my-model-7b"]  # ADD
```

### 4. Implement Required Methods

The `BaseBackend` requires these methods:

| Method | Required | Description |
|--------|----------|-------------|
| `load_model()` | ✅ | Load model and tokenizer |
| `generate()` | ✅ | Stream generation results |
| `get_model_info()` | ✅ | Return model metadata |
| `cleanup()` | ✅ | Release resources |
| `generate_batch()` | Optional | Native batch generation |
| `supports_feature()` | Optional | Feature flags |
| `health_check()` | Optional | Health endpoint |

### 5. GenerationRequest / GenerationResult

Understand the data structures:

```python
# src/backends/base_backend.py
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

@dataclass
class GenerationRequest:
    prompt: str
    prompt_token_ids: Optional[List[int]] = None
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = -1
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    stream: bool = True
    logprobs: Optional[int] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class GenerationResult:
    token_id: int
    token_text: str
    logprobs: Optional[Dict[int, float]] = None
    finish_reason: Optional[str] = None  # "stop", "length", "error"
    metrics: Optional[Dict[str, float]] = None  # Timing info
    # For final result:
    # generated_text: Optional[str] = None
    # token_ids: Optional[List[int]] = None

@dataclass
class ModelInfo:
    name: str
    backend: str
    quantization: str = "none"
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    context_length: Optional[int] = None
    vocab_size: Optional[int] = None
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)
```

### 6. Testing Your Backend

Create a test script:

```python
# test_my_backend.py
import asyncio
from src.backends import create_backend

async def test_backend():
    backend = create_backend(
        "my_backend",
        model="my-org/my-model-7b",
        device="cuda",
    )
    
    await backend.load_model()
    
    # Test generation
    from src.backends.base_backend import GenerationRequest
    request = GenerationRequest(prompt="Hello, world!", max_tokens=20)
    
    async for result in backend.generate(request):
        print(f"Token: {result.token_text}", end="", flush=True)
    
    print()
    await backend.cleanup()

if __name__ == "__main__":
    asyncio.run(test_backend())
```

Run the test:
```bash
python test_my_backend.py
```

### 7. Integration with Benchmark Runner

The `BenchmarkRunner` in `src/benchmark.py` automatically uses registered backends:

```python
from src.benchmark import BenchmarkRunner

runner = BenchmarkRunner(
    model="my-org/my-model-7b",
    backend="my_backend",
    device="cuda",
)

results = await runner.run(
    prompts=["Prompt 1", "Prompt 2"],
    concurrency=4,
    max_tokens=128,
)
```

## Advanced Features

### Continuous Batching

If your backend supports continuous batching (like vLLM), implement `generate_batch`:

```python
async def generate_batch(
    self,
    requests: List[GenerationRequest]
) -> List[AsyncIterator[GenerationResult]]:
    # Submit all requests to engine
    request_ids = []
    for req in requests:
        req_id = await self.engine.add_request(req)
        request_ids.append(req_id)
    
    # Create iterators for each request
    iterators = []
    for req_id in request_ids:
        iterators.append(self._create_result_iterator(req_id))
    
    return iterators

async def _create_result_iterator(self, request_id: str) -> AsyncIterator[GenerationResult]:
    while True:
        result = await self.engine.get_next_token(request_id)
        if result.is_finished:
            yield GenerationResult(
                token_id=result.token_id,
                token_text=result.token_text,
                finish_reason=result.finish_reason,
            )
            break
        yield GenerationResult(
            token_id=result.token_id,
            token_text=result.token_text,
        )
```

### Prefix Caching

If your backend supports prefix caching:

```python
def supports_feature(self, feature: str) -> bool:
    features = {
        "prefix_caching": True,  # Enable this
        # ...
    }
    return features.get(feature, False)

# Benchmark runner will automatically test with/without prefix caching
```

### Custom Quantization

Add quantization support:

```python
async def load_model(self) -> None:
    quant_method = self.quantization
    
    if quant_method == "my_custom_quant":
        # Load quantized model
        self.engine = Engine.from_quantized(
            self.model,
            quantization="my_custom_quant",
        )
    else:
        # Standard loading
        await super().load_model()
```

### Metrics Collection

Provide timing metrics in `GenerationResult.metrics`:

```python
yield GenerationResult(
    token_id=token_id,
    token_text=token_text,
    metrics={
        "ttft_ms": time_to_first_token,      # For first token
        "tpot_ms": time_per_output_token,    # For subsequent tokens
        "e2e_latency_ms": total_latency,     # End-to-end
    }
)
```

## Common Patterns

### Server-Based Backends (TGI, Ollama, llama.cpp server)

For backends that run as separate servers:

```python
class MyServerBackend(BaseBackend):
    """Client for MyInferenceServer."""
    
    def __init__(self, *args, server_url: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_url = server_url or "http://localhost:8080"
        self.client = None
    
    async def load_model(self):
        import aiohttp
        self.client = aiohttp.ClientSession()
        # Check server health
        async with self.client.get(f"{self.server_url}/health") as resp:
            if resp.status != 200:
                raise RuntimeError("Server not healthy")
    
    async def generate(self, request):
        # Send HTTP request to server
        async with self.client.post(
            f"{self.server_url}/generate",
            json=self._request_to_json(request)
        ) as resp:
            async for line in resp.content:
                yield self._parse_response(line)
    
    async def cleanup(self):
        if self.client:
            await self.client.close()
```

### Local Engine Backends (vLLM, TensorRT-LLM, MLC-LLM)

For backends that load model in-process:

```python
class MyLocalBackend(BaseBackend):
    """In-process MyInferenceEngine."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine = None
    
    async def load_model(self):
        # Load in executor to avoid blocking
        loop = asyncio.get_event_loop()
        self.engine = await loop.run_in_executor(None, self._load_model_sync)
    
    def _load_model_sync(self):
        # Blocking model load
        return Engine.from_pretrained(...)
    
    async def generate(self, request):
        # Run generation in executor
        loop = asyncio.get_event_loop()
        async for result in self._generate_sync(request):
            yield result
    
    def _generate_sync(self, request):
        # Blocking generation
        for token in self.engine.generate(...):
            yield GenerationResult(...)
```

## Debugging Tips

1. **Enable debug logging:**
   ```python
   import logging
   logging.getLogger("src.backends.my_backend").setLevel(logging.DEBUG)
   ```

2. **Test with small model first:**
   ```bash
   python -m src.benchmark --model tiny-model --backend my_backend
   ```

3. **Check BaseBackend compliance:**
   ```python
   from src.backends.base_backend import BaseBackend
   assert issubclass(MyBackend, BaseBackend)
   ```

4. **Verify all abstract methods implemented:**
   ```python
   import inspect
   print([m for m in dir(BaseBackend) if not m.startswith('_')])
   ```

## Checklist for New Backend

- [ ] Create `src/backends/my_backend.py`
- [ ] Implement `BaseBackend` abstract methods
- [ ] Register in `src/backends/__init__.py`
- [ ] Add model configs to `configs/models.yaml`
- [ ] Add to benchmark suites in `configs/benchmarks.yaml`
- [ ] Test with `python -m src.benchmark --backend my_backend`
- [ ] Test comparison script: `python scripts/compare_backends.py --backends my_backend`
- [ ] Document in `docs/backend_comparison.md`
- [ ] Add any backend-specific dependencies to `requirements.txt`

## Example: Complete Minimal Backend

```python
# src/backends/echo_backend.py - Echo backend for testing
"""Echo backend - repeats input for testing."""

import asyncio
from typing import AsyncIterator
from .base_backend import BaseBackend, GenerationRequest, GenerationResult, ModelInfo

class EchoBackend(BaseBackend):
    backend_name = "echo"
    
    async def load_model(self):
        pass  # No model to load
    
    async def generate(self, request: GenerationRequest) -> AsyncIterator[GenerationResult]:
        words = request.prompt.split()
        for i, word in enumerate(words):
            await asyncio.sleep(0.01)  # Simulate generation delay
            yield GenerationResult(
                token_id=i,
                token_text=word + " ",
                finish_reason="length" if i == len(words) - 1 else None,
            )
    
    def get_model_info(self) -> ModelInfo:
        return ModelInfo(name="echo", backend="echo")
    
    async def cleanup(self):
        pass

# Register in __init__.py:
# from .echo_backend import EchoBackend
# BACKENDS["echo"] = EchoBackend
```

This echo backend is useful for testing the benchmark framework without GPU!