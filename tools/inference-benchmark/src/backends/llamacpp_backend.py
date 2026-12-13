"""llama.cpp backend implementation."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .base_backend import BaseBackend, BackendConfig, BackendOutput

logger = logging.getLogger(__name__)


class LlamaCppBackend(BaseBackend):
    """llama.cpp backend for CPU/GPU inference with GGUF models."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.llm = None
        self.model_path = config.model_path

    async def initialize(self) -> None:
        """Initialize llama.cpp engine."""
        try:
            from llama_cpp import Llama
        except ImportError:
            raise RuntimeError("llama-cpp-python not installed. Run: pip install llama-cpp-python")

        # Prepare llama.cpp arguments
        llamacpp_args = {
            "model_path": self.config.model_path,
            "n_ctx": self.config.max_model_len,
            "n_gpu_layers": 0,  # CPU-only mode for compatibility
            "n_batch": 512,
            "n_threads": None,  # Auto-detect
            "verbose": False,
            "use_mmap": True,
            "use_mlock": False,
        }

        # Tensor parallelism not directly supported in llama.cpp
        # Use n_gpu_layers for multi-GPU
        if self.config.tensor_parallel_size > 1:
            logger.warning("llama.cpp doesn't support tensor parallelism natively. Using single GPU with all layers.")

        logger.info(f"Initializing llama.cpp with args: {llamacpp_args}")

        loop = asyncio.get_event_loop()
        self.llm = await loop.run_in_executor(None, lambda: Llama(**llamacpp_args))

        self.initialized = True
        logger.info("llama.cpp engine initialized")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions using llama.cpp."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        results = []

        async def generate_single(prompt: str) -> BackendOutput:
            start_time = time.perf_counter()
            first_token_time = None
            token_timestamps = []
            output_tokens = []

            # Stream generation
            stream = self.llm(
                prompt,
                max_tokens=sampling_params.get("max_tokens", 512),
                temperature=sampling_params.get("temperature", 0.7),
                top_p=sampling_params.get("top_p", 0.9),
                top_k=sampling_params.get("top_k", 40),
                repeat_penalty=sampling_params.get("repetition_penalty", 1.1),
                stop=sampling_params.get("stop", None),
                stream=True,
            )

            full_text = ""
            for token_data in stream:
                current_time = time.perf_counter()
                token = token_data["choices"][0]["text"]
                full_text += token
                output_tokens.append(token)

                if first_token_time is None:
                    first_token_time = current_time
                token_timestamps.append(current_time)

            end_time = time.perf_counter()

            # Calculate metrics
            ttft = (first_token_time - start_time) * 1000 if first_token_time else 0
            total_tokens = len(output_tokens)
            if total_tokens > 1 and first_token_time:
                tpot = ((end_time - first_token_time) * 1000) / (total_tokens - 1)
            else:
                tpot = 0

            # Get input token count
            input_tokens = len(self.llm.tokenize(prompt.encode()))

            return BackendOutput(
                text=full_text,
                input_tokens=input_tokens,
                output_tokens=total_tokens,
                ttft=ttft,
                tpot=tpot,
                token_timestamps=[(ts - start_time) * 1000 for ts in token_timestamps],
                finish_reason="stop"
            )

        # Run sequentially (llama.cpp doesn't support true batching)
        # For batch, we can run concurrent single generations
        tasks = [generate_single(p) for p in prompts]
        results = await asyncio.gather(*tasks)

        return results

    async def shutdown(self) -> None:
        """Shutdown llama.cpp engine."""
        if self.llm:
            del self.llm
            self.llm = None
        self.initialized = False
        logger.info("llama.cpp engine shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self.config.model_path,
            "engine": "llama.cpp",
            "n_ctx": self.config.max_model_len,
        }


class LlamaCppServerBackend(BaseBackend):
    """llama.cpp server backend (connect to running llama-server)."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.base_url = config.extra_args.get("base_url", "http://localhost:8080")
        self.session = None

    async def initialize(self) -> None:
        """Initialize HTTP client."""
        import aiohttp
        self.session = aiohttp.ClientSession()

        # Check server health
        try:
            async with self.session.get(f"{self.base_url}/health") as resp:
                if resp.status != 200:
                    raise RuntimeError(f"llama.cpp server not healthy: {resp.status}")
        except Exception as e:
            raise RuntimeError(f"Cannot connect to llama.cpp server at {self.base_url}: {e}")

        self.initialized = True
        logger.info(f"Connected to llama.cpp server at {self.base_url}")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate via llama.cpp server API."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        results = []

        async def generate_single(prompt: str) -> BackendOutput:
            payload = {
                "prompt": prompt,
                "n_predict": sampling_params.get("max_tokens", 512),
                "temperature": sampling_params.get("temperature", 0.7),
                "top_p": sampling_params.get("top_p", 0.9),
                "top_k": sampling_params.get("top_k", 40),
                "repeat_penalty": sampling_params.get("repetition_penalty", 1.1),
                "stop": sampling_params.get("stop", []),
                "stream": False,
            }

            start_time = time.perf_counter()
            async with self.session.post(f"{self.base_url}/completion", json=payload) as resp:
                data = await resp.json()
            end_time = time.perf_counter()

            # llama.cpp server returns timing info
            timings = data.get("timings", {})
            ttft = timings.get("prompt_ms", 0)  # Prompt processing time
            tpot = timings.get("predicted_per_token_ms", 0)

            return BackendOutput(
                text=data.get("content", ""),
                input_tokens=timings.get("prompt_n", 0),
                output_tokens=timings.get("predicted_n", 0),
                ttft=ttft,
                tpot=tpot,
                finish_reason="stop"
            )

        tasks = [generate_single(p) for p in prompts]
        results = await asyncio.gather(*tasks)

        return results

    async def shutdown(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
        self.initialized = False

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "engine": "llama.cpp-server",
            "base_url": self.base_url,
        }