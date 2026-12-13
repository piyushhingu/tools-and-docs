"""Ollama backend implementation."""

import asyncio
import logging
import time
import json
from typing import Any, Dict, List, Optional

import aiohttp

from .base_backend import BaseBackend, BackendConfig, BackendOutput

logger = logging.getLogger(__name__)


class OllamaBackend(BaseBackend):
    """Ollama backend for local LLM inference."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.base_url = config.extra_args.get("base_url", "http://localhost:11434")
        self.model_name = config.model_path  # Ollama model name (e.g., "llama3.1:8b")
        self.session = None

    async def initialize(self) -> None:
        """Initialize Ollama client."""
        self.session = aiohttp.ClientSession()

        # Check server health
        try:
            async with self.session.get(f"{self.base_url}/api/tags") as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Ollama server not responding: {resp.status}")

                data = await resp.json()
                models = [m["name"] for m in data.get("models", [])]
                if self.model_name not in models:
                    logger.warning(f"Model {self.model_name} not found locally. Available: {models}")
                    # Try to pull the model
                    await self._pull_model()

        except Exception as e:
            raise RuntimeError(f"Cannot connect to Ollama at {self.base_url}: {e}")

        self.initialized = True
        logger.info(f"Connected to Ollama at {self.base_url}, model: {self.model_name}")

    async def _pull_model(self):
        """Pull model if not available locally."""
        logger.info(f"Pulling model {self.model_name}...")
        async with self.session.post(
            f"{self.base_url}/api/pull",
            json={"name": self.model_name, "stream": False}
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Failed to pull model: {await resp.text()}")
        logger.info(f"Model {self.model_name} pulled successfully")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions via Ollama API."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        results = []

        async def generate_single(prompt: str) -> BackendOutput:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "options": {
                    "temperature": sampling_params.get("temperature", 0.7),
                    "top_p": sampling_params.get("top_p", 0.9),
                    "top_k": sampling_params.get("top_k", 40),
                    "repeat_penalty": sampling_params.get("repetition_penalty", 1.1),
                    "num_predict": sampling_params.get("max_tokens", 512),
                    "stop": sampling_params.get("stop", []),
                },
                "stream": True,
            }

            start_time = time.perf_counter()
            first_token_time = None
            token_timestamps = []
            output_text = ""

            async with self.session.post(
                f"{self.base_url}/api/generate",
                json=payload
            ) as resp:
                async for line in resp.content:
                    line = line.decode('utf-8').strip()
                    if not line:
                        continue
                    data = json.loads(line)

                    if "response" in data:
                        current_time = time.perf_counter()
                        if first_token_time is None:
                            first_token_time = current_time
                        output_text += data["response"]
                        token_timestamps.append(current_time)

                    if data.get("done", False):
                        # Get final metrics from response
                        eval_count = data.get("eval_count", 0)
                        eval_duration = data.get("eval_duration", 0)  # nanoseconds
                        prompt_eval_count = data.get("prompt_eval_count", 0)
                        prompt_eval_duration = data.get("prompt_eval_duration", 0)
                        break

            end_time = time.perf_counter()

            # Calculate metrics from Ollama's timing
            if eval_duration > 0 and eval_count > 0:
                tpot = (eval_duration / 1_000_000) / eval_count  # ms per token
            else:
                total_tokens = len(token_timestamps)
                if total_tokens > 1 and first_token_time:
                    tpot = ((end_time - first_token_time) * 1000) / (total_tokens - 1)
                else:
                    tpot = 0

            if prompt_eval_duration > 0:
                ttft = prompt_eval_duration / 1_000_000  # ms
            elif first_token_time:
                ttft = (first_token_time - start_time) * 1000
            else:
                ttft = 0

            return BackendOutput(
                text=output_text,
                input_tokens=prompt_eval_count if prompt_eval_count > 0 else len(prompt.split()),
                output_tokens=eval_count if eval_count > 0 else len(output_text.split()),
                ttft=ttft,
                tpot=tpot,
                token_timestamps=[(ts - start_time) * 1000 for ts in token_timestamps],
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
        logger.info("Ollama client shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "engine": "ollama",
            "base_url": self.base_url,
            "model": self.model_name,
        }


class OllamaServerManager:
    """Manager for Ollama server (usually runs as system service)."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    async def is_running(self) -> bool:
        """Check if Ollama is running."""
        import aiohttp
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/api/tags") as resp:
                    return resp.status == 200
        except:
            return False

    async def list_models(self) -> List[Dict[str, Any]]:
        """List available models."""
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/api/tags") as resp:
                data = await resp.json()
                return data.get("models", [])

    async def pull_model(self, model_name: str) -> bool:
        """Pull a model."""
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/api/pull",
                json={"name": model_name, "stream": False}
            ) as resp:
                return resp.status == 200

    async def delete_model(self, model_name: str) -> bool:
        """Delete a model."""
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.delete(
                f"{self.base_url}/api/delete",
                json={"name": model_name}
            ) as resp:
                return resp.status == 200