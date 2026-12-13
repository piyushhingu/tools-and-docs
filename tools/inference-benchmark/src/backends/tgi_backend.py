"""HuggingFace TGI (Text Generation Inference) backend."""

import asyncio
import logging
import time
import json
from typing import Any, Dict, List, Optional

import aiohttp

from .base_backend import BaseBackend, BackendConfig, BackendOutput

logger = logging.getLogger(__name__)


class TGIBackend(BaseBackend):
    """HuggingFace Text Generation Inference backend."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.base_url = config.extra_args.get("base_url", "http://localhost:8080")
        self.session = None
        self.model_info = {}

    async def initialize(self) -> None:
        """Initialize TGI client."""
        self.session = aiohttp.ClientSession()

        # Check server health and get model info
        try:
            async with self.session.get(f"{self.base_url}/health") as resp:
                if resp.status != 200:
                    raise RuntimeError(f"TGI server not healthy: {resp.status}")

            async with self.session.get(f"{self.base_url}/info") as resp:
                self.model_info = await resp.json()

        except Exception as e:
            raise RuntimeError(f"Cannot connect to TGI at {self.base_url}: {e}")

        self.initialized = True
        logger.info(f"Connected to TGI server at {self.base_url}")
        logger.info(f"Model: {self.model_info.get('model_id', 'unknown')}")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions via TGI API."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        results = []

        async def generate_single(prompt: str) -> BackendOutput:
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": sampling_params.get("max_tokens", 512),
                    "temperature": sampling_params.get("temperature", 0.7),
                    "top_p": sampling_params.get("top_p", 0.9),
                    "top_k": sampling_params.get("top_k", 1),
                    "repetition_penalty": sampling_params.get("repetition_penalty", 1.0),
                    "stop": sampling_params.get("stop", []),
                    "do_sample": sampling_params.get("temperature", 0.7) > 0,
                    "return_full_text": False,
                    "details": True,  # Get token-level details
                }
            }

            start_time = time.perf_counter()
            first_token_time = None
            token_timestamps = []
            output_text = ""

            # Stream generation
            async with self.session.post(
                f"{self.base_url}/generate_stream",
                json=payload
            ) as resp:
                async for line in resp.content:
                    line = line.decode('utf-8').strip()
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
                        if data.get("token", {}).get("text"):
                            current_time = time.perf_counter()
                            if first_token_time is None:
                                first_token_time = current_time
                            token_timestamps.append(current_time)
                            output_text += data["token"]["text"]
                        if data.get("details"):
                            # Generation finished
                            pass

            end_time = time.perf_counter()

            # Calculate metrics
            ttft = (first_token_time - start_time) * 1000 if first_token_time else 0
            total_tokens = len(token_timestamps)
            if total_tokens > 1 and first_token_time:
                tpot = ((end_time - first_token_time) * 1000) / (total_tokens - 1)
            else:
                tpot = 0

            return BackendOutput(
                text=output_text,
                input_tokens=0,  # TGI doesn't return input tokens in stream
                output_tokens=total_tokens,
                ttft=ttft,
                tpot=tpot,
                token_timestamps=[(ts - start_time) * 1000 for ts in token_timestamps],
                finish_reason="stop"
            )

        # For batch, TGI supports concurrent requests
        tasks = [generate_single(p) for p in prompts]
        results = await asyncio.gather(*tasks)

        return results

    async def shutdown(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
        self.initialized = False
        logger.info("TGI client shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "engine": "tgi",
            "base_url": self.base_url,
            "model_id": self.model_info.get("model_id"),
            "model_sha": self.model_info.get("model_sha"),
        }


class TGIServerManager:
    """Manager for launching TGI server via Docker."""

    def __init__(self, model_id: str, port: int = 8080, gpus: str = "all"):
        self.model_id = model_id
        self.port = port
        self.gpus = gpus
        self.container_id = None

    async def start(self, quantization: Optional[str] = None) -> str:
        """Start TGI server in Docker."""
        # Build Docker command
        cmd = [
            "docker", "run", "-d",
            "--gpus", self.gpus,
            "-p", f"{self.port}:80",
            "-v", f"$HF_HOME:/data",
            "ghcr.io/huggingface/text-generation-inference:latest",
            "--model-id", self.model_id,
        ]

        if quantization:
            quant_args = {
                "awq": "--quantize awq",
                "gptq": "--quantize gptq",
                "fp8": "--quantize fp8",
                "int8": "--quantize int8",
                "int4": "--quantize bitsandbytes-nf4",
            }
            if quantization in quant_args:
                cmd.append(quant_args[quantization])

        # Run container
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            raise RuntimeError(f"Failed to start TGI: {stderr.decode()}")

        self.container_id = stdout.decode().strip()
        logger.info(f"TGI container started: {self.container_id}")

        # Wait for server to be ready
        await self._wait_for_ready()

        return f"http://localhost:{self.port}"

    async def _wait_for_ready(self, timeout: int = 300):
        """Wait for TGI server to be ready."""
        import aiohttp
        async with aiohttp.ClientSession() as session:
            start = time.time()
            while time.time() - start < timeout:
                try:
                    async with session.get(f"http://localhost:{self.port}/health") as resp:
                        if resp.status == 200:
                            return
                except:
                    pass
                await asyncio.sleep(2)
            raise RuntimeError("TGI server did not become ready in time")

    async def stop(self):
        """Stop TGI container."""
        if self.container_id:
            process = await asyncio.create_subprocess_exec(
                "docker", "stop", self.container_id
            )
            await process.communicate()
            logger.info(f"TGI container stopped: {self.container_id}")