"""TensorRT-LLM backend implementation."""

import asyncio
import logging
import time
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base_backend import BaseBackend, BackendConfig, BackendOutput

logger = logging.getLogger(__name__)


class TensorRTLLMBackend(BaseBackend):
    """TensorRT-LLM backend for high-performance GPU inference."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.engine = None
        self.tokenizer = None
        self.trtllm_model_path = None

    async def initialize(self) -> None:
        """Initialize TensorRT-LLM engine."""
        try:
            import tensorrt_llm
            from tensorrt_llm.runtime import ModelRunner
            from transformers import AutoTokenizer
        except ImportError:
            raise RuntimeError(
                "TensorRT-LLM not installed. "
                "Install from: https://github.com/NVIDIA/TensorRT-LLM"
            )

        # Convert HF model to TensorRT-LLM format if needed
        self.trtllm_model_path = await self._prepare_trtllm_model()

        # Load tokenizer
        loop = asyncio.get_event_loop()
        self.tokenizer = await loop.run_in_executor(
            None,
            lambda: AutoTokenizer.from_pretrained(
                self.config.model_path,
                trust_remote_code=self.config.trust_remote_code
            )
        )

        # Initialize ModelRunner
        runner_args = {
            "engine_dir": self.trtllm_model_path,
            "max_batch_size": self.config.extra_args.get("max_batch_size", 8),
            "max_input_len": self.config.max_model_len - self.config.max_output_tokens,
            "max_output_len": self.config.max_output_tokens,
        }

        self.engine = ModelRunner(**runner_args)
        self.initialized = True
        logger.info(f"TensorRT-LLM engine initialized from {self.trtllm_model_path}")

    async def _prepare_trtllm_model(self) -> str:
        """Convert HF model to TensorRT-LLM format or use existing."""
        cache_dir = Path.home() / ".cache" / "inference-benchmark" / "trtllm_models"
        cache_dir.mkdir(parents=True, exist_ok=True)

        model_name = self.config.model_path.replace("/", "_")
        quant_suffix = f"_{self.config.quantization}" if self.config.quantization and self.config.quantization != "none" else ""
        trtllm_path = cache_dir / f"{model_name}{quant_suffix}_tp{self.config.tensor_parallel_size}"

        if trtllm_path.exists() and any(trtllm_path.iterdir()):
            logger.info(f"Using existing TensorRT-LLM model at {trtllm_path}")
            return str(trtllm_path)

        logger.info(f"Converting {self.config.model_path} to TensorRT-LLM format...")

        # Build conversion command
        convert_script = self._get_convert_script()

        cmd = [
            "python", convert_script,
            "--model_dir", self.config.model_path,
            "--output_dir", str(trtllm_path),
            "--tp_size", str(self.config.tensor_parallel_size),
            "--dtype", self.config.dtype if self.config.dtype != "auto" else "float16",
        ]

        if self.config.quantization and self.config.quantization != "none":
            quant_map = {
                "fp8": "fp8",
                "int8": "int8",
                "int4": "int4_awq",
            }
            if self.config.quantization in quant_map:
                cmd.extend(["--quantization", quant_map[self.config.quantization]])

        # Run conversion
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            logger.error(f"Conversion failed: {stderr.decode()}")
            raise RuntimeError(f"TensorRT-LLM model conversion failed: {stderr.decode()}")

        logger.info(f"Model converted to {trtllm_path}")
        return str(trtllm_path)

    def _get_convert_script(self) -> str:
        """Get path to TensorRT-LLM conversion script."""
        # This would typically be in the TensorRT-LLM installation
        import tensorrt_llm
        trtllm_root = Path(tensorrt_llm.__file__).parent.parent

        # Check common locations
        possible_paths = [
            trtllm_root / "examples" / "llama" / "convert_checkpoint.py",
            trtllm_root / "examples" / "models" / "llama" / "convert_checkpoint.py",
            Path("/usr/local/tensorrt_llm/examples/llama/convert_checkpoint.py"),
        ]

        for p in possible_paths:
            if p.exists():
                return str(p)

        raise RuntimeError(
            "TensorRT-LLM conversion script not found. "
            "Please install TensorRT-LLM from source."
        )

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions using TensorRT-LLM."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        # Tokenize prompts
        loop = asyncio.get_event_loop()
        input_ids = await loop.run_in_executor(
            None,
            lambda: self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_model_len - self.config.max_output_tokens
            ).input_ids
        )

        # Prepare sampling config
        sampling_config = {
            "temperature": sampling_params.get("temperature", 0.7),
            "top_p": sampling_params.get("top_p", 0.9),
            "top_k": sampling_params.get("top_k", 1),
            "repetition_penalty": sampling_params.get("repetition_penalty", 1.0),
            "max_new_tokens": sampling_params.get("max_tokens", 512),
        }

        # Generate
        start_time = time.perf_counter()
        output_ids = await loop.run_in_executor(
            None,
            lambda: self.engine.generate(
                input_ids,
                **sampling_config
            )
        )
        end_time = time.perf_counter()

        # Decode outputs
        results = []
        total_time = end_time - start_time

        for i, (prompt, out_ids) in enumerate(zip(prompts, output_ids)):
            # output_ids shape: [batch, seq_len]
            # Get only generated tokens (after prompt)
            input_len = input_ids[i].shape[0]
            generated_ids = out_ids[input_len:]

            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

            num_output_tokens = len(generated_ids)
            num_input_tokens = input_len

            if num_output_tokens > 0:
                tpot = (total_time * 1000) / num_output_tokens
                ttft = tpot * 2  # Approximate
            else:
                ttft = 0
                tpot = 0

            results.append(BackendOutput(
                text=text,
                input_tokens=num_input_tokens,
                output_tokens=num_output_tokens,
                ttft=ttft,
                tpot=tpot,
                finish_reason="stop",
                metadata={"total_time_ms": total_time * 1000}
            ))

        return results

    async def shutdown(self) -> None:
        """Shutdown TensorRT-LLM engine."""
        if self.engine:
            # ModelRunner doesn't have explicit shutdown
            self.engine = None
        self.initialized = False
        logger.info("TensorRT-LLM engine shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self.config.model_path,
            "engine": "tensorrt-llm",
            "trtllm_model_path": self.trtllm_model_path,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "quantization": self.config.quantization,
        }


class TensorRTLLMTrussBackend(BaseBackend):
    """TensorRT-LLM via Triton Inference Server (Truss)."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.base_url = config.extra_args.get("triton_url", "http://localhost:8000")
        self.model_name = config.extra_args.get("model_name", "tensorrt_llm")
        self.session = None

    async def initialize(self) -> None:
        """Initialize Triton client."""
        import aiohttp
        self.session = aiohttp.ClientSession()

        # Check Triton health
        try:
            async with self.session.get(f"{self.base_url}/v2/health/ready") as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Triton server not ready: {resp.status}")
        except Exception as e:
            raise RuntimeError(f"Cannot connect to Triton at {self.base_url}: {e}")

        self.initialized = True
        logger.info(f"Connected to Triton server at {self.base_url}")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate via Triton HTTP API."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        import numpy as np

        results = []

        for prompt in prompts:
            # Prepare input tensors
            input_data = {
                "inputs": [
                    {
                        "name": "TEXT",
                        "shape": [1, 1],
                        "datatype": "BYTES",
                        "data": [prompt]
                    },
                    {
                        "name": "MAX_TOKENS",
                        "shape": [1, 1],
                        "datatype": "INT32",
                        "data": [sampling_params.get("max_tokens", 512)]
                    },
                    {
                        "name": "TEMPERATURE",
                        "shape": [1, 1],
                        "datatype": "FP32",
                        "data": [sampling_params.get("temperature", 0.7)]
                    },
                    {
                        "name": "TOP_P",
                        "shape": [1, 1],
                        "datatype": "FP32",
                        "data": [sampling_params.get("top_p", 0.9)]
                    },
                ]
            }

            start_time = time.perf_counter()
            async with self.session.post(
                f"{self.base_url}/v2/models/{self.model_name}/infer",
                json=input_data
            ) as resp:
                data = await resp.json()
            end_time = time.perf_counter()

            # Parse output
            output_text = data.get("outputs", [{}])[0].get("data", [""])[0]

            results.append(BackendOutput(
                text=output_text,
                input_tokens=len(prompt.split()),  # Approximate
                output_tokens=len(output_text.split()),
                ttft=(end_time - start_time) * 1000,
                tpot=0,  # Triton doesn't expose per-token timing easily
                finish_reason="stop"
            ))

        return results

    async def shutdown(self) -> None:
        """Close session."""
        if self.session:
            await self.session.close()
        self.initialized = False

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "engine": "tensorrt-llm-triton",
            "triton_url": self.base_url,
            "model_name": self.model_name,
        }