"""vLLM backend implementation."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .base_backend import BaseBackend, BackendConfig, BackendOutput

logger = logging.getLogger(__name__)


class VLLMBackend(BaseBackend):
    """vLLM backend for high-throughput LLM inference."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.llm = None
        self.sampling_params = None

    async def initialize(self) -> None:
        """Initialize vLLM engine."""
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise RuntimeError("vLLM not installed. Run: pip install vllm")

        # Prepare vLLM arguments
        vllm_args = {
            "model": self.config.model_path,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "pipeline_parallel_size": self.config.pipeline_parallel_size,
            "max_model_len": self.config.max_model_len,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "dtype": self.config.dtype if self.config.dtype != "auto" else "auto",
            "trust_remote_code": self.config.trust_remote_code,
            "enable_prefix_caching": self.config.enable_prefix_caching,
            "enable_chunked_prefill": self.config.enable_chunked_prefill,
        }

        # Handle quantization
        if self.config.quantization and self.config.quantization != "none":
            quant_map = {
                "awq": "awq",
                "gptq": "gptq",
                "fp8": "fp8",
                "int8": "int8",
                "int4": "int4",
            }
            if self.config.quantization in quant_map:
                vllm_args["quantization"] = quant_map[self.config.quantization]

        # Add extra args
        vllm_args.update(self.config.extra_args)

        logger.info(f"Initializing vLLM with args: {vllm_args}")

        # Run in executor to avoid blocking
        loop = asyncio.get_event_loop()
        self.llm = await loop.run_in_executor(None, lambda: LLM(**vllm_args))

        self.initialized = True
        logger.info("vLLM engine initialized")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions using vLLM."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        from vllm import SamplingParams

        # Create sampling params
        vllm_sampling_params = SamplingParams(
            temperature=sampling_params.get("temperature", 0.7),
            top_p=sampling_params.get("top_p", 0.9),
            max_tokens=sampling_params.get("max_tokens", 512),
            top_k=sampling_params.get("top_k", -1),
            repetition_penalty=sampling_params.get("repetition_penalty", 1.0),
            stop=sampling_params.get("stop", None),
            include_stop_str_in_output=sampling_params.get("include_stop_str_in_output", False),
            skip_special_tokens=sampling_params.get("skip_special_tokens", True),
            spaces_between_special_tokens=sampling_params.get("spaces_between_special_tokens", True),
        )

        # Format prompts with chat template if needed
        formatted_prompts = prompts  # Assume pre-formatted or use tokenizer

        # Generate
        loop = asyncio.get_event_loop()
        start_time = time.perf_counter()

        # vLLM generate is sync, run in executor
        outputs = await loop.run_in_executor(
            None,
            lambda: self.llm.generate(formatted_prompts, vllm_sampling_params)
        )

        total_time = time.perf_counter() - start_time

        # Process outputs
        results = []
        for output in outputs:
            # Calculate timing metrics
            # Note: vLLM doesn't directly expose TTFT/TPOT, we approximate
            # For accurate metrics, use vLLM's metrics or custom callback
            num_output_tokens = len(output.outputs[0].token_ids) if output.outputs else 0
            num_input_tokens = len(output.prompt_token_ids) if output.prompt_token_ids else 0

            # Approximate: assume uniform token generation time
            if num_output_tokens > 0:
                tpot = (total_time * 1000) / num_output_tokens  # ms per token
                # Rough TTFT estimate: prefill is typically 2-5x decode time
                ttft = tpot * min(3, num_input_tokens / 512)  # scale with input length
            else:
                ttft = 0
                tpot = 0

            results.append(BackendOutput(
                text=output.outputs[0].text if output.outputs else "",
                input_tokens=num_input_tokens,
                output_tokens=num_output_tokens,
                ttft=ttft,
                tpot=tpot,
                finish_reason=output.outputs[0].finish_reason if output.outputs else "stop",
                metadata={
                    "prompt": output.prompt,
                    "total_time_ms": total_time * 1000,
                }
            ))

        return results

    async def shutdown(self) -> None:
        """Shutdown vLLM engine."""
        if self.llm:
            # vLLM doesn't have explicit shutdown, but we can delete reference
            del self.llm
            self.llm = None
        self.initialized = False
        logger.info("vLLM engine shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        if not self.llm:
            return {}

        return {
            "model": self.config.model_path,
            "max_model_len": self.config.max_model_len,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "pipeline_parallel_size": self.config.pipeline_parallel_size,
            "quantization": self.config.quantization,
        }


class VLLMAsyncBackend(BaseBackend):
    """vLLM AsyncLLMEngine for streaming and concurrent requests."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.engine = None
        self.tokenizer = None

    async def initialize(self) -> None:
        """Initialize vLLM AsyncLLMEngine."""
        try:
            from vllm import AsyncLLMEngine
            from vllm.engine.arg_utils import AsyncEngineArgs
            from transformers import AutoTokenizer
        except ImportError:
            raise RuntimeError("vLLM or transformers not installed")

        engine_args = AsyncEngineArgs(
            model=self.config.model_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            pipeline_parallel_size=self.config.pipeline_parallel_size,
            max_model_len=self.config.max_model_len,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            dtype=self.config.dtype if self.config.dtype != "auto" else "auto",
            trust_remote_code=self.config.trust_remote_code,
            enable_prefix_caching=self.config.enable_prefix_caching,
            enable_chunked_prefill=self.config.enable_chunked_prefill,
        )

        if self.config.quantization and self.config.quantization != "none":
            quant_map = {"awq": "awq", "gptq": "gptq", "fp8": "fp8", "int8": "int8", "int4": "int4"}
            if self.config.quantization in quant_map:
                engine_args.quantization = quant_map[self.config.quantization]

        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=self.config.trust_remote_code
        )

        self.initialized = True
        logger.info("vLLM AsyncLLMEngine initialized")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions using async engine with streaming."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        from vllm import SamplingParams
        from vllm.utils import random_uuid

        vllm_sampling_params = SamplingParams(
            temperature=sampling_params.get("temperature", 0.7),
            top_p=sampling_params.get("top_p", 0.9),
            max_tokens=sampling_params.get("max_tokens", 512),
        )

        results = []

        async def generate_single(prompt: str) -> BackendOutput:
            request_id = random_uuid()
            start_time = time.perf_counter()
            first_token_time = None
            token_timestamps = []

            # Stream generation
            async for request_output in self.engine.generate(
                prompt, vllm_sampling_params, request_id
            ):
                if request_output.outputs:
                    output = request_output.outputs[0]
                    if first_token_time is None and output.token_ids:
                        first_token_time = time.perf_counter()
                    if output.token_ids:
                        token_timestamps.append(time.perf_counter())

            end_time = time.perf_counter()

            # Calculate metrics
            ttft = (first_token_time - start_time) * 1000 if first_token_time else 0
            total_tokens = len(token_timestamps)
            if total_tokens > 1:
                tpot = ((end_time - first_token_time) * 1000) / (total_tokens - 1) if first_token_time else 0
            else:
                tpot = 0

            return BackendOutput(
                text=output.text if 'output' in locals() and output else "",
                input_tokens=len(request_output.prompt_token_ids) if 'request_output' in locals() else 0,
                output_tokens=total_tokens,
                ttft=ttft,
                tpot=tpot,
                token_timestamps=[(ts - start_time) * 1000 for ts in token_timestamps],
                finish_reason="stop"
            )

        # Run all generations concurrently
        tasks = [generate_single(p) for p in prompts]
        results = await asyncio.gather(*tasks)

        return results

    async def shutdown(self) -> None:
        """Shutdown async engine."""
        if self.engine:
            await self.engine.shutdown()
        self.initialized = False
        logger.info("vLLM AsyncLLMEngine shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self.config.model_path,
            "engine": "async",
            "max_model_len": self.config.max_model_len,
        }