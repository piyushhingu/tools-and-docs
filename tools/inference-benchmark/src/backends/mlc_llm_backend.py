"""MLC-LLM backend implementation."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .base_backend import BaseBackend, BackendConfig, BackendOutput

logger = logging.getLogger(__name__)


class MLCLLMBackend(BaseBackend):
    """MLC-LLM backend for TVM-compiled models."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.model = None
        self.tokenizer = None

    async def initialize(self) -> None:
        """Initialize MLC-LLM engine."""
        try:
            from mlc_llm import MLCEngine
            from transformers import AutoTokenizer
        except ImportError:
            raise RuntimeError(
                "MLC-LLM not installed. "
                "Install from: https://github.com/mlc-ai/mlc-llm"
            )

        # MLC-LLM uses pre-compiled models from Hugging Face
        # Format: org/model-name-quantization (e.g., HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1)
        model_id = self._resolve_mlc_model_id()

        logger.info(f"Initializing MLC-LLM with model: {model_id}")

        loop = asyncio.get_event_loop()
        self.model = await loop.run_in_executor(
            None,
            lambda: MLCEngine(model_id)
        )

        # Load tokenizer from original HF model
        self.tokenizer = await loop.run_in_executor(
            None,
            lambda: AutoTokenizer.from_pretrained(
                self.config.model_path,
                trust_remote_code=self.config.trust_remote_code
            )
        )

        self.initialized = True
        logger.info("MLC-LLM engine initialized")

    def _resolve_mlc_model_id(self) -> str:
        """Resolve HF model ID to MLC-LLM model ID."""
        # MLC-LLM models are hosted at mlc-ai organization
        # Common pattern: HF://mlc-ai/{model-name}-{quantization}

        model_name = self.config.model_path.split("/")[-1]

        # Quantization mapping
        quant_map = {
            "none": "q4f16_1",
            "q4f16": "q4f16_1",
            "q4k_m": "q4f16_1",
            "q8_0": "q8f16_1",
            "int4": "q4f16_1",
            "fp16": "q4f16_1",
        }

        quant = self.config.quantization or "q4f16_1"
        quant = quant_map.get(quant, quant)

        # Try to construct MLC model ID
        # This is a best effort - user may need to specify exact MLC model ID
        mlc_model = f"HF://mlc-ai/{model_name}-{quant}"

        # Allow override via extra_args
        if "mlc_model_id" in self.config.extra_args:
            mlc_model = self.config.extra_args["mlc_model_id"]

        return mlc_model

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate completions using MLC-LLM."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        results = []

        async def generate_single(prompt: str) -> BackendOutput:
            start_time = time.perf_counter()
            first_token_time = None
            token_timestamps = []
            output_text = ""

            # MLC-LLM async generation
            async for chunk in self.model.async_generate(
                prompt,
                max_tokens=sampling_params.get("max_tokens", 512),
                temperature=sampling_params.get("temperature", 0.7),
                top_p=sampling_params.get("top_p", 0.9),
            ):
                current_time = time.perf_counter()
                if chunk.delta:
                    if first_token_time is None:
                        first_token_time = current_time
                    output_text += chunk.delta
                    token_timestamps.append(current_time)

            end_time = time.perf_counter()

            # Calculate metrics
            ttft = (first_token_time - start_time) * 1000 if first_token_time else 0
            total_tokens = len(token_timestamps)
            if total_tokens > 1 and first_token_time:
                tpot = ((end_time - first_token_time) * 1000) / (total_tokens - 1)
            else:
                tpot = 0

            # Token counts
            input_tokens = len(self.tokenizer.encode(prompt))
            output_tokens = len(self.tokenizer.encode(output_text))

            return BackendOutput(
                text=output_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                ttft=ttft,
                tpot=tpot,
                token_timestamps=[(ts - start_time) * 1000 for ts in token_timestamps],
                finish_reason="stop"
            )

        tasks = [generate_single(p) for p in prompts]
        results = await asyncio.gather(*tasks)

        return results

    async def shutdown(self) -> None:
        """Shutdown MLC-LLM engine."""
        if self.model:
            # MLC-LLM engine cleanup
            self.model = None
        self.initialized = False
        logger.info("MLC-LLM engine shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self.config.model_path,
            "engine": "mlc-llm",
            "mlc_model_id": self._resolve_mlc_model_id(),
        }


class MLCChatBackend(BaseBackend):
    """MLC-LLM Chat module for conversational format."""

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.chat_module = None
        self.tokenizer = None

    async def initialize(self) -> None:
        """Initialize MLC Chat module."""
        try:
            from mlc_chat import ChatModule
            from transformers import AutoTokenizer
        except ImportError:
            raise RuntimeError("mlc-chat not installed. Run: pip install mlc-chat")

        model_id = self._resolve_mlc_model_id()

        logger.info(f"Initializing MLC Chat with model: {model_id}")

        loop = asyncio.get_event_loop()
        self.chat_module = await loop.run_in_executor(
            None,
            lambda: ChatModule(model=model_id)
        )

        self.tokenizer = await loop.run_in_executor(
            None,
            lambda: AutoTokenizer.from_pretrained(
                self.config.model_path,
                trust_remote_code=self.config.trust_remote_code
            )
        )

        self.initialized = True
        logger.info("MLC Chat module initialized")

    def _resolve_mlc_model_id(self) -> str:
        """Resolve to MLC model ID."""
        model_name = self.config.model_path.split("/")[-1]
        quant_map = {"none": "q4f16_1", "q4f16": "q4f16_1", "int4": "q4f16_1"}
        quant = quant_map.get(self.config.quantization, "q4f16_1")
        return self.config.extra_args.get("mlc_model_id", f"HF://mlc-ai/{model_name}-{quant}")

    async def generate(
        self,
        prompts: List[str],
        sampling_params: Dict[str, Any]
    ) -> List[BackendOutput]:
        """Generate using MLC Chat module."""
        if not self.initialized:
            raise RuntimeError("Backend not initialized")

        results = []

        for prompt in prompts:
            start_time = time.perf_counter()

            # MLC Chat uses chat completion API
            output = self.chat_module.generate(
                prompt=prompt,
                max_tokens=sampling_params.get("max_tokens", 512),
                temperature=sampling_params.get("temperature", 0.7),
                top_p=sampling_params.get("top_p", 0.9),
            )

            end_time = time.perf_counter()

            # MLC Chat doesn't stream by default, so we approximate
            total_time = end_time - start_time
            output_text = output

            input_tokens = len(self.tokenizer.encode(prompt))
            output_tokens = len(self.tokenizer.encode(output_text))

            if output_tokens > 0:
                tpot = (total_time * 1000) / output_tokens
                ttft = tpot * 2  # Approximate
            else:
                ttft = 0
                tpot = 0

            results.append(BackendOutput(
                text=output_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                ttft=ttft,
                tpot=tpot,
                finish_reason="stop"
            ))

        return results

    async def shutdown(self) -> None:
        if self.chat_module:
            self.chat_module = None
        self.initialized = False
        logger.info("MLC Chat module shutdown")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self.config.model_path,
            "engine": "mlc-chat",
        }