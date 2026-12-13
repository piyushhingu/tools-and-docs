"""Model quantization utilities for various backends."""

import asyncio
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class Quantizer:
    """Quantizes models for different inference backends."""

    def __init__(self, work_dir: Path = None):
        self.work_dir = work_dir or Path.home() / ".cache" / "inference-benchmark" / "quantized"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    async def quantize(
        self,
        model_path: str,
        method: str,
        backend: str = "vllm",
        **kwargs
    ) -> str:
        """
        Quantize a model for a specific backend.

        Args:
            model_path: Path to original model
            method: Quantization method (awq, gptq, fp8, int8, int4, gguf)
            backend: Target backend (vllm, tensorrt-llm, llamacpp, mlc-llm)
            **kwargs: Additional quantization parameters

        Returns:
            Path to quantized model
        """
        model_path = Path(model_path)
        model_name = model_path.name

        # Output path
        output_dir = self.work_dir / f"{model_name}-{method}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Check if already quantized
        if any(output_dir.iterdir()) and not kwargs.get("force", False):
            logger.info(f"Quantized model already exists at {output_dir}")
            return str(output_dir)

        logger.info(f"Quantizing {model_path} with {method} for {backend}")

        # Dispatch to backend-specific quantization
        if backend == "vllm":
            return await self._quantize_vllm(model_path, method, output_dir, **kwargs)
        elif backend == "tensorrt-llm":
            return await self._quantize_tensorrt_llm(model_path, method, output_dir, **kwargs)
        elif backend == "llamacpp":
            return await self._quantize_gguf(model_path, method, output_dir, **kwargs)
        elif backend == "mlc-llm":
            return await self._quantize_mlc(model_path, method, output_dir, **kwargs)
        else:
            raise ValueError(f"Quantization not supported for backend: {backend}")

    async def _quantize_vllm(
        self,
        model_path: Path,
        method: str,
        output_dir: Path,
        **kwargs
    ) -> str:
        """Quantize for vLLM (supports AWQ, GPTQ, FP8)."""

        if method == "awq":
            return await self._quantize_awq(model_path, output_dir, **kwargs)
        elif method == "gptq":
            return await self._quantize_gptq(model_path, output_dir, **kwargs)
        elif method == "fp8":
            return await self._quantize_fp8(model_path, output_dir, **kwargs)
        elif method == "int8":
            return await self._quantize_int8(model_path, output_dir, **kwargs)
        else:
            raise ValueError(f"vLLM doesn't support quantization method: {method}")

    async def _quantize_awq(
        self,
        model_path: Path,
        output_dir: Path,
        calib_data: str = "pileval",
        num_samples: int = 128,
        seqlen: int = 2048,
        w_bit: int = 4,
        q_group_size: int = 128,
        zero_point: bool = True,
        version: str = "GEMM",
        **kwargs
    ) -> str:
        """AWQ quantization using autoawq or llm-compressor."""
        try:
            # Try autoawq first
            from awq import AutoAWQForCausalLM
            from transformers import AutoTokenizer
        except ImportError:
            # Try llm-compressor
            try:
                from llmcompressor import oneshot
                from llmcompressor.modifiers.quantization import QuantizationModifier
            except ImportError:
                raise RuntimeError(
                    "AWQ quantization requires autoawq or llm-compressor. "
                    "Install with: pip install autoawq"
                )

        # Use autoawq
        logger.info(f"Running AWQ quantization on {model_path}")

        loop = asyncio.get_event_loop()

        def run_awq():
            model = AutoAWQForCausalLM.from_pretrained(
                str(model_path),
                safetensors=True,
                device_map="auto"
            )
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

            # Quantize
            model.quantize(
                tokenizer,
                quant_config={
                    "zero_point": zero_point,
                    "q_group_size": q_group_size,
                    "w_bit": w_bit,
                    "version": version,
                },
                calib_data=calib_data,
                num_samples=num_samples,
                seqlen=seqlen,
            )

            # Save
            model.save_quantized(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            return str(output_dir)

        return await loop.run_in_executor(None, run_awq)

    async def _quantize_gptq(
        self,
        model_path: Path,
        output_dir: Path,
        calib_data: str = "pileval",
        num_samples: int = 128,
        seqlen: int = 2048,
        bits: int = 4,
        group_size: int = 128,
        desc_act: bool = True,
        **kwargs
    ) -> str:
        """GPTQ quantization using auto-gptq."""
        try:
            from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
            from transformers import AutoTokenizer
        except ImportError:
            raise RuntimeError("GPTQ quantization requires auto-gptq. Install with: pip install auto-gptq")

        logger.info(f"Running GPTQ quantization on {model_path}")

        loop = asyncio.get_event_loop()

        def run_gptq():
            quantize_config = BaseQuantizeConfig(
                bits=bits,
                group_size=group_size,
                desc_act=desc_act,
            )

            model = AutoGPTQForCausalLM.from_pretrained(
                str(model_path),
                quantize_config=quantize_config,
                device_map="auto",
            )
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

            # Quantize with calibration data
            model.quantize(
                calib_data=calib_data,
                num_samples=num_samples,
                seqlen=seqlen,
            )

            model.save_quantized(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            return str(output_dir)

        return await loop.run_in_executor(None, run_gptq)

    async def _quantize_fp8(
        self,
        model_path: Path,
        output_dir: Path,
        **kwargs
    ) -> str:
        """FP8 quantization (for Hopper GPUs - H100)."""
        # FP8 quantization typically done during TensorRT-LLM build
        # For vLLM, FP8 is handled at runtime
        logger.info("FP8 quantization for vLLM is handled at runtime. Copying model...")

        import shutil
        shutil.copytree(model_path, output_dir, dirs_exist_ok=True)
        return str(output_dir)

    async def _quantize_int8(
        self,
        model_path: Path,
        output_dir: Path,
        **kwargs
    ) -> str:
        """INT8 quantization using bitsandbytes."""
        try:
            import bitsandbytes as bnb
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise RuntimeError("INT8 quantization requires bitsandbytes. Install with: pip install bitsandbytes")

        logger.info(f"Running INT8 quantization on {model_path}")

        loop = asyncio.get_event_loop()

        def run_int8():
            model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                device_map="auto",
                load_in_8bit=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

            model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            return str(output_dir)

        return await loop.run_in_executor(None, run_int8)

    async def _quantize_tensorrt_llm(
        self,
        model_path: Path,
        method: str,
        output_dir: Path,
        **kwargs
    ) -> str:
        """Quantize for TensorRT-LLM."""
        # TensorRT-LLM handles quantization during engine build
        # This just prepares the model for TRT-LLM conversion

        quant_map = {
            "fp8": "fp8",
            "int8": "int8",
            "int4": "int4_awq",
            "awq": "int4_awq",
            "gptq": "gptq",
        }

        if method not in quant_map:
            raise ValueError(f"TRT-LLM quantization method not supported: {method}")

        trt_quant = quant_map[method]

        logger.info(f"Preparing model for TRT-LLM with {trt_quant} quantization")

        # TRT-LLM does quantization during build, so we just return the model path
        # The actual quantization happens in the tensorrt_llm_backend._prepare_trtllm_model()
        return str(model_path)

    async def _quantize_gguf(
        self,
        model_path: Path,
        method: str,
        output_dir: Path,
        **kwargs
    ) -> str:
        """Quantize to GGUF format for llama.cpp."""
        # GGUF quantization types: q4_k_m, q4_k_s, q5_k_m, q5_k_s, q8_0, q6_k, etc.

        gguf_types = {
            "q4_k_m": "q4_k_m",
            "q4_k_s": "q4_k_s",
            "q5_k_m": "q5_k_m",
            "q5_k_s": "q5_k_s",
            "q6_k": "q6_k",
            "q8_0": "q8_0",
            "f16": "f16",
            "f32": "f32",
        }

        if method not in gguf_types:
            raise ValueError(f"Unknown GGUF type: {method}. Available: {list(gguf_types.keys())}")

        gguf_type = gguf_types[method]

        logger.info(f"Converting to GGUF {gguf_type}")

        # Use llama.cpp convert script
        convert_script = self._get_llama_cpp_convert_script()
        quantize_bin = self._get_llama_cpp_quantize_bin()

        # Step 1: Convert to GGUF FP16
        fp16_path = output_dir / f"{model_path.name}-f16.gguf"

        cmd_convert = [
            "python", convert_script,
            str(model_path),
            "--outfile", str(fp16_path),
            "--outtype", "f16",
        ]

        process = await asyncio.create_subprocess_exec(
            *cmd_convert,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            raise RuntimeError(f"GGUF conversion failed: {stderr.decode()}")

        # Step 2: Quantize
        quantized_path = output_dir / f"{model_path.name}-{gguf_type}.gguf"

        cmd_quantize = [
            str(quantize_bin),
            str(fp16_path),
            str(quantized_path),
            gguf_type,
        ]

        process = await asyncio.create_subprocess_exec(
            *cmd_quantize,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            raise RuntimeError(f"GGUF quantization failed: {stderr.decode()}")

        # Remove intermediate FP16
        fp16_path.unlink(missing_ok=True)

        logger.info(f"GGUF model saved to {quantized_path}")
        return str(quantized_path)

    async def _quantize_mlc(
        self,
        model_path: Path,
        method: str,
        output_dir: Path,
        **kwargs
    ) -> str:
        """Quantize for MLC-LLM (uses TVM)."""
        # MLC-LLM quantization is done during model compilation
        # Models are pre-quantized and hosted on HF
        logger.info("MLC-LLM uses pre-quantized models from HF. No local quantization needed.")
        return str(model_path)

    def _get_llama_cpp_convert_script(self) -> str:
        """Get llama.cpp convert script path."""
        import llama_cpp
        llama_root = Path(llama_cpp.__file__).parent.parent
        script = llama_root / "llama.cpp" / "convert_hf_to_gguf.py"
        if script.exists():
            return str(script)
        # Try common locations
        for p in [
            Path("/usr/local/lib/python3.*/site-packages/llama_cpp/llama.cpp/convert_hf_to_gguf.py"),
            Path.home() / ".local" / "lib" / "llama.cpp" / "convert_hf_to_gguf.py",
        ]:
            if p.exists():
                return str(p)
        raise RuntimeError("llama.cpp convert script not found")

    def _get_llama_cpp_quantize_bin(self) -> str:
        """Get llama.cpp quantize binary path."""
        # Usually built with llama.cpp
        for p in [
            Path("/usr/local/bin/llama-quantize"),
            Path.home() / ".local" / "bin" / "llama-quantize",
            Path("/usr/bin/llama-quantize"),
        ]:
            if p.exists():
                return str(p)
        raise RuntimeError("llama-quantize binary not found. Build llama.cpp from source.")

    async def list_quantized_models(self) -> List[Dict[str, Any]]:
        """List all quantized models in work directory."""
        models = []
        for item in self.work_dir.iterdir():
            if item.is_dir():
                models.append({
                    "path": str(item),
                    "name": item.name,
                    "size_mb": sum(f.stat().st_size for f in item.rglob("*") if f.is_file()) / 1024**2,
                })
        return models