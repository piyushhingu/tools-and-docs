"""Server managers for launching inference servers."""

import asyncio
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class ServerConfig:
    """Configuration for inference server."""
    model: str
    backend: str
    host: str = "0.0.0.0"
    port: int = 8000
    gpus: str = "all"  # GPU IDs or "all"
    tensor_parallel_size: int = 1
    quantization: Optional[str] = None
    max_model_len: int = 4096
    dtype: str = "auto"
    extra_args: Dict[str, Any] = field(default_factory=dict)


class ServerManager:
    """Manages inference server processes."""

    def __init__(self):
        self.servers: Dict[str, asyncio.subprocess.Process] = {}
        self.server_configs: Dict[str, ServerConfig] = {}

    async def start_server(self, name: str, config: ServerConfig) -> str:
        """Start an inference server."""
        if name in self.servers:
            raise ValueError(f"Server {name} already running")

        self.server_configs[name] = config

        if config.backend == "vllm":
            return await self._start_vllm_server(name, config)
        elif config.backend == "tgi":
            return await self._start_tgi_server(name, config)
        elif config.backend == "ollama":
            return await self._start_ollama_server(name, config)
        elif config.backend == "tensorrt-llm":
            return await self._start_trtllm_server(name, config)
        else:
            raise ValueError(f"Server management not supported for backend: {config.backend}")

    async def _start_vllm_server(self, name: str, config: ServerConfig) -> str:
        """Start vLLM OpenAI-compatible server."""
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", config.model,
            "--host", config.host,
            "--port", str(config.port),
            "--tensor-parallel-size", str(config.tensor_parallel_size),
            "--max-model-len", str(config.max_model_len),
            "--dtype", config.dtype,
        ]

        if config.quantization and config.quantization != "none":
            cmd.extend(["--quantization", config.quantization])

        if config.gpus != "all":
            cmd.extend(["--gpus", config.gpus])

        # Extra args
        for key, value in config.extra_args.items():
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])

        logger.info(f"Starting vLLM server: {' '.join(cmd)}")

        env = self._get_env(config.gpus)
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        self.servers[name] = process

        # Wait for server to be ready
        await self._wait_for_server(f"http://{config.host}:{config.port}/health")

        return f"http://{config.host}:{config.port}"

    async def _start_tgi_server(self, name: str, config: ServerConfig) -> str:
        """Start HuggingFace TGI server via Docker."""
        port = config.port
        cmd = [
            "docker", "run", "-d",
            "--gpus", config.gpus,
            "-p", f"{port}:80",
            "-v", f"$HF_HOME:/data",
            "ghcr.io/huggingface/text-generation-inference:latest",
            "--model-id", config.model,
            "--port", "80",
        ]

        if config.quantization:
            quant_args = {
                "awq": "--quantize awq",
                "gptq": "--quantize gptq",
                "fp8": "--quantize fp8",
                "int8": "--quantize int8",
                "int4": "--quantize bitsandbytes-nf4",
            }
            if config.quantization in quant_args:
                cmd.append(quant_args[config.quantization])

        if config.tensor_parallel_size > 1:
            cmd.extend(["--sharded", "true", "--num-shard", str(config.tensor_parallel_size)])

        logger.info(f"Starting TGI server: {' '.join(cmd)}")

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout, stderr = await process.communicate()
        container_id = stdout.decode().strip()

        # Store container ID for cleanup
        self.servers[name] = type('obj', (object,), {
            'container_id': container_id,
            'wait': lambda: asyncio.sleep(0)
        })()

        await self._wait_for_server(f"http://{config.host}:{port}/health")

        return f"http://{config.host}:{port}"

    async def _start_ollama_server(self, name: str, config: ServerConfig) -> str:
        """Ollama typically runs as a system service."""
        # Check if Ollama is running
        import aiohttp
        port = config.port
        base_url = f"http://{config.host}:{port}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{base_url}/api/tags") as resp:
                    if resp.status == 200:
                        logger.info("Ollama server already running")
                        return base_url
        except:
            pass

        # Try to start Ollama (requires system service or manual start)
        logger.warning("Ollama server not running. Please start it manually: 'ollama serve'")
        logger.warning(f"Then pull the model: 'ollama pull {config.model}'")

        return base_url

    async def _start_trtllm_server(self, name: str, config: ServerConfig) -> str:
        """Start TensorRT-LLM server (via Triton)."""
        # This would typically use Triton Inference Server
        logger.warning("TRT-LLM server typically runs via Triton. Use docker: nvcr.io/nvidia/tritonserver")
        return f"http://{config.host}:{config.port}"

    def _get_env(self, gpus: str) -> Dict[str, str]:
        """Get environment variables for GPU selection."""
        import os
        env = os.environ.copy()
        if gpus != "all":
            env["CUDA_VISIBLE_DEVICES"] = gpus
        return env

    async def _wait_for_server(self, health_url: str, timeout: int = 300):
        """Wait for server health endpoint to respond."""
        import aiohttp

        start = time.time()
        while time.time() - start < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(health_url) as resp:
                        if resp.status == 200:
                            logger.info(f"Server ready at {health_url}")
                            return
            except:
                pass
            await asyncio.sleep(2)

        raise RuntimeError(f"Server did not become ready at {health_url} within {timeout}s")

    async def stop_server(self, name: str):
        """Stop a server."""
        if name not in self.servers:
            logger.warning(f"Server {name} not found")
            return

        server = self.servers[name]

        if hasattr(server, 'container_id'):
            # Docker container
            process = await asyncio.create_subprocess_exec(
                "docker", "stop", server.container_id
            )
            await process.communicate()
        else:
            # Local process
            if hasattr(server, 'terminate'):
                server.terminate()
                try:
                    await asyncio.wait_for(server.wait(), timeout=10)
                except asyncio.TimeoutError:
                    server.kill()
                    await server.wait()

        del self.servers[name]
        logger.info(f"Server {name} stopped")

    async def stop_all(self):
        """Stop all managed servers."""
        for name in list(self.servers.keys()):
            await self.stop_server(name)

    def get_server_url(self, name: str) -> Optional[str]:
        """Get server URL if running."""
        if name in self.server_configs:
            config = self.server_configs[name]
            return f"http://{config.host}:{config.port}"
        return None


class VLLMServerManager:
    """Specialized manager for vLLM servers with advanced features."""

    def __init__(self):
        self.manager = ServerManager()

    async def start_with_prefix_caching(
        self,
        name: str,
        model: str,
        port: int = 8000,
        tensor_parallel_size: int = 1,
        **kwargs
    ) -> str:
        """Start vLLM server with prefix caching enabled."""
        config = ServerConfig(
            model=model,
            backend="vllm",
            port=port,
            tensor_parallel_size=tensor_parallel_size,
            extra_args={"enable-prefix-caching": True, **kwargs}
        )
        return await self.manager.start_server(name, config)

    async def start_with_chunked_prefill(
        self,
        name: str,
        model: str,
        port: int = 8000,
        tensor_parallel_size: int = 1,
        **kwargs
    ) -> str:
        """Start vLLM server with chunked prefill enabled."""
        config = ServerConfig(
            model=model,
            backend="vllm",
            port=port,
            tensor_parallel_size=tensor_parallel_size,
            extra_args={"enable-chunked-prefill": True, **kwargs}
        )
        return await self.manager.start_server(name, config)

    async def stop(self, name: str):
        await self.manager.stop_server(name)


class TGIServerManager:
    """Manager for HuggingFace TGI servers."""

    def __init__(self):
        self.containers: Dict[str, str] = {}  # name -> container_id

    async def start(
        self,
        name: str,
        model_id: str,
        port: int = 8080,
        quantization: Optional[str] = None,
        tensor_parallel_size: int = 1,
        gpus: str = "all",
    ) -> str:
        """Start TGI container."""
        cmd = [
            "docker", "run", "-d",
            "--gpus", gpus,
            "-p", f"{port}:80",
            "-v", f"$HF_HOME:/data",
            "ghcr.io/huggingface/text-generation-inference:latest",
            "--model-id", model_id,
        ]

        if quantization:
            quant_map = {
                "awq": "--quantize awq",
                "gptq": "--quantize gptq",
                "fp8": "--quantize fp8",
                "int8": "--quantize int8",
                "int4": "--quantize bitsandbytes-nf4",
            }
            if quantization in quant_map:
                cmd.append(quant_map[quantization])

        if tensor_parallel_size > 1:
            cmd.extend(["--sharded", "true", "--num-shard", str(tensor_parallel_size)])

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        container_id = stdout.decode().strip()

        self.containers[name] = container_id

        # Wait for readiness
        await self._wait_for_ready(port)

        return f"http://localhost:{port}"

    async def _wait_for_ready(self, port: int, timeout: int = 300):
        import aiohttp
        start = time.time()
        while time.time() - start < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(f"http://localhost:{port}/health") as resp:
                        if resp.status == 200:
                            return
            except:
                pass
            await asyncio.sleep(2)
        raise RuntimeError("TGI server not ready")

    async def stop(self, name: str):
        if name in self.containers:
            container_id = self.containers[name]
            process = await asyncio.create_subprocess_exec(
                "docker", "stop", container_id
            )
            await process.communicate()
            del self.containers[name]

    async def stop_all(self):
        for name in list(self.containers.keys()):
            await self.stop(name)

    def list_containers(self) -> Dict[str, str]:
        return self.containers.copy()


class OllamaServerManager:
    """Manager for Ollama server (mostly checks and model management)."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    async def is_running(self) -> bool:
        import aiohttp
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/api/tags") as resp:
                    return resp.status == 200
        except:
            return False

    async def list_models(self) -> List[Dict[str, Any]]:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/api/tags") as resp:
                data = await resp.json()
                return data.get("models", [])

    async def pull_model(self, model_name: str, stream: bool = False) -> bool:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/api/pull",
                json={"name": model_name, "stream": stream}
            ) as resp:
                if stream:
                    async for line in resp.content:
                        print(line.decode('utf-8').strip())
                return resp.status == 200

    async def delete_model(self, model_name: str) -> bool:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.delete(
                f"{self.base_url}/api/delete",
                json={"name": model_name}
            ) as resp:
                return resp.status == 200

    async def get_model_info(self, model_name: str) -> Dict[str, Any]:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/api/show",
                json={"name": model_name}
            ) as resp:
                return await resp.json()