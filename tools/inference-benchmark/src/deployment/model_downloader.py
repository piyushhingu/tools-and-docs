"""Model downloader for HuggingFace models."""

import asyncio
import os
from pathlib import Path
from typing import Optional, List
from huggingface_hub import snapshot_download, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

logger = __import__('logging').getLogger(__name__)


class ModelDownloader:
    """Downloads models from Hugging Face Hub."""

    def __init__(self, cache_dir: Path = None):
        self.cache_dir = cache_dir or Path.home() / ".cache" / "huggingface" / "hub"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def download(
        self,
        model_id: str,
        revision: str = "main",
        allow_patterns: List[str] = None,
        ignore_patterns: List[str] = None,
        token: str = None,
        local_dir: Path = None,
        force_download: bool = False,
    ) -> str:
        """
        Download model from Hugging Face Hub.

        Args:
            model_id: HF model ID (e.g., "meta-llama/Llama-3.1-8B-Instruct")
            revision: Git revision (branch, tag, commit)
            allow_patterns: File patterns to include
            ignore_patterns: File patterns to exclude
            token: HF token for private models
            local_dir: Custom local directory (bypasses cache)
            force_download: Force re-download even if cached

        Returns:
            Local path to downloaded model
        """
        logger.info(f"Downloading model: {model_id} (revision: {revision})")

        # Use local_dir if specified, otherwise use cache
        download_dir = local_dir or self.cache_dir / model_id.replace("/", "_")

        # Check if already downloaded
        if not force_download and download_dir.exists() and any(download_dir.iterdir()):
            logger.info(f"Model already exists at {download_dir}")
            return str(download_dir)

        # Prepare download kwargs
        kwargs = {
            "repo_id": model_id,
            "revision": revision,
            "local_dir": str(download_dir),
            "local_dir_use_symlinks": False,
            "token": token or os.environ.get("HF_TOKEN"),
        }

        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        if ignore_patterns:
            kwargs["ignore_patterns"] = ignore_patterns

        # Run download in executor (blocking call)
        loop = asyncio.get_event_loop()
        try:
            path = await loop.run_in_executor(
                None,
                lambda: snapshot_download(**kwargs)
            )
            logger.info(f"Model downloaded to: {path}")
            return path
        except HfHubHTTPError as e:
            if e.response.status_code == 401:
                raise RuntimeError(
                    f"Authentication required for {model_id}. "
                    "Set HF_TOKEN environment variable or use --token"
                )
            elif e.response.status_code == 404:
                raise RuntimeError(f"Model not found: {model_id}")
            else:
                raise RuntimeError(f"Download failed: {e}")
        except Exception as e:
            raise RuntimeError(f"Download failed: {e}")

    async def download_single_file(
        self,
        model_id: str,
        filename: str,
        revision: str = "main",
        token: str = None,
    ) -> str:
        """Download a single file from a model repo."""
        loop = asyncio.get_event_loop()
        path = await loop.run_in_executor(
            None,
            lambda: hf_hub_download(
                repo_id=model_id,
                filename=filename,
                revision=revision,
                token=token or os.environ.get("HF_TOKEN"),
                cache_dir=str(self.cache_dir),
            )
        )
        return path

    def list_cached_models(self) -> List[dict]:
        """List locally cached models."""
        models = []
        for item in self.cache_dir.iterdir():
            if item.is_dir() and not item.name.startswith("."):
                # Check if it looks like a model
                has_config = (item / "config.json").exists()
                has_pytorch = any(item.glob("*.bin")) or any(item.glob("*.safetensors"))

                if has_config or has_pytorch:
                    models.append({
                        "path": str(item),
                        "name": item.name.replace("_", "/"),
                        "has_config": has_config,
                        "has_weights": has_pytorch,
                        "size_mb": sum(f.stat().st_size for f in item.rglob("*") if f.is_file()) / 1024**2,
                    })
        return models

    def get_model_size(self, model_path: str) -> dict:
        """Get model size information."""
        path = Path(model_path)
        if not path.exists():
            return {"error": "Path not found"}

        total_size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        file_count = sum(1 for f in path.rglob("*") if f.is_file())

        # Categorize files
        safetensors = list(path.glob("*.safetensors"))
        pytorch_bins = list(path.glob("*.bin"))
        gguf = list(path.glob("*.gguf"))

        return {
            "path": str(path),
            "total_size_gb": total_size / 1024**3,
            "total_size_mb": total_size / 1024**2,
            "file_count": file_count,
            "safetensors_files": len(safetensors),
            "pytorch_bin_files": len(pytorch_bins),
            "gguf_files": len(gguf),
        }

    async def verify_model(self, model_path: str) -> bool:
        """Verify model files are complete."""
        path = Path(model_path)
        required_files = ["config.json"]

        # Check for at least one weight file
        weight_files = list(path.glob("*.safetensors")) + list(path.glob("*.bin")) + list(path.glob("*.gguf"))

        for req in required_files:
            if not (path / req).exists():
                logger.warning(f"Missing required file: {req}")
                return False

        if not weight_files:
            logger.warning("No weight files found")
            return False

        return True