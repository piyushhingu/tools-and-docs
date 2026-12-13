"""Base dataset class for benchmark datasets."""

from abc import ABC, abstractmethod
from typing import List, Optional
import random

# Import from the installed datasets package, avoiding local package shadowing
import datasets as hf_datasets


class BaseDataset(ABC):
    """Abstract base class for benchmark datasets."""

    def __init__(self):
        self.prompts: List[str] = []
        self.metadata: List[dict] = []

    @abstractmethod
    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Prepare the dataset with specified number of samples."""
        pass

    def get_prompts(self) -> List[str]:
        """Get the prepared prompts."""
        return self.prompts

    def get_metadata(self, index: int) -> dict:
        """Get metadata for a specific prompt."""
        if 0 <= index < len(self.metadata):
            return self.metadata[index]
        return {}

    def __len__(self) -> int:
        return len(self.prompts)

    def _truncate_prompt(self, prompt: str, max_tokens: int, tokenizer=None) -> str:
        """Truncate prompt to max tokens."""
        if tokenizer:
            tokens = tokenizer.encode(prompt)
            if len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]
                return tokenizer.decode(tokens)
        else:
            # Rough approximation: 1 token ≈ 4 characters
            max_chars = max_tokens * 4
            if len(prompt) > max_chars:
                prompt = prompt[:max_chars]
        return prompt

    def _sample_prompts(self, all_prompts: List[str], num_samples: int, seed: int) -> List[str]:
        """Randomly sample prompts."""
        random.seed(seed)
        if len(all_prompts) <= num_samples:
            return all_prompts
        return random.sample(all_prompts, num_samples)