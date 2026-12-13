"""HumanEval dataset for code generation benchmarking."""

from typing import List
from datasets import load_dataset

from .base_dataset import BaseDataset


class HumanEvalDataset(BaseDataset):
    """HumanEval dataset - 164 code generation problems."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "openai_humaneval"

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load HumanEval dataset."""
        ds = load_dataset(self.dataset_name, split="test")

        prompts = []
        metadata = []

        for item in ds:
            # HumanEval provides function signature + docstring
            prompt = item["prompt"]
            # Add instruction prefix for chat models
            chat_prompt = (
                "Write a Python function to solve the following problem:\n\n"
                f"{prompt}\n\n"
                "Provide only the function implementation."
            )
            prompts.append(chat_prompt)
            metadata.append({
                "source": "humaneval",
                "task_id": item.get("task_id", ""),
                "entry_point": item.get("entry_point", ""),
                "test": item.get("test", ""),
            })

        self.prompts = self._sample_prompts(prompts, min(num_samples, len(prompts)), seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} HumanEval prompts")


class HumanEvalPlusDataset(HumanEvalDataset):
    """HumanEval+ dataset with more test cases."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "evalplus/humanevalplus"