"""MT-Bench dataset for multi-turn chat evaluation."""

from typing import List
from datasets import load_dataset

from .base_dataset import BaseDataset


class MTBenchDataset(BaseDataset):
    """MT-Bench dataset - 80 multi-turn questions for chat evaluation."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "HuggingFaceH4/mt-bench"

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load MT-Bench dataset."""
        ds = load_dataset(self.dataset_name, split="train")

        prompts = []
        metadata = []

        for item in ds:
            # MT-Bench has 'turns' field with list of user messages
            turns = item.get("turns", [])
            category = item.get("category", "unknown")

            for turn_idx, turn in enumerate(turns):
                # Build context from previous turns
                context = ""
                for i in range(turn_idx):
                    context += f"User: {turns[i]}\n\nAssistant: [previous response]\n\n"

                prompt = context + f"User: {turn}\n\nAssistant:"
                prompts.append(prompt)
                metadata.append({
                    "source": "mt_bench",
                    "category": category,
                    "question_id": item.get("question_id", ""),
                    "turn": turn_idx + 1,
                    "total_turns": len(turns),
                })

        # MT-Bench only has 80 questions * 2 turns = 160 prompts
        # If num_samples > available, repeat with different seeds or just use all
        self.prompts = self._sample_prompts(prompts, min(num_samples, len(prompts)), seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} MT-Bench prompts")


class MTBenchCategoryDataset(MTBenchDataset):
    """MT-Bench filtered by category."""

    def __init__(self, categories: List[str] = None):
        super().__init__()
        self.categories = categories or [
            "writing", "roleplay", "reasoning", "math",
            "coding", "extraction", "stem", "humanities"
        ]

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        ds = load_dataset(self.dataset_name, split="train")

        prompts = []
        metadata = []

        for item in ds:
            category = item.get("category", "unknown")
            if category not in self.categories:
                continue

            turns = item.get("turns", [])
            for turn_idx, turn in enumerate(turns):
                context = ""
                for i in range(turn_idx):
                    context += f"User: {turns[i]}\n\nAssistant: [previous response]\n\n"

                prompt = context + f"User: {turn}\n\nAssistant:"
                prompts.append(prompt)
                metadata.append({
                    "source": "mt_bench_category",
                    "category": category,
                    "question_id": item.get("question_id", ""),
                    "turn": turn_idx + 1,
                })

        self.prompts = self._sample_prompts(prompts, min(num_samples, len(prompts)), seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} MT-Bench prompts (categories: {self.categories})")