"""ShareGPT dataset for conversation benchmarking."""

from typing import List
from datasets import load_dataset
import datasets as hf_datasets

from .base_dataset import BaseDataset


class ShareGPTDataset(BaseDataset):
    """ShareGPT dataset - multi-turn conversations for chat benchmarking."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "anon8231489123/ShareGPT_Vicuna_unfiltered"

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load and prepare ShareGPT dataset."""
        # Load dataset
        ds = load_dataset(self.dataset_name, split="train")

        prompts = []
        metadata = []

        for item in ds:
            conversations = item.get("conversations", [])
            if not conversations:
                continue

            # Extract user messages as prompts
            for i, conv in enumerate(conversations):
                if conv.get("from") == "human":
                    # Build context from previous turns
                    context = ""
                    for j in range(i):
                        prev = conversations[j]
                        role = "User" if prev.get("from") == "human" else "Assistant"
                        context += f"{role}: {prev.get('value', '')}\n\n"

                    prompt = context + f"User: {conv.get('value', '')}\n\nAssistant:"
                    prompts.append(prompt)
                    metadata.append({
                        "source": "sharegpt",
                        "conversation_id": item.get("id", ""),
                        "turn": i // 2,
                    })

        # Sample
        self.prompts = self._sample_prompts(prompts, num_samples, seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} ShareGPT prompts")


class ShareGPTFilteredDataset(ShareGPTDataset):
    """Filtered ShareGPT with length constraints."""

    def __init__(self, min_turns: int = 2, max_turns: int = 10):
        super().__init__()
        self.min_turns = min_turns
        self.max_turns = max_turns

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load filtered ShareGPT."""
        ds = load_dataset(self.dataset_name, split="train")

        prompts = []
        metadata = []

        for item in ds:
            conversations = item.get("conversations", [])
            human_turns = [c for c in conversations if c.get("from") == "human"]

            if len(human_turns) < self.min_turns or len(human_turns) > self.max_turns:
                continue

            # Use the last human turn as prompt with full context
            context = ""
            for conv in conversations[:-1]:
                role = "User" if conv.get("from") == "human" else "Assistant"
                context += f"{role}: {conv.get('value', '')}\n\n"

            last_human = conversations[-1]
            if last_human.get("from") == "human":
                prompt = context + f"User: {last_human.get('value', '')}\n\nAssistant:"
                prompts.append(prompt)
                metadata.append({
                    "source": "sharegpt_filtered",
                    "conversation_id": item.get("id", ""),
                    "num_turns": len(human_turns),
                })

        self.prompts = self._sample_prompts(prompts, num_samples, seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} filtered ShareGPT prompts")