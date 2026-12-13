"""GSM8K dataset for mathematical reasoning benchmarking."""

from typing import List
from datasets import load_dataset

from .base_dataset import BaseDataset


class GSM8KDataset(BaseDataset):
    """GSM8K dataset - 1.3K grade school math problems."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "gsm8k"
        self.split = "test"

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load GSM8K dataset."""
        ds = load_dataset(self.dataset_name, "main", split=self.split)

        prompts = []
        metadata = []

        for item in ds:
            question = item["question"]
            answer = item["answer"]

            # Format for chat models
            chat_prompt = (
                "Solve the following math problem step by step.\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            )

            prompts.append(chat_prompt)
            metadata.append({
                "source": "gsm8k",
                "question": question,
                "answer": answer,
            })

        self.prompts = self._sample_prompts(prompts, min(num_samples, len(prompts)), seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} GSM8K prompts")


class GSM8KCoTDataset(GSM8KDataset):
    """GSM8K with chain-of-thought examples."""

    def __init__(self, num_fewshot: int = 8):
        super().__init__()
        self.num_fewshot = num_fewshot
        self.fewshot_examples = []

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        ds = load_dataset(self.dataset_name, "main", split="train")

        # Select few-shot examples
        import random
        random.seed(seed)
        fewshot_indices = random.sample(range(len(ds)), min(self.num_fewshot, len(ds)))

        for idx in fewshot_indices:
            item = ds[idx]
            self.fewshot_examples.append({
                "question": item["question"],
                "answer": item["answer"]
            })

        # Now load test set
        ds_test = load_dataset(self.dataset_name, "main", split="test")

        prompts = []
        metadata = []

        for item in ds_test:
            question = item["question"]
            answer = item["answer"]

            # Build few-shot prompt
            fewshot_text = ""
            for ex in self.fewshot_examples:
                fewshot_text += (
                    f"Question: {ex['question']}\n"
                    f"Answer: {ex['answer']}\n\n"
                )

            chat_prompt = (
                "Solve the following math problems step by step.\n\n"
                f"{fewshot_text}"
                f"Question: {question}\n\n"
                "Answer:"
            )

            prompts.append(chat_prompt)
            metadata.append({
                "source": "gsm8k_cot",
                "question": question,
                "answer": answer,
                "num_fewshot": self.num_fewshot,
            })

        self.prompts = self._sample_prompts(prompts, min(num_samples, len(prompts)), seed)
        self.metadata = [metadata[i] for i in range(len(self.prompts)) if i < len(metadata)]

        print(f"Loaded {len(self.prompts)} GSM8K CoT prompts ({self.num_fewshot}-shot)")