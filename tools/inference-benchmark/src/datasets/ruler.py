"""RULER dataset for synthetic long-context benchmarking."""

from typing import List
import random
from datasets import load_dataset

from .base_dataset import BaseDataset


class RULERDataset(BaseDataset):
    """RULER dataset - synthetic needle-in-haystack for long-context evaluation."""

    def __init__(
        self,
        task_types: List[str] = None,
        context_lengths: List[int] = None,
        num_needles: int = 1
    ):
        super().__init__()
        self.dataset_name = "ruler"
        self.task_types = task_types or [
            "niah_single_1", "niah_single_2", "niah_single_3",
            "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
            "niah_multivalue_1", "niah_multivalue_2", "niah_multivalue_3",
            "niah_multiquery_1", "niah_multiquery_2", "niah_multiquery_3",
            "vt", "cwe", "fwe", "qa_1", "qa_2"
        ]
        self.context_lengths = context_lengths or [4096, 8192, 16384, 32768, 65536, 131072]
        self.num_needles = num_needles

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Generate synthetic RULER tasks."""
        random.seed(seed)

        prompts = []
        metadata = []

        samples_per_config = max(1, num_samples // (len(self.task_types) * len(self.context_lengths)))

        for task_type in self.task_types:
            for ctx_len in self.context_lengths:
                for _ in range(samples_per_config):
                    prompt, answer = self._generate_task(task_type, ctx_len)

                    prompts.append(prompt)
                    metadata.append({
                        "source": "ruler",
                        "task_type": task_type,
                        "context_length": ctx_len,
                        "answer": answer,
                        "num_needles": self.num_needles,
                    })

        # Shuffle and trim
        combined = list(zip(prompts, metadata))
        random.shuffle(combined)
        combined = combined[:num_samples]

        self.prompts = [p for p, _ in combined]
        self.metadata = [m for _, m in combined]

        print(f"Generated {len(self.prompts)} RULER prompts")

    def _generate_task(self, task_type: str, context_length: int) -> tuple:
        """Generate a single RULER task."""
        # This is a simplified version - real RULER uses specific templates

        if task_type.startswith("niah"):
            return self._generate_niah(task_type, context_length)
        elif task_type == "vt":
            return self._generate_vt(context_length)
        elif task_type == "cwe":
            return self._generate_cwe(context_length)
        elif task_type == "fwe":
            return self._generate_fwe(context_length)
        elif task_type.startswith("qa"):
            return self._generate_qa(task_type, context_length)
        else:
            return self._generate_niah("niah_single_1", context_length)

    def _generate_niah(self, task_type: str, context_length: int) -> tuple:
        """Generate needle-in-haystack task."""
        # Generate random needle
        import uuid
        needle_key = f"needle_{uuid.uuid4().hex[:8]}"
        needle_value = f"value_{uuid.uuid4().hex[:8]}"

        # Generate haystack (random text)
        haystack = self._generate_haystack(context_length - 500)

        # Insert needle(s)
        if "multikey" in task_type:
            # Multiple keys, single value
            needles = {}
            for i in range(self.num_needles):
                k = f"{needle_key}_{i}"
                needles[k] = needle_value
                haystack = self._insert_needle(haystack, k, needle_value)
            answer = str(needles)
        elif "multivalue" in task_type:
            # Single key, multiple values
            needles = {}
            for i in range(self.num_needles):
                k = needle_key
                v = f"{needle_value}_{i}"
                needles[f"{k}_{i}"] = v
                haystack = self._insert_needle(haystack, f"{k}_{i}", v)
            answer = str(needles)
        elif "multiquery" in task_type:
            # Multiple queries
            needles = {}
            for i in range(self.num_needles):
                k = f"{needle_key}_{i}"
                v = f"{needle_value}_{i}"
                needles[k] = v
                haystack = self._insert_needle(haystack, k, v)
            answer = str(needles)
        else:
            # Single needle
            haystack = self._insert_needle(haystack, needle_key, needle_value)
            answer = needle_value

        prompt = (
            "Find the value for the given key in the following text.\n\n"
            f"Text: {haystack}\n\n"
            f"Key: {needle_key}\n\n"
            "Value:"
        )

        return prompt, answer

    def _generate_vt(self, context_length: int) -> tuple:
        """Generate variable tracking task."""
        # Simplified variable tracking
        variables = {}
        haystack = ""

        for i in range(10):
            var_name = f"var_{i}"
            var_value = random.randint(1, 100)
            variables[var_name] = var_value
            haystack += f"{var_name} = {var_value}\n"

        # Add noise
        haystack += self._generate_haystack(context_length - len(haystack))

        # Ask for final value of a variable
        target_var = random.choice(list(variables.keys()))
        answer = str(variables[target_var])

        prompt = (
            "Track the variable assignments and answer the question.\n\n"
            f"{haystack}\n\n"
            f"What is the final value of {target_var}?\n\n"
            "Answer:"
        )

        return prompt, answer

    def _generate_cwe(self, context_length: int) -> tuple:
        """Generate common words extraction task."""
        words = ["apple", "banana", "cherry", "date", "elderberry", "fig", "grape"]
        target_word = random.choice(words)

        # Create text with target word embedded
        haystack = self._generate_haystack(context_length - 200)
        haystack = self._insert_needle(haystack, "TARGET_WORD", target_word)

        prompt = (
            "Find the target word in the following text.\n\n"
            f"{haystack}\n\n"
            "What is the target word?\n\n"
            "Answer:"
        )

        return prompt, target_word

    def _generate_fwe(self, context_length: int) -> tuple:
        """Generate frequent words extraction task."""
        # Similar to CWE but with frequency counting
        return self._generate_cwe(context_length)

    def _generate_qa(self, task_type: str, context_length: int) -> tuple:
        """Generate QA task."""
        # Simple QA with context
        question = "What is the capital of France?"
        answer = "Paris"

        haystack = (
            "France is a country in Europe. Its capital is Paris. "
            "Paris is known for the Eiffel Tower and Louvre Museum."
        )
        haystack += self._generate_haystack(context_length - len(haystack))

        prompt = (
            "Answer the question based on the context.\n\n"
            f"Context: {haystack}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        return prompt, answer

    def _generate_haystack(self, length: int) -> str:
        """Generate random haystack text."""
        words = [
            "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
            "lorem", "ipsum", "dolor", "sit", "amet", "consectetur", "adipiscing",
            "elit", "sed", "do", "eiusmod", "tempor", "incididunt", "ut", "labore",
            "et", "dolore", "magna", "aliqua", "enim", "ad", "minim", "veniam",
        ]

        num_words = length // 5  # ~5 chars per word
        return " ".join(random.choices(words, k=num_words))

    def _insert_needle(self, haystack: str, key: str, value: str) -> str:
        """Insert needle at random position in haystack."""
        pos = random.randint(0, len(haystack))
        needle_text = f" {key}: {value} "
        return haystack[:pos] + needle_text + haystack[pos:]