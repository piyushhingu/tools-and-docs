"""MMLU dataset for knowledge benchmarking."""

from typing import List
from datasets import load_dataset

from .base_dataset import BaseDataset


class MMLUDataset(BaseDataset):
    """MMLU dataset - 14K multiple choice questions across 57 subjects."""

    def __init__(self, subjects: List[str] = None):
        super().__init__()
        self.dataset_name = "cais/mmlu"
        self.subjects = subjects or [
            "abstract_algebra", "anatomy", "astronomy", "business_ethics",
            "clinical_knowledge", "college_biology", "college_chemistry",
            "college_computer_science", "college_mathematics", "college_medicine",
            "college_physics", "computer_security", "conceptual_physics",
            "econometrics", "electrical_engineering", "elementary_mathematics",
            "formal_logic", "global_facts", "high_school_biology",
            "high_school_chemistry", "high_school_computer_science",
            "high_school_european_history", "high_school_geography",
            "high_school_government_and_politics", "high_school_macroeconomics",
            "high_school_mathematics", "high_school_microeconomics",
            "high_school_physics", "high_school_psychology",
            "high_school_statistics", "high_school_us_history",
            "high_school_world_history", "human_aging", "human_sexuality",
            "international_law", "jurisprudence", "logical_fallacies",
            "machine_learning", "management", "marketing", "medical_genetics",
            "miscellaneous", "moral_disputes", "moral_scenarios",
            "nutrition", "philosophy", "prehistory", "professional_accounting",
            "professional_law", "professional_medicine", "professional_psychology",
            "public_relations", "security_studies", "sociology", "us_foreign_policy",
            "virology", "world_religions"
        ]

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load MMLU dataset."""
        prompts = []
        metadata = []

        # Load each subject
        for subject in self.subjects:
            try:
                ds = load_dataset(self.dataset_name, subject, split="test")
            except:
                # Some subjects might not exist
                continue

            for item in ds:
                question = item["question"]
                choices = item["choices"]
                answer = item["answer"]  # 0, 1, 2, or 3

                # Format as multiple choice
                choice_text = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

                chat_prompt = (
                    "Answer the following multiple choice question.\n\n"
                    f"{question}\n\n"
                    f"{choice_text}\n\n"
                    "Answer:"
                )

                prompts.append(chat_prompt)
                metadata.append({
                    "source": "mmlu",
                    "subject": subject,
                    "question": question,
                    "choices": choices,
                    "answer": answer,
                    "answer_letter": chr(65 + answer),
                })

        import random
        random.seed(seed)
        if len(prompts) > num_samples:
            indices = random.sample(range(len(prompts)), num_samples)
            self.prompts = [prompts[i] for i in indices]
            self.metadata = [metadata[i] for i in indices]
        else:
            self.prompts = prompts
            self.metadata = metadata

        print(f"Loaded {len(self.prompts)} MMLU prompts across {len(self.subjects)} subjects")


class MMLUProDataset(MMLUDataset):
    """MMLU-Pro dataset - more difficult version."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "TIGER-Lab/MMLU-Pro"
        # MMLU-Pro has different subjects
        self.subjects = [
            "biology", "business", "chemistry", "computer_science",
            "economics", "engineering", "health", "history", "law",
            "math", "philosophy", "physics", "psychology", "other"
        ]