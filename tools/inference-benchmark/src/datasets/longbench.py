"""LongBench dataset for long-context benchmarking."""

from typing import List
from datasets import load_dataset

from .base_dataset import BaseDataset


class LongBenchDataset(BaseDataset):
    """LongBench dataset - 6 tasks for long-context evaluation."""

    def __init__(self, tasks: List[str] = None):
        super().__init__()
        self.dataset_name = "THUDM/LongBench"
        self.tasks = tasks or [
            "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa",
            "2wikimqa", "musique", "gov_report", "qmsum",
            "multi_news", "trec", "triviaqa", "samsum",
            "passage_count", "passage_retrieval_en", "lcc", "repobench-p"
        ]

    async def prepare(
        self,
        num_samples: int,
        max_input_tokens: int = 2048,
        seed: int = 42
    ) -> None:
        """Load LongBench dataset."""
        prompts = []
        metadata = []

        for task in self.tasks:
            try:
                ds = load_dataset(self.dataset_name, task, split="test")
            except:
                continue

            for item in ds:
                # LongBench format: input (context + question), answer
                context = item.get("context", "")
                question = item.get("input", "")
                answer = item.get("answers", [""])[0]

                # Format prompt
                if context:
                    chat_prompt = (
                        "Answer the question based on the provided context.\n\n"
                        f"Context: {context}\n\n"
                        f"Question: {question}\n\n"
                        "Answer:"
                    )
                else:
                    chat_prompt = f"Question: {question}\n\nAnswer:"

                prompts.append(chat_prompt)
                metadata.append({
                    "source": "longbench",
                    "task": task,
                    "question": question,
                    "answer": answer,
                    "context_length": len(context),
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

        print(f"Loaded {len(self.prompts)} LongBench prompts across {len(self.tasks)} tasks")


class LongBenchVDataset(LongBenchDataset):
    """LongBench-v2 dataset with more tasks."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "THUDM/LongBench-v2"
        self.tasks = [
            "single_doc_qa", "multi_doc_qa", "summarization",
            "few_shot", "code_completion", "synthetic"
        ]