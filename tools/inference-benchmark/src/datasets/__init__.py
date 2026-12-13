"""Dataset package for inference benchmark."""

from .base_dataset import BaseDataset
from .sharegpt import ShareGPTDataset
from .mt_bench import MTBenchDataset
from .humaneval import HumanEvalDataset
from .gsm8k import GSM8KDataset
from .mmlu import MMLUDataset
from .longbench import LongBenchDataset
from .ruler import RULERDataset

_DATASETS = {
    "sharegpt": ShareGPTDataset,
    "mt-bench": MTBenchDataset,
    "mt_bench": MTBenchDataset,
    "humaneval": HumanEvalDataset,
    "gsm8k": GSM8KDataset,
    "mmlu": MMLUDataset,
    "longbench": LongBenchDataset,
    "ruler": RULERDataset,
}


def get_dataset(name: str) -> BaseDataset:
    """Get dataset instance by name."""
    name_lower = name.lower().replace("-", "_")
    if name_lower not in _DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(_DATASETS.keys())}")
    return _DATASETS[name_lower]()


__all__ = [
    "BaseDataset",
    "get_dataset",
    "ShareGPTDataset",
    "MTBenchDataset",
    "HumanEvalDataset",
    "GSM8KDataset",
    "MMLUDataset",
    "LongBenchDataset",
    "RULERDataset",
]