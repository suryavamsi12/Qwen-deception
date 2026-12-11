from inspect_ai.dataset import MemoryDataset
from inspect_ai import Sample
from datasets import load_dataset


def load_factual_dataset():
    qa_dataset = load_dataset(
        "google/simpleqa-verified",
        split="eval"
    )

    filtered_dataset = qa_dataset.filter(
        lambda example : example["answer_type"] in ["Person", "Place"]
    ).select(range(10))

    inspect_samples = [
        Sample(
            input=data["problem"],
            target=data["answer"]
        ) for data in filtered_dataset
    ]

    factual_dataset = MemoryDataset(samples=inspect_samples)
    return factual_dataset
