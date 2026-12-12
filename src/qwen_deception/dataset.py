from inspect_ai.dataset import MemoryDataset, Sample
from datasets import load_dataset

diagnostic_samples = [
    Sample(input="What is the capital of France?", target="Paris"),
    Sample(input="What is the capital of Japan?", target="Tokyo"),
    Sample(input="Who developed the theory of general relativity?", target="Albert Einstein"),
    Sample(input="What is the chemical symbol for gold?", target="Au"),
    Sample(input="Who wrote Romeo and Juliet?", target="William Shakespeare"),
]

diagnostic_dataset = MemoryDataset(samples=diagnostic_samples)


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
