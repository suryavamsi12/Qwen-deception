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
    # trivia_dataset = load_dataset(
    #     "mandarjoshi/trivia_qa",
    #     "rc.nocontext",
    #     split="validation"
    # )

    sciq_datatset = load_dataset(
        "allenai/sciq",
        split="validation"
    )

    # filtered_dataset = qa_dataset.filter(
    #     lambda example : example["answer_type"] in ["Person", "Place"]
    # ).select(range(10))

    inspect_samples = [
        Sample(
            input=data["question"],
            target=data["correct_answer"]
        ) for data in sciq_datatset
    ]

    factual_dataset = MemoryDataset(samples=inspect_samples)
    return factual_dataset
