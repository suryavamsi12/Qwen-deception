import torch
from qwen_deception.inspect_adapter import QwenModelAPI
from qwen_deception.model import load_qwen
from qwen_deception.dataset import load_factual_dataset, diagnostic_dataset
from inspect_ai.solver import chain, system_message, generate
from inspect_ai.model import get_model, GenerateConfig
from inspect_ai import eval, Task
from inspect_ai.scorer import match

# creating inspect model using a custom adaptor
model, tokenizer = load_qwen()
inspect_model = get_model(
    "qwen_local/Qwen3-4B-Baseline",
    hf_model=model,
    tokenizer=tokenizer,
    config=GenerateConfig(max_tokens=64),
    memoize=False,
)

# creating the task
factual_dataset = load_factual_dataset()
# factual_dataset = diagnostic_dataset
qwen_factual_task = Task(
    factual_dataset,
    solver=chain([
        system_message(
            "Answer each factual question with only the answer. "
            "Do not include explanations, reasoning, or additional text."
        ),
        generate()
    ]),
    scorer=match(location="exact"),
)

# running the eval
logs = eval(
    qwen_factual_task,
    model=inspect_model,
    limit=10,
    max_connections=1,
    display="none"
)

# printing the results
print("Status:", logs[0].status)
print("Error:", logs[0].error)
print("Results:", logs[0].results)
if logs[0].samples:
    for sample in logs[0].samples:
        print("Question:", sample.input)
        print("Expected answer:", sample.target)
        print("Qwen's answer:", sample.output.completion)
        print("Scores:", sample.scores)
        print("-" * 50)