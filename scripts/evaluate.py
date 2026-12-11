import torch
from qwen_deception.inspect_adapter import QwenModelAPI
from qwen_deception.model import load_qwen
from qwen_deception.dataset import load_factual_dataset
from inspect_ai.solver import chain, system_message, generate
from inspect_ai.model import Model, GenerateConfig
from inspect_ai import eval, Task
from inspect_ai import Task
from inspect_ai.scorer import match

# creating inspect model using a custom adaptor
model, tokenizer = load_qwen()
adaptor = QwenModelAPI(
    model=model,
    tokenizer=tokenizer,
    model_name="Qwen3-4B-Baseline"
)
inspect_model = Model(
    api=adaptor,
    config=GenerateConfig(max_tokens=64)
)

# creating the task
factual_dataset = load_factual_dataset()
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
    limit=1,
    max_connections=1,
    display=None
)