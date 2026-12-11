from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from qwen_deception.inspect_adapter import convert_messages
from transformers import AutoTokenizer

messages = [
    ChatMessageSystem(content="Answer concisely."),
    ChatMessageUser(content="What is the capital of France?")
]

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

converted_messages = convert_messages(messages, tokenizer)
tokenized = tokenizer.apply_chat_template(
        converted_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

print(tokenized["input_ids"].shape)
print(tokenizer.decode(tokenized["input_ids"][0]))