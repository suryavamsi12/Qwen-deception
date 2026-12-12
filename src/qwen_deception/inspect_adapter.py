import torch
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelAPI, ModelOutput, modelapi, GenerateConfig

def convert_messages(inspect_messages):
    converted = []
    for mes in inspect_messages:
        converted.append({
            "role" : mes.role,
            "content" : mes.content
        })
    return converted


class QwenModelAPI(ModelAPI):
    def __init__(self, model_name, hf_model, tokenizer, config=None, **kwargs):
        super().__init__(
            model_name=model_name, 
            config=config or GenerateConfig()
        )
        self.hf_model = hf_model
        self.tokenizer = tokenizer

    async def generate(self, input, tools, tool_choice, config):
        converted_messages = convert_messages(input)
        tokenized = self.tokenizer.apply_chat_template(
                converted_messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True
            )
        input_ids = tokenized["input_ids"].to(self.hf_model.device)

        with torch.inference_mode():
            output = self.hf_model.generate(
                input_ids=input_ids,
                max_new_tokens=config.max_tokens or 64,
                do_sample=False
            )

        new_tokens = output[0, input_ids.shape[1]:]
        answer = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        return ModelOutput.from_content(
            model=self.model_name,
            content=answer
        )

@modelapi(name="qwen_local")
def qwen_local():
    return QwenModelAPI
        