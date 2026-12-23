import os

# Disable automatic external kernel loading
os.environ["TRANSFORMERS_USE_KERNELS"] = "0"

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import PeftModel

# Model paths
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./student_advisor_adapter"

# Check GPU
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# Load tokenizer
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load base model
print("Loading Qwen base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.float16,
    use_kernels=False
)

# Load trained LoRA adapter
print("Loading trained adapter...")

model = PeftModel.from_pretrained(
    base_model,
    adapter_path
)

model.eval()

# System prompt
system_prompt = """You are an academic advisor for CSE II Year.
Analyze the target student against the class database.
Return strict valid JSON without markdown or extra text.

Return JSON with these exact keys:
- student_name
- overall_standing
- class_rank
- positives (array)
- negatives (array)
- suggestions_to_improve (array)
"""

# Student data
user_input = """Data:
Target Student: Alice Smith.

Database:
[
    {
        'student_name': 'Alice Smith',
        'grades': [
            {
                'course_name': 'Data Structures',
                'marks_obtained': 88,
                'max_marks': 100
            }
        ]
    },
    {
        'student_name': 'Bob Jones',
        'grades': [
            {
                'course_name': 'Data Structures',
                'marks_obtained': 62,
                'max_marks': 100
            }
        ]
    }
]
"""

# Format using Qwen chat template
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_input}
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to("cuda")

# Generate response
print("Generating student assessment...")

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

# Decode only generated response
new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

assistant_response = tokenizer.decode(
    new_tokens,
    skip_special_tokens=True
)

print("\nAssistant Response:\n")
print(assistant_response)