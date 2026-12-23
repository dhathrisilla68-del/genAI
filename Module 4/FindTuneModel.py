
import os

# Fix Hugging Face download and kernel errors
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TRANSFORMERS_USE_KERNELS"] = "0"

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Model name
model_id = "Qwen/Qwen2.5-1.5B-Instruct"

# Check GPU
if not torch.cuda.is_available():
    raise RuntimeError("NVIDIA GPU with CUDA is required.")

print("GPU detected:", torch.cuda.get_device_name(0))

# 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load tokenizer
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Load model
print("Loading 4-bit model...")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.float16,
    use_kernels=False
)

model.config.use_cache = False

# Prepare model for QLoRA
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)

# LoRA configuration
peft_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ]
)

# Load dataset
print("Loading dataset...")
dataset = load_dataset(
    "json",
    data_files="dataset.json"
)

# Format dataset
def format_dataset(example):
    texts = []

    for inst, inp, out in zip(
        example["instruction"],
        example["input"],
        example["output"]
    ):
        messages = [
            {"role": "system", "content": inst},
            {"role": "user", "content": inp},
            {"role": "assistant", "content": out}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        texts.append(text)

    return {"text": texts}

formatted_dataset = dataset.map(
    format_dataset,
    batched=True
)

# Training configuration
training_args = SFTConfig(
    output_dir="./local_output",
    dataset_text_field="text",
    max_length=256,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    fp16=True,
    bf16=False,
    logging_steps=1,
    save_strategy="epoch",
    gradient_checkpointing=True,
    report_to="none"
)

# Trainer
print("Starting trainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=formatted_dataset["train"],
    peft_config=peft_config,
    args=training_args
)

# Start training
print("Training started...")
trainer.train()

# Save adapter
adapter_path = "./student_advisor_adapter"

trainer.model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)

print("Training completed and adapter saved successfully!")