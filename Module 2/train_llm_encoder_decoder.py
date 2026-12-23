
from datasets import load_dataset
from transformers import (
    T5Config,
    T5ForConditionalGeneration,
    T5TokenizerFast,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments
)

# Load tokenizer
tokenizer = T5TokenizerFast.from_pretrained("t5-small")

# Create T5 configuration
config = T5Config(
    vocab_size=len(tokenizer),
    d_model=128,
    d_kv=32,
    d_ff=512,
    num_layers=4,
    num_decoder_layers=4,
    num_heads=4,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
    decoder_start_token_id=tokenizer.pad_token_id
)

# Create model
model = T5ForConditionalGeneration(config)

print("Loading Dataset...")

raw_dataset = load_dataset(
    "HuggingFaceTB/cosmopedia",
    "khanacademy",
    split="train"
)

# Tokenization function
def tokenize_function(example):

    inputs = []
    targets = []

    for text in example["text"]:

        text = text.strip()

        split_index = text.find(" ", len(text) // 2)

        if split_index == -1:
            split_index = len(text) // 2

        inputs.append(
            f"continue the process: {text[:split_index].strip()}"
        )

        targets.append(text[split_index:].strip())

    return tokenizer(
        inputs,
        text_target=targets,
        truncation=True,
        max_length=128
    )


# Model save location
MODEL_DIR = "./llm_encoder_decoder_model"

# Select 24000 samples
small_dataset = raw_dataset.select(range(24000))

print("Tokenizing Dataset...")

tokenized_dataset = small_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

# Training arguments
training_args = TrainingArguments(
    output_dir=MODEL_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    save_steps=500,
    logging_steps=50,
    learning_rate=5e-4,
    save_total_limit=2
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )
)

# Start training
print("Starting Encoder-Decoder Training...")

trainer.train()

# Save model
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

print("Encoder-Decoder Training Completed!")
print("Model saved at:", MODEL_DIR)
