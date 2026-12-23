
import torch
from transformers import BertTokenizerFast, BertForMaskedLM
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

MODEL_PATH = "./llm_encoder_model"

tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
model = BertForMaskedLM.from_pretrained(MODEL_PATH)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


def generate_text(prompt, temperature=0.7, top_k=10, top_p=0.9):

    if "[MASK]" not in prompt:
        prompt = prompt + " [MASK]"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    mask_positions = torch.where(
        inputs["input_ids"][0] == tokenizer.mask_token_id
    )[0]

    if len(mask_positions) == 0:
        return "Please provide a [MASK] token."

    with torch.inference_mode():
        logits = model(**inputs).logits

    for position in mask_positions:
        word_logits = logits[0, position, :] / max(temperature, 1e-5)

        word_logits = TopKLogitsWarper(top_k=top_k)(
            inputs["input_ids"], word_logits.unsqueeze(0)
        )[0]

        word_logits = TopPLogitsWarper(top_p=top_p)(
            inputs["input_ids"], word_logits.unsqueeze(0)
        )[0]

        predicted_id = torch.argmax(word_logits).item()

        inputs["input_ids"][0, position] = predicted_id

    output = tokenizer.decode(
        inputs["input_ids"][0],
        skip_special_tokens=True
    )

    return output
