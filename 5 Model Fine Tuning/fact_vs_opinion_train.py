#!/usr/bin/env python3
"""
Fact vs Opinion Classification Training Script
Uses Google Gemma-2-2b model with LoRA fine-tuning
"""

# ==========================================
# 0. DEPENDENCIES
# ==========================================
import os
from datetime import datetime
from pathlib import Path
import torch
import json
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from huggingface_hub import login

HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    login(token=HF_TOKEN)

# ==========================================
# 1. CONFIGURATION & MODEL LOADING
# ==========================================
MODEL_ID = "google/gemma-2-2b"
# token = userdata.get('G2b')  # For Colab; update as needed for local use

RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S")
RUN_OUTPUT_DIR = Path("results_classification") / RUN_ID
ADAPTER_OUTPUT_DIR = Path("gemma-classification-adapter") / RUN_ID
TRAINING_LOG_PATH = RUN_OUTPUT_DIR / "classification_training_log.jsonl"

LABEL_MAP = {
    0: "FACT",
    1: "OPINION",
}


def label_to_text(label):
    if isinstance(label, str):
        normalized = label.strip().upper()
        if normalized in {"FACT", "OPINION"}:
            return normalized

    try:
        return LABEL_MAP[int(label)]
    except (ValueError, TypeError, KeyError):
        raise ValueError(f"Unsupported label value: {label!r}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Clear cache to maximize available VRAM
torch.cuda.empty_cache()

print(f"Loading model: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)  # token=token for Colab
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
    # token=token  # For Colab
)

model = prepare_model_for_kbit_training(model)

# ==========================================
# 2. PROGRESS CALLBACK
# ==========================================
class ProgressToFileCallback(TrainerCallback):
    """Saves training logs to a JSONL file in real-time."""
    def __init__(self, file_path):
        self.file_path = file_path
        with open(self.file_path, "w", encoding="utf-8") as f:
            f.write("")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            progress_data = {
                "step": state.global_step,
                "epoch": state.epoch,
                **logs
            }
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(progress_data) + "\n")
                f.flush()

# ==========================================
# 3. DATASET PREPARATION
# ==========================================
# df_train = pd.read_csv("train.csv")
# df_test = pd.read_csv("test.csv")
df_train = pd.read_csv("train_20per.csv")
df_test = pd.read_csv("test_2per.csv")

df_full = pd.concat([df_train, df_test])

def format_example(example):
    return {
        "text": f"Instruction: Classify the statement as FACT or OPINION.\nStatement: {example['candidate']}\nAnswer: {label_to_text(example['label'])}"
    }

dataset = Dataset.from_pandas(df_full)
dataset = dataset.map(format_example)

def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

    input_ids = tokens["input_ids"]
    labels = [-100] * len(input_ids)
    answer_tokens = tokenizer("Answer:", add_special_tokens=False)["input_ids"]

    start_idx = None
    for i in range(len(input_ids) - len(answer_tokens)):
        if input_ids[i:i+len(answer_tokens)] == answer_tokens:
            start_idx = i + len(answer_tokens)
            break

    if start_idx is not None:
        for i in range(start_idx, len(input_ids)):
            labels[i] = input_ids[i]

    tokens["labels"] = labels
    return tokens

dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
dataset_split = dataset.train_test_split(test_size=0.2, seed=42)


# ==========================================
# 4. LoRA & TRAINING SETUP
# ==========================================
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "o_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir=str(RUN_OUTPUT_DIR),
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-5,
    bf16=True,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none"
)

RUN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

progress_callback = ProgressToFileCallback(str(TRAINING_LOG_PATH))

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset_split["train"],
    eval_dataset=dataset_split["test"],
    data_collator=data_collator,
    callbacks=[progress_callback]
)

# ==========================================
# 5. EXECUTION & SAVING
# ==========================================
if __name__ == "__main__":
    print("Starting LoRA Classification Training...")
    trainer.train()

    # SAVE the fine-tuned adapter in a run-specific directory
    model.save_pretrained(str(ADAPTER_OUTPUT_DIR))
    tokenizer.save_pretrained(str(ADAPTER_OUTPUT_DIR))
    print(f"Model saved to {ADAPTER_OUTPUT_DIR}")
    print(f"Progress log saved to {TRAINING_LOG_PATH}")

    # ==========================================
    # 6. INFERENCE EVALUATION
    # ==========================================
    def classify_logits(statement):
        prompt = f"Instruction: Classify the statement as FACT or OPINION.\nStatement: {statement}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits[:, -1, :]
        fact_id = tokenizer(" FACT", add_special_tokens=False).input_ids[-1]
        opinion_id = tokenizer(" OPINION", add_special_tokens=False).input_ids[-1]

        return "FACT" if logits[0, fact_id].item() > logits[0, opinion_id].item() else "OPINION"

    print("\nRunning post-training evaluation...")
    preds, targets = [], []
    # Test on a subset of the concatenated dataframe for accuracy check
    sample_df = df_full.sample(n=min(100, len(df_full)), random_state=42)
    for row in sample_df.itertuples():
        preds.append(classify_logits(row.candidate))
        targets.append(label_to_text(row.label))

    print(f"Accuracy: {accuracy_score(targets, preds):.4f}")
    print("\nClassification Report:\n", classification_report(targets, preds, labels=["FACT", "OPINION"], zero_division=0))
