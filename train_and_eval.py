import json
import re
import pandas as pd
import torch
import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

# 1. Load local CSVs
output_dir = "."
train_df = pd.read_csv(f"{output_dir}/train_processed.csv")
val_df = pd.read_csv(f"{output_dir}/validation_processed.csv")
test_df = pd.read_csv(f"{output_dir}/test_processed.csv")

PREFIX = "translate MR to text: "
train_df["model_input"] = PREFIX + train_df["input_text"]

def group_multiref(df):
    grouped = (
        df.groupby(["mr", "input_text", "slots"], as_index=False)
        .agg({"target_text": list})
        .rename(columns={"target_text": "references"})
    )
    grouped["model_input"] = PREFIX + grouped["input_text"]
    return grouped

val_grouped = group_multiref(val_df)
test_grouped = group_multiref(test_df)
print(f"Train pairs: {len(train_df)} | Unique Val MRs: {len(val_grouped)} | Unique Test MRs: {len(test_grouped)}")

# 2. Tokenize
MODEL_NAME = "t5-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_train(batch):
    model_inputs = tokenizer(batch["model_input"], max_length=128, truncation=True)
    labels = tokenizer(text_target=batch["target_text"], max_length=128, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def preprocess_eval(batch):
    return tokenizer(batch["model_input"], max_length=128, truncation=True)

train_ds = Dataset.from_pandas(train_df[["model_input", "target_text"]]).map(
    preprocess_train, batched=True, remove_columns=["model_input", "target_text"]
)
val_eval_ds = Dataset.from_pandas(val_grouped[["model_input"]]).map(preprocess_eval, batched=True)
test_eval_ds = Dataset.from_pandas(test_grouped[["model_input"]]).map(preprocess_eval, batched=True)

# 3. Slot Error Rate (SER) & Metrics Evaluator
SLOT_PATTERNS = {
    "eatType": {
        "coffee shop": [r"\bcoffee shop\b", r"\bcafe\b", r"\bcafé\b"],
        "pub": [r"\bpub\b", r"\bpublic house\b"],
        "restaurant": [r"\brestaurant\b"],
    },
    "food": {
        "Chinese": [r"\bchinese\b"],
        "English": [r"\benglish\b", r"\bbritish\b"],
        "Fast food": [r"\bfast food\b"],
        "French": [r"\bfrench\b"],
        "Indian": [r"\bindian\b"],
        "Italian": [r"\bitalian\b"],
        "Japanese": [r"\bjapanese\b"],
    },
    "priceRange": {
        "cheap": [r"\bcheap\b", r"\binexpensive\b", r"\blow price"],
        "moderate": [r"\bmoderate\b", r"\bmoderately\b", r"\breasonabl"],
        "high": [r"\bhigh\b", r"\bexpensive\b", r"\bpricy\b", r"\bpricey\b", r"\bluxurious\b"],
        "less than £20": [r"less than £20", r"under £20", r"below £20"],
        "£20-25": [r"£20\s*-\s*25", r"£20 to £?25", r"20-25"],
        "more than £30": [r"more than £30", r"over £30", r"start at £30", r"above £30"],
    },
    "customer rating": {
        "1 out of 5": [r"\b1 out of 5\b", r"\b1 star\b", r"\bone star\b", r"\bone out of five\b"],
        "3 out of 5": [r"\b3 out of 5\b", r"\b3 star\b", r"\bthree star\b", r"\bthree out of five\b"],
        "5 out of 5": [r"\b5 out of 5\b", r"\b5 star\b", r"\bfive star\b", r"\bfive out of five\b"],
        "low": [r"\blow\b"],
        "average": [r"\baverage\b"],
        "high": [r"\bhigh\b"],
    },
    "area": {
        "city centre": [r"\bcity centre\b", r"\bcity center\b", r"\bdowntown\b"],
        "riverside": [r"\briverside\b", r"\bby the river\b", r"\balong the river\b"],
    },
    "familyFriendly": {
        "yes": [r"\bfamily[- ]friendly\b", r"\bkids\b", r"\bchildren\b", r"\bfamilies\b"],
        "no": [r"\bnot family[- ]friendly\b", r"\bno children\b", r"\bnot kid[- ]friendly\b", r"\badult"],
    },
}

def check_slot_realized(slot_key, slot_val, text):
    text_lower = text.lower()
    val_lower = slot_val.lower()
    if slot_key in ["name", "near"]:
        return val_lower in text_lower
    if slot_key == "familyFriendly":
        neg_patterns = SLOT_PATTERNS["familyFriendly"]["no"]
        has_neg = any(re.search(p, text_lower) for p in neg_patterns)
        if val_lower == "no":
            return has_neg
        return (not has_neg) and any(re.search(p, text_lower) for p in SLOT_PATTERNS["familyFriendly"]["yes"])
    patterns = SLOT_PATTERNS.get(slot_key, {}).get(slot_val, [re.escape(val_lower)])
    return any(re.search(p, text_lower) for p in patterns)

def evaluate_predictions(eval_df, predictions):
    rouge = evaluate.load("rouge")
    bleu = evaluate.load("sacrebleu")

    refs_list = eval_df["references"].tolist()
    rouge_res = rouge.compute(predictions=predictions, references=refs_list)

    max_refs = max(len(r) for r in refs_list)
    padded_refs = [r + [r[0]] * (max_refs - len(r)) for r in refs_list]
    bleu_res = bleu.compute(predictions=predictions, references=padded_refs)

    total_slots, missing_slots, hallucinated_slots = 0, 0, 0
    slot_stats = {k: {"total": 0, "matched": 0} for k in ["name", "eatType", "food", "priceRange", "customer rating", "area", "familyFriendly", "near"]}
    error_examples = []

    for slots_json, pred, mr in zip(eval_df["slots"], predictions, eval_df["mr"]):
        slots = json.loads(slots_json)
        row_missing, row_hallucinated = [], []

        for k, v in slots.items():
            total_slots += 1
            slot_stats[k]["total"] += 1
            if check_slot_realized(k, v, pred):
                slot_stats[k]["matched"] += 1
            else:
                missing_slots += 1
                row_missing.append(f"{k}[{v}]")

        for k, val_dict in SLOT_PATTERNS.items():
            if k not in slots and k != "customer rating":
                for cand_val in val_dict:
                    if check_slot_realized(k, cand_val, pred):
                        hallucinated_slots += 1
                        row_hallucinated.append(f"{k}[{cand_val}]")
                        break

        if (row_missing or row_hallucinated) and len(error_examples) < 10:
            error_examples.append({
                "mr": mr,
                "prediction": pred,
                "missing": row_missing,
                "hallucinated": row_hallucinated,
            })

    ser = (missing_slots + hallucinated_slots) / total_slots
    per_slot_acc = {
        k: round(100 * v["matched"] / v["total"], 2) if v["total"] > 0 else 0.0
        for k, v in slot_stats.items()
    }
    metrics = {
        "ROUGE-1": round(rouge_res["rouge1"] * 100, 2),
        "ROUGE-2": round(rouge_res["rouge2"] * 100, 2),
        "ROUGE-L": round(rouge_res["rougeL"] * 100, 2),
        "BLEU": round(bleu_res["score"], 2),
        "SER (%)": round(ser * 100, 2),
        "Missing Slots": missing_slots,
        "Hallucinated Slots": hallucinated_slots,
        "Total Slots": total_slots,
    }
    return metrics, per_slot_acc, error_examples

def generate_texts(model, eval_dataset, num_beams=1, batch_size=64):
    model.eval()
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    model.to(device)
    preds = []
    for i in range(0, len(eval_dataset), batch_size):
        batch = eval_dataset[i : i + batch_size]
        inputs = tokenizer(batch["model_input"], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=96,
                num_beams=num_beams,
                no_repeat_ngram_size=3 if num_beams > 1 else 0,
            )
        preds.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return preds

# 4. Run Baseline Experiment
print("\n--- Training Baseline T5-small (1 Epoch, LR=5e-5, Greedy) ---")
baseline_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
baseline_args = Seq2SeqTrainingArguments(
    output_dir="./t5_baseline",
    learning_rate=5e-5,
    per_device_train_batch_size=32,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=300,
    save_strategy="no",
    report_to="none",
)
baseline_trainer = Seq2SeqTrainer(
    model=baseline_model,
    args=baseline_args,
    train_dataset=train_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=baseline_model),
)
baseline_trainer.train()

val_metrics_base, _, _ = evaluate_predictions(val_grouped, generate_texts(baseline_model, val_eval_ds, num_beams=1))
test_metrics_base, test_slot_acc_base, _ = evaluate_predictions(test_grouped, generate_texts(baseline_model, test_eval_ds, num_beams=1))

# 5. Run Tuned Experiment
print("\n--- Training Tuned T5-small (3 Epochs, LR=3e-4, Beam=4) ---")
tuned_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
tuned_args = Seq2SeqTrainingArguments(
    output_dir="./t5_tuned",
    learning_rate=3e-4,
    per_device_train_batch_size=32,
    num_train_epochs=3,
    warmup_steps=395,
    weight_decay=0.01,
    logging_steps=300,
    save_strategy="no",
    report_to="none",
)
tuned_trainer = Seq2SeqTrainer(
    model=tuned_model,
    args=tuned_args,
    train_dataset=train_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=tuned_model),
)
tuned_trainer.train()

val_metrics_tuned, _, _ = evaluate_predictions(val_grouped, generate_texts(tuned_model, val_eval_ds, num_beams=4))
test_metrics_tuned, test_slot_acc_tuned, error_examples = evaluate_predictions(test_grouped, generate_texts(tuned_model, test_eval_ds, num_beams=4))

# 6. Print & Save Summary
summary = []
summary.append(f"Device used: {baseline_args.device}")
summary.append(f"Baseline Val: {val_metrics_base}")
summary.append(f"Baseline Test: {test_metrics_base}")
summary.append(f"Baseline Per-Slot Test (%): {test_slot_acc_base}")
summary.append(f"Tuned Val: {val_metrics_tuned}")
summary.append(f"Tuned Test: {test_metrics_tuned}")
summary.append(f"Tuned Per-Slot Test (%): {test_slot_acc_tuned}")
summary.append("\nSample Error Cases:")
for err in error_examples[:6]:
    summary.append(str(err))

output_text = "\n".join(summary)
print("\n" + output_text)
with open("results_summary.txt", "w") as f:
    f.write(output_text)
