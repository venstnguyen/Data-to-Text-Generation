# Data-to-Text Generation for Restaurant Descriptions (Fine-Tuned T5)
- Created by Ally Wallace | Victor Garcia-Portillo | Steven Nguyen

An end-to-end Natural Language Generation (NLG) pipeline that translates structured restaurant Meaning Representations (MRs) into fluent, human-readable descriptions by fine-tuning `T5-small` on the E2E NLG benchmark.

## Key Features
- **Structured MR Preprocessing:** Parses raw attribute-value strings (`name`, `eatType`, `food`, `priceRange`, `customer rating`, `area`, `familyFriendly`, `near`) into JSON slot dictionaries and deterministic `key: value` linearized prompts across 42,061 train / 4,672 validation / 4,693 test records.
- **Multi-Reference Evaluation:** Groups validation (547 unique MRs) and test (630 unique MRs) splits to evaluate generated text against all valid human references using **ROUGE-1/2/L** and **SacreBLEU**.
- **Factual Consistency Auditing:** Includes a custom regex-based **Slot Error Rate (SER)** script that tracks missing slots, hallucinated attributes, and per-slot realization accuracy.

## Results Summary (Held-Out Test Set)
| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | Slot Error Rate (SER) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline `T5-small` (1 ep, LR `5e-5`, Greedy) | 80.98 | 58.12 | 66.53 | 63.89 | 8.69% |
| Tuned `T5-small` (3 ep, LR `3e-4`, Beam=4) | **83.30** | **60.52** | **67.61** | **66.35** | **6.23%** |

## Tech Stack
Python · PyTorch · Hugging Face Transformers & Datasets · `evaluate` (ROUGE / SacreBLEU) · pandas
