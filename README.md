# VeriText-AI

## What this project does
This repository trains and evaluates binary classifiers that label a text as human-written (0) or AI-generated (1) on a balanced 1,500-text subset. It compares a sparse lexical baseline (TF-IDF + LinearSVC) with a fine-tuned DistilBERT model under TensorFlow, and reports both in-domain accuracy and out-of-domain behaviour when the evaluation generator differs from training. The scope is post-hoc style detection; no watermarking signal is implemented.

## Technical approach
### Baseline — TF-IDF + LinearSVC
TF-IDF (term frequency × inverse document frequency) converts each text into a sparse vector where informative unigrams and bigrams weigh more than common words; the configuration uses `ngram_range=(1,2)`, `max_features=20000`, and `sublinear_tf=True` (logarithmic term-frequency compression). LinearSVC is a linear support-vector machine that finds the maximum-margin hyperplane between the two classes; it is fast on sparse vectors and needs no GPU. The regularization strength `C` is tuned with `GridSearchCV` over `{0.1, 1, 10}`. This baseline captures word-level style markers such as "furthermore", "delve into", and "it is worth noting", but it misses word order, long-range context, and discourse-level transitions.

### Fine-tuned model — DistilBERT + TensorFlow
DistilBERT is a distilled BERT: 6 layers instead of 12, roughly 40% fewer parameters, about 97% of BERT's GLUE performance retained, and about 60% faster, which keeps fine-tuning feasible on a Colab T4. The model uses `TFAutoModelForSequenceClassification(num_labels=2)` with `max_length=256`, `batch_size=16`, `AdamW(lr=2e-5, weight_decay=0.01)`, `SparseCategoricalCrossentropy(from_logits=True)`, `EarlyStopping(patience=2, monitor="val_loss", restore_best_weights=True)`, and at most 3 epochs. Unlike n-gram lookup, the fine-tuned encoder learns contextual patterns such as hedging, paragraph rhythm, and structural habits specific to LLM output.

### Cross-model robustness
Cross-model robustness is measured by training on one generator (or a dominant one) and evaluating on text from a different generator; the resulting F1 drop quantifies how much the model learned the style of a specific generator rather than AI style in general. In this run the dataset exposes a single AI source (`ai`), and the executed notebook built an external top-up from `dmitva/human_ai_generated_text` (600 rows) before a later cell overwrote `ood_test` with 400 same-source rows. The OOD scores below therefore measure held-out same-source generalization, not true cross-model transfer.

## Results
| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| TF-IDF + LinearSVC | 0.8427 | 0.9146 | 0.8772 | 0.8727 |
| DistilBERT (fine-tuned) | 0.8588 | 0.8902 | 0.8743 | 0.8727 |

Cross-model (OOD): F1 baseline = 0.8380 | F1 DistilBERT = 0.8696 (Δ = +3.16 points, DistilBERT − baseline).

- TF-IDF + LinearSVC wins the in-domain test by 0.29 F1 point (0.8772 vs 0.8743); the fine-tuned transformer does not improve in-domain F1.
- The transformer's in-domain gain is negative, so the roughly 20× compute cost is not justified if in-domain performance is the target; its +3.16 OOD F1 gain would justify the cost only if the OOD protocol actually tested a new generator, which it does not.
- The OOD numbers mix a real held-out split with the absence of a true cross-generator test: the 0.5-point DistilBERT drop and 3.9-point baseline drop reflect same-source variance, while the 600-row external top-up remains unevaluated. Deployment should treat the style signal as useful but unproven for unseen LLMs.

## Model on Hugging Face
The fine-tuned model is published on the Hugging Face Hub:

https://huggingface.co/Elmahdi/ai-text-detector

```python
from transformers import pipeline

REPO_ID = "Elmahdi/ai-text-detector"

classifier = pipeline(
    task="text-classification",
    model=REPO_ID,
    tokenizer=REPO_ID,
    framework="tf",     # mandatory: torch is also installed in Colab and would be picked by default
    top_k=None,         # return scores for BOTH labels
)

def is_ai(text: str) -> dict:
    scores = {d["label"]: d["score"] for d in classifier(text)[0]}
    label = 1 if scores.get("AI", 0.0) > scores.get("HUMAN", 0.0) else 0
    return {"label": "AI" if label else "HUMAN",
            "confidence": scores["AI" if label else "HUMAN"]}

print(is_ai("Your text here..."))
# → {'label': 'HUMAN' or 'AI', 'confidence': float in [0,1]}
```
