import pandas as pd
import torch
import random
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    DistilBertConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding
)

# -------------------- Setup -------------------- #
warnings.simplefilter("ignore", category=FutureWarning)
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

# -------------------- Load and Clean Data -------------------- #
df = pd.read_csv("dataset.csv")[['Title', 'Abstract', 'Label']].dropna()
df = df[~df[['Title', 'Abstract']].apply(lambda x: x.str.strip().eq('').any(), axis=1)]
df['Text'] = df['Title'] + ' ' + df['Abstract']
print("📊 Label distribution:\n", df['Label'].value_counts())

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['Text'].tolist(),
    df['Label'].tolist(),
    test_size=0.2,
    stratify=df['Label'],
    random_state=42
)

# -------------------- Tokenization -------------------- #
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=512)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=512)

# -------------------- Dataset Class -------------------- #
class SurveyDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

train_dataset = SurveyDataset(train_encodings, train_labels)
val_dataset = SurveyDataset(val_encodings, val_labels)

# -------------------- Class Weights -------------------- #
class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

# -------------------- Model Config -------------------- #
config = DistilBertConfig.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
    dropout=0.2,
    attention_dropout=0.2
)
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", config=config
).to(device)

model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(0.2),
    torch.nn.Linear(config.dim, 2)
)
model.loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

# -------------------- Training Args -------------------- #
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    evaluation_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    weight_decay=0.1297,
    learning_rate=1.136e-5,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    logging_dir="./logs",
    seed=42,
    report_to="none",
    save_total_limit=2,
    gradient_checkpointing=True,
    max_grad_norm=1.0
)

# -------------------- Metrics -------------------- #
def compute_metrics(pred):
    preds = pred.predictions[:, 1] > 0.55  # Custom threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        pred.label_ids, preds, average="binary", zero_division=0
    )
    acc = accuracy_score(pred.label_ids, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

# -------------------- Trainer -------------------- #
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

print("\n🚀 Training started...\n")
trainer.train()

# -------------------- Save -------------------- #
model.save_pretrained("./distilbert_survey_model")
tokenizer.save_pretrained("./distilbert_survey_model")

# -------------------- Evaluation -------------------- #
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=512, return_tensors="pt").to(device)
model.eval()
with torch.no_grad():
    logits = model(**val_encodings).logits
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    pred_labels = (probs > 0.55).astype(int)  # Optional threshold tuning

print("\n📊 BERT-only Classification Report:")
print(classification_report(val_labels, pred_labels, target_names=["survey", "not survey"]))
