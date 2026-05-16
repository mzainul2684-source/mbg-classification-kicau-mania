import pandas as pd
import numpy as np
import re
import random
import torch
import warnings

from scipy.special import softmax
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

warnings.filterwarnings("ignore")


# set seed

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)


# device info

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")

if device == "cuda":
    print(torch.cuda.get_device_name(0))


# load dataset

train_df = pd.read_excel("data/case_1_labeled_data.xlsx")
test_df = pd.read_excel("data/case_1_text_to_predict.xlsx")
template_df = pd.read_excel("data/case_1_template_sheet.xlsx")

print(f"Train size: {len(train_df)}")
print(f"Test size : {len(test_df)}")


# label mapping

label_map = {
    "Anggaran": 0,
    "Kualitas Pangan": 1,
    "Distribusi": 2,
    "Ekonomi": 3,
    "Tata Kelola": 4,
    "Sasaran Penerima": 5,
    "Politik": 6,
    "Lainnya": 7,
}

reverse_label_map = {v: k for k, v in label_map.items()}

train_df["label_id"] = train_df["label"].map(label_map)


# preprocessing

def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


train_df["clean_text"] = train_df["full_text"].apply(clean_text)
test_df["clean_text"] = test_df["full_text"].apply(clean_text)


# model

model_name = "indobenchmark/indobert-base-p2"

tokenizer = AutoTokenizer.from_pretrained(model_name)


# tokenize

MAX_LENGTH = 128


def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )


data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


# train dataset

train_dataset = Dataset.from_dict({
    "text": train_df["clean_text"].tolist(),
    "label": train_df["label_id"].tolist()
})

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)


# load model

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=8,
    ignore_mismatched_sizes=True,
)


# hasil tuning awal di local

best_lr = 2e-5
best_epochs = 2
batch_size = 16


# training arguments

training_args = TrainingArguments(
    output_dir="final_model",

    num_train_epochs=best_epochs,

    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,

    learning_rate=best_lr,

    warmup_ratio=0.1,
    weight_decay=0.01,

    logging_steps=50,

    save_strategy="epoch",
    save_total_limit=1,

    fp16=torch.cuda.is_available(),

    report_to="none",

    seed=42,
)


# trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)


# training

print("\nTraining final model...")

trainer.train()


# save model

trainer.save_model("final_model")
tokenizer.save_pretrained("final_model")


# test dataset

test_dataset = Dataset.from_dict({
    "text": test_df["clean_text"].tolist()
})

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)

test_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask"]
)


# prediction

print("\nPredicting test data...")

predictions = trainer.predict(test_dataset)

probs = softmax(
    predictions.predictions,
    axis=-1
)

final_preds = np.argmax(
    probs,
    axis=-1
)

predicted_categories = [
    reverse_label_map[p]
    for p in final_preds
]


# save submission

template_df["label"] = predicted_categories

output_file = "output/kicau_mania.xlsx"

template_df.to_excel(
    output_file,
    index=False
)

print(f"\nSubmission saved: {output_file}")

print("\nPrediction distribution:")
print(pd.Series(predicted_categories).value_counts())