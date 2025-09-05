from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

model_name = "ProsusAI/finbert"

# 1. Load FinBERT  # pretrained FinBERT
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)  
# num_labels = 3 for [positive, neutral, negative]

# 2. Load your dataset
dataset = load_dataset("massive-stock-news-analysis-db-for-nlpbacktests/raw_analyst_ratings.csv", data_files={"train": "train.csv", "test": "test.csv"})

# dataset = load_dataset()

# 3. Tokenize
def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True)
dataset = dataset.map(tokenize, batched=True)

# 4. Training setup
args = TrainingArguments(
    output_dir="finbert-out",
    evaluation_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    save_strategy="epoch"
)

# 5. Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

# 6. Train
trainer.train()

# 7. Save model
model.save_pretrained("finetuned-finbert")