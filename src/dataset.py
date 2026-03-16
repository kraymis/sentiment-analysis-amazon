from datasets import load_dataset
from torch.utils.data import Dataset
import torch

LABEL_MAP = {0: "negative", 1: "positive"}

def load_amazon_subset(n_train=16000, n_val=2000, n_test=2000, seed=42):
    dataset = load_dataset("amazon_polarity")
    train_full = dataset["train"].shuffle(seed=seed)
    test_full  = dataset["test"].shuffle(seed=seed)
    train_data = train_full.select(range(n_train))
    val_data   = train_full.select(range(n_train, n_train + n_val))
    test_data  = test_full.select(range(n_test))
    return train_data, val_data, test_data

def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = " ".join(text.split())
    return text.strip()

class AmazonDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length=128):
        self.data       = hf_dataset
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item  = self.data[idx]
        text  = clean_text(item["title"]) + " [SEP] " + clean_text(item["content"])
        label = item["label"]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
        }
