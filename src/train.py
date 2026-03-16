import argparse
import csv
import os
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast, get_linear_schedule_with_warmup
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from dataset import load_amazon_subset, AmazonDataset
from model import build_model
from utils import set_seed, get_device


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in tqdm(loader, desc="Training", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
        preds       = outputs.logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)
    return total_loss / len(loader), correct / total


def eval_epoch(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)
            outputs     = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            preds       = outputs.logits.argmax(dim=-1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
    return total_loss / len(loader), correct / total


def main(args):
    set_seed(args.seed)
    device    = get_device()
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    print("Loading dataset...")
    train_raw, val_raw, _ = load_amazon_subset(seed=args.seed)
    train_ds = AmazonDataset(train_raw, tokenizer, max_length=args.max_length)
    val_ds   = AmazonDataset(val_raw,   tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model     = build_model(num_labels=2, dropout=args.dropout).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer,
                    num_warmup_steps=int(0.1 * total_steps),
                    num_training_steps=total_steps)

    log_path = Path(args.output_dir) / "training_log.csv"
    os.makedirs(args.output_dir, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    best_val_acc, patience_count = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss,   val_acc   = eval_epoch(model, val_loader, device)

        log_line = (f"Epoch {epoch}/{args.epochs} | "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        print(log_line)

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, train_acc, val_loss, val_acc])

        if val_acc > best_val_acc:
            best_val_acc, patience_count = val_acc, 0
            ckpt_path = Path(args.output_dir) / "checkpoint_best.pt"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_acc": val_acc, "val_loss": val_loss}, ckpt_path)
            print(f"  Saved best checkpoint: {ckpt_path}")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement.")
                break

    print(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--max_length", type=int,   default=128)
    parser.add_argument("--dropout",    type=float, default=0.1)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--patience",   type=int,   default=2)
    parser.add_argument("--output_dir", type=str,   default="/content/sentiment-analysis-amazon/outputs")
    main(parser.parse_args())
