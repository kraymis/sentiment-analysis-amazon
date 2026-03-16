import os
import sys
import torch
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from dataset import load_amazon_subset, AmazonDataset
from model import build_model
from utils import set_seed, get_device


def evaluate(checkpoint_path: str, seed: int = 42, batch_size: int = 32):
    set_seed(seed)
    device    = get_device()
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    _, _, test_raw = load_amazon_subset(seed=seed)
    test_ds        = AmazonDataset(test_raw, tokenizer, max_length=128)
    test_loader    = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model(num_labels=2).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(input_ids=batch["input_ids"].to(device),
                            attention_mask=batch["attention_mask"].to(device))
            preds  = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch["label"].numpy())

    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=["negative","positive"]))
    cm = confusion_matrix(all_labels, all_preds)
    print("=== Confusion Matrix ===")
    print(f"              pred_neg  pred_pos")
    print(f"true_neg      {cm[0,0]:6d}    {cm[0,1]:6d}")
    print(f"true_pos      {cm[1,0]:6d}    {cm[1,1]:6d}")
    errors = [(i, all_labels[i], all_preds[i]) for i in range(len(all_labels)) if all_labels[i] != all_preds[i]]
    print(f"\nTotal errors: {len(errors)} / {len(all_labels)}")
    print(f"False positives (neg→pos): {sum(1 for _,l,p in errors if l==0 and p==1)}")
    print(f"False negatives (pos→neg): {sum(1 for _,l,p in errors if l==1 and p==0)}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="/content/sentiment-analysis-amazon/outputs/checkpoint_best.pt")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.seed)
