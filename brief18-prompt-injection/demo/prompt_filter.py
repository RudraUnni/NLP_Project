import json
import os

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_distilbert(save_dir, device=None):
    """Return (predict_proba, tokenizer, settings). predict_proba(texts) -> P(attack) as a numpy array."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(save_dir, "settings.json")) as f:
        cfg = json.load(f)
    tok = AutoTokenizer.from_pretrained(save_dir)
    model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
    model.eval()

    @torch.no_grad()
    def predict_proba(new_texts):
        new_texts, probs = list(new_texts), []
        for start in range(0, len(new_texts), 64):
            batch = tok(new_texts[start:start + 64], truncation=True, max_length=cfg["max_len"],
                        padding=True, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**batch).logits, dim=-1)[:, 1].float().cpu().numpy())
        return np.concatenate(probs)

    return predict_proba, tok, cfg
