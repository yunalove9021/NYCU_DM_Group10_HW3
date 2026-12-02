"""Pre-trained Sentence-Transformer review text encoder with disk caching.

Computes L2-normalized dense embeddings strictly from training-period reviews
and caches them to disk as float32 `.npy`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def encode_reviews_and_cache(
    reviews_df: pd.DataFrame,
    cache_path: str | Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 512,
    max_length: int = 192,
    device: str = "cpu",
    use_fp16: bool = True,
    force: bool = False,
) -> np.ndarray:
    """Encode `review_text` column with Sentence-Transformers or HF Transformers."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        embs = np.load(cache_path)
        if len(embs) == len(reviews_df):
            return embs.astype(np.float32)

    texts: Sequence[str] = reviews_df["review_text"].fillna("").astype(str).tolist()
    try:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name, device=device)
        embs = encoder.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
    except ImportError:
        import torch
        import torch.nn.functional as F
        from tqdm import tqdm
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()
        amp_enabled = bool(use_fp16 and str(device).startswith("cuda"))
        chunks = []
        with torch.no_grad():
            for start in tqdm(
                range(0, len(texts), batch_size),
                desc=f"Encoding reviews ({device}, fp16={amp_enabled})",
                unit="batch",
            ):
                batch_txt = list(texts[start : start + batch_size])
                encoded = tokenizer(
                    batch_txt,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    out = model(**encoded)
                    token_embs = out.last_hidden_state
                    mask = encoded["attention_mask"].unsqueeze(-1).float()
                    pooled = (token_embs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    pooled = F.normalize(pooled.float(), p=2, dim=1)
                chunks.append(pooled.cpu().numpy().astype(np.float32))
        embs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 384), dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embs)
    return embs
