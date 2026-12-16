"""FinBERT-Embeddings je Meldung und je Aktie-Tag.

Aufruf: python -m src.features.finbert_embed [--device cuda:1|cpu]
Eingabe:  data/interim/articles.parquet (Aktie x Meldung, Spalte text = Headline + Lead)
Ausgaben:
  data/interim/finbert_cache.npz     Cache: SHA-1(Modellname + Text) -> 768-dim. Vektor
  data/interim/finbert_days.parquet  Mittel der Meldungsvektoren je Aktie x Handelstag
                                     (Spalten ticker, T, split, n_articles, e000..e767)

Repräsentation: ProsusAI/finbert, Text auf FINBERT_MAX_TOKENS Tokens gekürzt, Mean-Pooling
der letzten Schicht über alle Tokens außer Padding (Attention-Mask, [CLS] und [SEP]
eingeschlossen), Rechnung in fp32. Je Aktie-Tag das ungewichtete Mittel seiner Meldungen.
Der Cache-Schlüssel hängt an Modell und Text, nicht an der Meldungs-ID: Gleiche Texte
werden einmal eingebettet, ein geänderter Text (neuer Datenstand) wird neu gerechnet.
Gerät: das CUDA-Gerät mit GPU_NAME im Namen, sonst cuda:0 bzw. CPU.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_INTERIM, FINBERT_BATCH, FINBERT_MAX_TOKENS, FINBERT_MODEL
from src.models.common import load_articles

CACHE = DATA_INTERIM / "finbert_cache.npz"
DAYS = DATA_INTERIM / "finbert_days.parquet"
DIM = 768
GPU_NAME = "4060"  # Teil des Gerätenamens der bevorzugten GPU


def emb_columns(dim: int = DIM) -> list[str]:
    return [f"e{i:03d}" for i in range(dim)]


def text_key(text: str, model: str = FINBERT_MODEL) -> str:
    """Cache-Schlüssel: SHA-1 über Modellname und Text."""
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()


def load_cache(path: Path = CACHE) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path)
    return dict(zip(data["keys"].tolist(), data["emb"]))


def save_cache(cache: dict[str, np.ndarray], path: Path = CACHE) -> None:
    keys = sorted(cache)
    emb = np.stack([cache[k] for k in keys]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, keys=np.array(keys), emb=emb)
    tmp.replace(path)


def pick_device(requested: str | None = None) -> str:
    import torch

    if requested:
        return requested
    if not torch.cuda.is_available():
        return "cpu"
    for i in range(torch.cuda.device_count()):
        if GPU_NAME in torch.cuda.get_device_name(i):
            return f"cuda:{i}"
    return "cuda:0"


def embed_texts(texts: list[str], device: str, batch_size: int = FINBERT_BATCH) -> np.ndarray:
    """Mean-Pooling der letzten Schicht; nach Textlänge gebündelt, damit wenig Padding anfällt."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModel.from_pretrained(FINBERT_MODEL).to(device).eval()
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc="FinBERT"):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=FINBERT_MAX_TOKENS, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            out[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
    return out


def day_embeddings(art: pd.DataFrame, cache: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mittel der Meldungsvektoren je Aktie x T; jede Meldung muss im Cache liegen (KeyError)."""
    vecs = np.stack([cache[text_key(t)] for t in art["text"]])
    cols = emb_columns(vecs.shape[1])
    df = pd.concat([art[["ticker", "T", "split"]].reset_index(drop=True),
                    pd.DataFrame(vecs, columns=cols)], axis=1)
    g = df.groupby(["ticker", "T"], sort=True)
    out = g[cols].mean()
    out.insert(0, "n_articles", g.size())
    out.insert(0, "split", g["split"].first())
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", help="z. B. cuda:1 oder cpu; Standard: GPU mit GPU_NAME im Namen")
    args = ap.parse_args()

    art = load_articles()
    cache = load_cache()
    texts = art["text"].drop_duplicates()
    todo = [t for t in texts if text_key(t) not in cache]
    device = pick_device(args.device)
    if device.startswith("cuda"):
        import torch

        print(f"Gerät: {device} ({torch.cuda.get_device_name(device)})")
    else:
        print(f"Gerät: {device}")
    print(f"Meldungen: {len(art)} Zuordnungen, {len(texts)} eindeutige Texte, "
          f"davon im Cache: {len(texts) - len(todo)}")

    if todo:
        t0 = time.perf_counter()
        emb = embed_texts(todo, device)
        seconds = time.perf_counter() - t0
        cache.update(zip((text_key(t) for t in todo), emb))
        save_cache(cache)
        print(f"{len(todo)} Texte in {seconds:.1f} s ({len(todo) / seconds:.0f} je Sekunde, "
              "inkl. Laden des Modells)")

    days = day_embeddings(art, cache)
    days.to_parquet(DAYS, index=False)
    print(f"{len(days)} Aktie-Tage gespeichert in {DAYS}")


if __name__ == "__main__":
    main()
