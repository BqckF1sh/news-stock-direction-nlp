"""LLM-Vorhersage je Aktie-Tag über Ollama, mit JSONL-Cache.

Aufruf (Ollama-Server muss laufen; die Serveradresse kommt aus OLLAMA_HOST in .env):
  python -m src.models.llm_predict --variant zero                      -> llm_zero
  python -m src.models.llm_predict --variant few                       -> llm_few
  python -m src.models.llm_predict --variant few --fewshot curated     -> llm_few_curated
  ... [--limit N] [--anonymize] [--test [--force]]

Ausgaben:
  data/interim/llm_cache/{modell}_{digest[:12]}.jsonl  jede Antwort mit Modell, Digest,
                                     Prompt-Version, Optionen, Aktie-Tag und Laufzeit
  data/processed/fewshot_{random|curated}.json         die verwendeten Beispiele (nur Train)
  data/processed/predictions/llm_{variante}[...].parquet (Format: src/models/common.py)

Das LLM wird nicht trainiert. Die Variante wird nach MCC auf der Validierung gewählt
(BEST unten); --test erzeugt die Testvorhersagen einmalig und nur für diese Variante.
Few-Shot-Beispiele stammen immer aus Train. Temperatur 0 und fester Seed (config) machen die
Antworten reproduzierbar. Der Cache-Schlüssel ist ein SHA-1 über Modell, Digest der
Modelldatei, Prompt-Version, Optionen, Antwortschema und die vollständigen Nachrichten
(also auch den Text); vorhandene Antworten werden nie neu berechnet. score = P(steigt) aus
der Konfidenz; unlesbare Antworten bekommen die Majority-Klasse aus Train und score 0,5.
"""

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from src.config import (DATA_INTERIM, DATA_PROCESSED, LLM_MODEL, LLM_NUM_CTX, LLM_TEMPERATURE, ROOT,
                        SEED)
from src.evaluation.metrics import fmt, majority_label, scores
from src.models.common import (COLUMNS, add_force_flag, load_articles, load_stock_days,
                               save_predictions)
from src.models.prompts import (PROMPT_VERSION, RESPONSE_SCHEMA, build_messages, curated_fewshot,
                                parse_response, select_fewshot)

CACHE_DIR = DATA_INTERIM / "llm_cache"
# Gewählt am 08.11.2026 nach MCC auf der Validierung: llm_few +0,036 vor
# llm_few_curated +0,031 und llm_zero +0,030 (Unterschiede im Rauschen, Regel ist die Regel)
BEST: dict | None = {"variant": "few", "fewshot": "random"}

Chat = Callable[[list[dict], dict], str]


def options() -> dict:
    return {"temperature": LLM_TEMPERATURE, "seed": SEED, "num_ctx": LLM_NUM_CTX, "num_predict": 40}


def slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def cache_key(model: str, digest: str, messages: list[dict], opts: dict) -> str:
    payload = {"model": model, "digest": digest, "prompt_version": PROMPT_VERSION,
               "options": opts, "format": RESPONSE_SCHEMA, "messages": messages}
    return sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False))


class Cache:
    """Append-only JSONL; eine abgebrochene letzte Zeile wird beim Laden übersprungen."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.data[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.data[rec["key"]] = rec


def ollama_client():
    from ollama import Client

    load_dotenv(ROOT / ".env")
    return Client(host=os.getenv("OLLAMA_HOST") or "http://localhost:11434")


def model_digest(client, model: str) -> str:
    """Digest der Modelldatei laut Ollama (/api/tags), z. B. für llama3.1:8b."""
    for m in client.list().models:
        if m.model == model:
            return m.digest
    raise SystemExit(f"Modell {model} ist auf dem Ollama-Server nicht vorhanden (ollama pull).")


def ollama_chat(client, model: str) -> Chat:
    def chat(messages: list[dict], opts: dict) -> str:
        r = client.chat(model=model, messages=messages, format=RESPONSE_SCHEMA, options=opts,
                        keep_alive="30m")
        return r["message"]["content"]

    return chat


def predict(rows: pd.DataFrame, chat: Chat, cache: Cache, model: str, digest: str, anon: bool,
            fewshot: list[dict] | None, fallback: int) -> tuple[pd.DataFrame, dict]:
    """Eine Vorhersage je Zeile; neue Antworten werden sofort in den Cache geschrieben."""
    opts = options()
    y_pred, score = [], []
    stats = {"cached": 0, "new": 0, "unparsed": 0, "truncated": 0, "seconds": []}
    for row in tqdm(rows.itertuples(index=False), total=len(rows), desc="LLM"):
        messages, truncated = build_messages(row.ticker, row.text, anon, fewshot)
        stats["truncated"] += int(truncated)
        key = cache_key(model, digest, messages, opts)
        rec = cache.get(key)
        if rec is None:
            t0 = time.perf_counter()
            content = chat(messages, opts)
            seconds = time.perf_counter() - t0
            rec = {"key": key, "model": model, "digest": digest, "prompt_version": PROMPT_VERSION,
                   "options": opts, "ticker": row.ticker, "T": str(row.T),
                   "text_sha1": sha1(row.text), "anonymized": anon,
                   "n_fewshot": len(fewshot or []), "response": content,
                   "seconds": round(seconds, 3),
                   "created": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
            cache.put(rec)
            stats["new"] += 1
            stats["seconds"].append(seconds)
        else:
            stats["cached"] += 1
        y, p = parse_response(rec["response"])
        if y is None:
            stats["unparsed"] += 1
            y = fallback
        y_pred.append(y)
        score.append(p)
    out = rows.assign(y_true=rows["y"], y_pred=y_pred, score=score)[COLUMNS]
    return out.reset_index(drop=True), stats


def method_name(variant: str, anon: bool, limit: int | None, model: str,
                fewshot: str = "random") -> str:
    name = f"llm_{variant}"
    if variant == "few" and fewshot != "random":
        name += f"_{fewshot}"
    if model != LLM_MODEL:
        name += f"_{slug(model)}"
    if anon:
        name += "_anon"
    if limit:
        name += f"_sample{limit}"
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["zero", "few"], default="zero")
    ap.add_argument("--fewshot", choices=["random", "curated"], default="random",
                    help="Auswahl der Few-Shot-Beispiele aus Train (nur mit --variant few)")
    ap.add_argument("--anonymize", action="store_true", help="Firmenname, Ticker, CEOs ersetzen")
    ap.add_argument("--limit", type=int, help="nur eine feste Stichprobe von Aktie-Tagen")
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--test", action="store_true",
                    help="Testvorhersagen mit der gewählten Variante erzeugen (einmalig)")
    args = add_force_flag(ap).parse_args()
    split = "test" if args.test else "val"
    fewshot_mode = args.fewshot if args.variant == "few" else None
    if args.test and (BEST is None or BEST != {"variant": args.variant, "fewshot": fewshot_mode}):
        raise SystemExit(f"Test nur mit der auf der Validierung gewählten Variante (BEST = {BEST}).")

    obs = load_stock_days()
    rows = obs[obs["split"] == split]
    if args.limit:
        rows = rows.sample(n=min(args.limit, len(rows)), random_state=SEED)
    rows = rows.sort_values(["T", "ticker"]).reset_index(drop=True)

    fewshot = None
    if fewshot_mode:
        fewshot = (curated_fewshot(obs, load_articles()) if fewshot_mode == "curated"
                   else select_fewshot(obs))
        path = DATA_PROCESSED / f"fewshot_{fewshot_mode}.json"
        path.write_text(json.dumps(fewshot, indent=2, ensure_ascii=False), encoding="utf-8")

    client = ollama_client()
    digest = model_digest(client, args.model)
    cache = Cache(CACHE_DIR / f"{slug(args.model)}_{digest[:12]}.jsonl")
    fallback = majority_label(obs.loc[obs["split"] == "train", "y"])
    print(f"Modell {args.model}, Digest {digest}")
    t0 = time.perf_counter()
    preds, stats = predict(rows, ollama_chat(client, args.model), cache, args.model, digest,
                           args.anonymize, fewshot, fallback)
    wall = time.perf_counter() - t0
    method = method_name(args.variant, args.anonymize, args.limit, args.model, args.fewshot)
    save_predictions(preds, method, force=args.force)

    print(f"\nAktie-Tage: {len(rows)}, aus Cache: {stats['cached']}, neu: {stats['new']}, "
          f"unlesbar: {stats['unparsed']}, gekürzt: {stats['truncated']}, Laufzeit {wall:.0f} s")
    secs = np.array(stats["seconds"])
    if len(secs):
        print(f"Sekunden je neuem Prompt: Mittel {secs.mean():.2f}, Median {np.median(secs):.2f}, "
              f"Max {secs.max():.2f}")
    print(f"{method} [{split}] {fmt(scores(preds['y_true'], preds['y_pred']))}")


if __name__ == "__main__":
    main()
