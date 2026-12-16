import json
from datetime import date

import pandas as pd
import pytest

from src.config import DATA_INTERIM, DATA_PROCESSED, LLM_MAX_ARTICLES, LLM_MAX_CHARS
from src.models.llm_predict import Cache, cache_key, method_name, predict
from src.models.prompts import (CURATED_FEWSHOT, anonymize, articles_block, build_messages,
                                curated_candidates, curated_fewshot, event_direction,
                                parse_response, rubric_violations, select_curated, select_fewshot)

DIGEST = "46e0c10c039e"


def test_parse_response_json_and_unparseable():
    assert parse_response('{"direction": "up", "confidence": 70}') == (1, pytest.approx(0.7))
    assert parse_response('{\n "direction": "DOWN",\n "confidence": 90\n}') == (0, pytest.approx(0.1))
    # score = c/100 bzw. 1 - c/100, auch wenn c < 50 der Richtung widerspricht
    assert parse_response('{"direction": "up", "confidence": 20}') == (1, pytest.approx(0.2))
    assert parse_response('{"direction": "down", "confidence": 150}') == (0, pytest.approx(0.0))
    for bad in ["I think the stock goes down", '{"direction": "sideways", "confidence": 60}',
                '{"direction": "up"}', '{"direction": "up", "confidence": "high"}',
                '{"direction": "up", "confidence": true}', "[1, 2]", ""]:
        assert parse_response(bad) == (None, 0.5), bad


def test_anonymize_replaces_all_aliases():
    text = "Nvidia CEO Jensen Huang said NVDA demand is strong; AMD disagrees."
    out = anonymize(text, "NVDA")
    assert "Nvidia" not in out and "Jensen Huang" not in out and "NVDA" not in out
    assert "AMD disagrees" in out  # andere Firmen bleiben stehen
    assert anonymize("Meta Platforms and Facebook", "META") == "the company and the company"


def test_articles_block_newest_first_and_truncation():
    # Tagestext wie in der Modelltabelle: eine Meldung pro Zeile, älteste zuerst
    text = "\n".join(f"Article {i}" for i in range(LLM_MAX_ARTICLES + 5))
    block, truncated = articles_block(text)
    lines = block.split("\n")
    assert truncated and len(lines) == LLM_MAX_ARTICLES
    assert lines[0] == f"1. Article {LLM_MAX_ARTICLES + 4}"  # jüngste Meldung zuerst
    assert lines[-1] == f"{LLM_MAX_ARTICLES}. Article 5"  # die fünf ältesten fallen weg
    block, truncated = articles_block("Old news\nNew news")
    assert block == "1. New news\n2. Old news" and not truncated
    long_block, truncated = articles_block("word " * LLM_MAX_CHARS)
    assert truncated and long_block.endswith(" ...")
    assert len(long_block) <= len("1. ") + LLM_MAX_CHARS + len(" ...")


def test_messages_contain_no_date_and_fewshot_as_dialog():
    fewshot = [{"ticker": "AMD", "T": "2022-01-11", "text": "AMD beats estimates", "direction": "up"},
               {"ticker": "INTC", "T": "2023-10-25", "text": "Intel cuts guidance", "direction": "down"}]
    messages, truncated = build_messages("NVDA", "Nvidia unveils new chip", anon=False,
                                         fewshot=fewshot)
    assert not truncated
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "Nvidia (NVDA)" in messages[-1]["content"]
    assert json.loads(messages[2]["content"])["direction"] == "up"
    dump = json.dumps(messages)
    for token in ("2022", "2023", "2024", "01-11", "10-25"):
        assert token not in dump
    anon, _ = build_messages("NVDA", "Nvidia unveils new chip", anon=True, fewshot=fewshot)
    assert "Intel" not in anon[3]["content"] and "Nvidia" not in anon[-1]["content"]


def test_cache_key_includes_digest_and_text():
    def msgs(text):
        return build_messages("NVDA", text, anon=False)[0]

    opts = {"temperature": 0.0, "seed": 42}
    key = cache_key("llama3.1:8b", DIGEST, msgs("Nvidia news"), opts)
    assert key == cache_key("llama3.1:8b", DIGEST, msgs("Nvidia news"), opts)
    assert key != cache_key("llama3.1:8b", "0" * 12, msgs("Nvidia news"), opts)
    assert key != cache_key("llama3.1:8b", DIGEST, msgs("Nvidia news!"), opts)
    assert key != cache_key("llama3.1:8b", DIGEST, msgs("Nvidia news"), {**opts, "seed": 1})


def stock_days(n_per_split=12):
    rows = []
    for split, year in (("train", 2022), ("val", 2024), ("test", 2025)):
        for i in range(n_per_split):
            y = i % 2
            rows.append({"ticker": ["NVDA", "AMD", "INTC", "MU", "TSM", "AVGO"][i % 6],
                         "T": date(year, 3, 1 + i), "split": split, "n_articles": 1 + i % 3,
                         "ret": 0.02 if y else -0.02, "y": y, "text": f"News {split} {i}"})
    return pd.DataFrame(rows)


def test_random_fewshot_only_from_train_balanced_and_deterministic():
    obs = stock_days()
    a, b = select_fewshot(obs, k=4), select_fewshot(obs, k=4)
    assert a == b
    assert [ex["direction"] for ex in a] == ["up", "down", "up", "down"]
    assert all(ex["T"].startswith("2022") for ex in a)
    assert len({ex["ticker"] for ex in a}) == 4


def test_predict_uses_cache_records_digest_and_counts(tmp_path):
    obs = stock_days()
    rows = obs[obs["split"] == "val"].head(5).copy()
    rows.iloc[0, rows.columns.get_loc("text")] = "\n".join(["x"] * (LLM_MAX_ARTICLES + 1))
    calls = []

    def fake_chat(messages, opts):
        calls.append(messages)
        return '{"direction": "down", "confidence": 60}' if len(calls) % 2 else "garbage"

    cache = Cache(tmp_path / "m.jsonl")
    preds, stats = predict(rows, fake_chat, cache, "m", DIGEST, False, None, fallback=1)
    assert stats["new"] == 5 and stats["cached"] == 0 and stats["unparsed"] == 2
    assert stats["truncated"] == 1
    assert list(preds["y_pred"]) == [0, 1, 0, 1, 0]  # unlesbar -> Majority aus Train (1)
    assert list(preds["score"]) == pytest.approx([0.4, 0.5, 0.4, 0.5, 0.4])
    rec = next(iter(cache.data.values()))
    assert rec["digest"] == DIGEST and len(rec["text_sha1"]) == 40
    # neuer Cache aus derselben Datei: keine weiteren Aufrufe
    preds2, stats2 = predict(rows, fake_chat, Cache(tmp_path / "m.jsonl"), "m", DIGEST, False,
                             None, 1)
    assert len(calls) == 5 and stats2["cached"] == 5
    assert preds2.equals(preds)
    # anderes Modell-Digest oder anonymisierter Prompt -> neue Aufrufe
    predict(rows, fake_chat, cache, "m", "other", False, None, 1)
    predict(rows, fake_chat, cache, "m", DIGEST, True, None, 1)
    assert len(calls) == 15


def test_cache_skips_broken_last_line(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "a", "response": "x"}\n{"key": "b", "resp', encoding="utf-8")
    assert list(Cache(path).data) == ["a"]


def test_method_name():
    assert method_name("zero", False, None, "llama3.1:8b") == "llm_zero"
    assert method_name("few", True, 500, "llama3.1:8b") == "llm_few_anon_sample500"
    assert method_name("zero", False, None, "qwen3:8b") == "llm_zero_qwen3-8b"
    assert method_name("few", False, None, "llama3.1:8b", "curated") == "llm_few_curated"
    assert method_name("few", False, None, "llama3.1:8b", "random") == "llm_few"


# --- Rubrik für die ausgewählten Beispiele ----------------------------------------------

GOOD = {"NVDA": "Wells Fargo Raises Price Target On NVIDIA From $245 To $320",
        "INTC": "Raymond James Maintains Outperform on Intel, Lowers Price Target to $40",
        "AVGO": "Susquehanna Maintains Positive on Broadcom, Raises Price Target to $785",
        "META": "Cowen & Co. Maintains Outperform on Meta Platforms, Lowers Price Target to $275"}


def curated_data(split="train"):
    rets = [0.12, -0.05, 0.07, -0.03]
    obs = pd.DataFrame({"ticker": [t for t, _ in CURATED_FEWSHOT],
                        "T": [date.fromisoformat(d) for _, d in CURATED_FEWSHOT],
                        "split": split, "n_articles": 1, "ret": rets,
                        "y": [int(r > 0) for r in rets],
                        "text": [GOOD[t] for t, _ in CURATED_FEWSHOT]})
    return obs, obs[["ticker", "T"]].assign(headline=obs["text"])


def row(**kw):
    base = {"ticker": "INTC", "split": "train", "n_articles": 1, "ret": -0.03,
            "headline": GOOD["INTC"], "text": GOOD["INTC"]}
    return {**base, **kw}


def test_event_direction():
    assert event_direction("Keybanc Upgrades Advanced Micro Devices to Overweight") == "up"
    assert event_direction("BMO Capital Downgrades Intel, Lowers Price Target to $52") == "down"
    assert event_direction("Nvidia Beats Q2 Estimates") == "up"
    assert event_direction("Third Point Raises Stake In Micron Technology") is None
    assert event_direction("Analyst Upgrades Tesla, Lowers Price Target") is None  # beide Richtungen


def test_rubric_flags_each_violation():
    assert rubric_violations(row()) == []
    assert rubric_violations(row(split="val")) == ["nicht Train"]
    assert rubric_violations(row(n_articles=2)) == ["nicht genau eine Meldung"]
    assert rubric_violations(row(ret=-0.015)) == ["|Rendite| zu klein"]
    assert rubric_violations(row(ret=0.03)) == ["Ereignisrichtung passt nicht zur Kursbewegung"]
    assert rubric_violations(row(ticker="AMD")) == ["Firma nicht in der Headline"]
    assert "Benzinga-Vorlage" in rubric_violations(
        row(text=GOOD["INTC"] + ". Expert Ratings For Intel. Analysts have provided ..."))
    for h in ["Comparative Study: Intel And Industry Competitors", "Intel's Whale Trades",
              "Insiders Are Selling Intel Stock", "$1000 Invested In Intel 10 Years Ago",
              "Intel Unusual Options Activity"]:
        assert "Benzinga-Vorlage" in rubric_violations(row(headline=h, text=h))
    # alte Auswahl: MU 2021-09-28 hatte zwei Meldungen, darunter eine "Expert Ratings For"-Vorlage
    old_mu = row(ticker="MU", n_articles=2, ret=-0.028,
                 headline="Raymond James On Micron Technology Price Target Decrease",
                 text="Raymond James On Micron Technology Price Target Decrease\n"
                      "Expert Ratings For Micron Technology. Analysts have provided ...")
    assert {"nicht genau eine Meldung", "Benzinga-Vorlage"} <= set(rubric_violations(old_mu))


def test_curated_fewshot_alternates_and_requires_train():
    ex = curated_fewshot(*curated_data())
    assert [e["direction"] for e in ex] == ["up", "down", "up", "down"]
    assert [e["headline"] for e in ex] == [GOOD[t] for t, _ in CURATED_FEWSHOT]
    with pytest.raises(ValueError):
        curated_fewshot(*curated_data(split="val"))


def test_select_curated_largest_moves_distinct_companies():
    obs, art = curated_data()
    extra = pd.DataFrame({"ticker": ["NVDA"], "T": [date(2022, 7, 11)], "split": "train",
                          "n_articles": 1, "ret": [-0.20], "y": [0],
                          "text": ["Piper Sandler Maintains Overweight on NVIDIA, Lowers Price Target"]})
    obs = pd.concat([obs, extra], ignore_index=True)
    art = obs[["ticker", "T"]].assign(headline=obs["text"])
    cands = curated_candidates(obs, art)
    assert len(cands) == 5
    # NVDA fällt stärker, ist aber schon als "steigt"-Beispiel vergeben
    assert select_curated(cands) == CURATED_FEWSHOT


@pytest.mark.skipif(not (DATA_PROCESSED / "stock_days.parquet").exists()
                    or not (DATA_INTERIM / "articles.parquet").exists(),
                    reason="Modelltabelle nicht lokal vorhanden")
def test_curated_fewshot_on_real_data_satisfies_rubric():
    from src.models.common import load_articles, load_stock_days

    obs, art = load_stock_days(), load_articles()
    ex = curated_fewshot(obs, art)  # prüft die Rubrik, sonst ValueError
    assert len(ex) == 4 and len({e["ticker"] for e in ex}) == 4
    assert sorted(e["direction"] for e in ex) == ["down", "down", "up", "up"]
    keys = {(e["ticker"], e["T"]) for e in ex}
    days = obs.assign(T=obs["T"].astype(str)).set_index(["ticker", "T"])
    assert all(days.loc[k, "split"] == "train" for k in keys)
    # die eingefrorene Auswahl folgt der dokumentierten Regel
    assert select_curated(curated_candidates(obs, art)) == CURATED_FEWSHOT
