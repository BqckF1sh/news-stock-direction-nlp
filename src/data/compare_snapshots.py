"""Abweichungskette: Vergleich aufeinanderfolgender Stände von articles und stock_days.

Aufruf:
  python -m src.data.compare_snapshots --stage NAME ARTICLES DAYS --stage NAME ARTICLES DAYS ...
      [--out reports/tables/abweichungskette.csv]
      [--labels-out reports/tables/abweichungskette_labels.csv]
Jede Stufe wird mit ihrer Vorgängerin verglichen (eine Zeile pro Übergang). Ohne --out
und --labels-out wird nur die Zusammenfassung ausgegeben.

Schlüssel: Meldungen über (ticker, id), Aktie-Tage über (ticker, T). Unterschiede zählen
nur für Zeilen, die in beiden Ständen vorkommen; NaN gilt als gleich NaN, created_at
wird als UTC-Zeitpunkt verglichen (andere Zeitzonen-Schreibweise = kein Unterschied).
"""

import argparse
from pathlib import Path

import pandas as pd

ART_KEY = ["ticker", "id"]
DAY_KEY = ["ticker", "T"]
ART_COLS = ["headline", "lead", "text", "created_at", "T", "n_symbols", "lead_source"]
DAY_COLS = ["n_articles", "text", "y", "y_excess", "split"]
SPLITS = ("train", "val", "test")


def _normalize(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Einheitliche Typen für den Vergleich: T als Datum, created_at als UTC-Zeitstempel."""
    out = df.copy()
    out["T"] = pd.to_datetime(out["T"]).dt.date
    if "created_at" in out:
        out["created_at"] = pd.to_datetime(out["created_at"], utc=True, format="ISO8601")
    assert not out.duplicated(key).any(), f"Schlüssel {key} nicht eindeutig"
    return out


def _differs(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementweise ungleich, wobei zwei fehlende Werte als gleich gelten."""
    return ~((a == b) | (a.isna() & b.isna()))


def _join(old: pd.DataFrame, new: pd.DataFrame, key: list[str]) -> tuple[pd.DataFrame, dict]:
    m = old.merge(new, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    counts = {"only_old": int((m["_merge"] == "left_only").sum()),
              "only_new": int((m["_merge"] == "right_only").sum()),
              "common": int((m["_merge"] == "both").sum())}
    return m[m["_merge"] == "both"], counts


def compare(old_articles: pd.DataFrame, old_days: pd.DataFrame, new_articles: pd.DataFrame,
            new_days: pd.DataFrame, ret_tol: float = 1e-6) -> dict:
    """Kennzahlen alt gegen neu als flaches dict, dazu 'label_changes' (DataFrame).

    label_changes: gemeinsame Aktie-Tage mit anderem Label y (ticker, T, ret_old, ret_new,
    y_old, y_new).
    """
    oa, na = _normalize(old_articles, ART_KEY), _normalize(new_articles, ART_KEY)
    od, nd = _normalize(old_days, DAY_KEY), _normalize(new_days, DAY_KEY)
    res: dict = {"art_n_old": len(oa), "art_n_new": len(na)}

    common, counts = _join(oa, na, ART_KEY)
    res.update({f"art_{k}": v for k, v in counts.items()})
    for col in ART_COLS:
        res[f"art_diff_{col}"] = int(_differs(common[f"{col}_old"], common[f"{col}_new"]).sum())
    old_ids, new_ids = set(oa["id"]), set(na["id"])
    res["art_ids_only_old"], res["art_ids_only_new"] = len(old_ids - new_ids), len(new_ids - old_ids)

    res.update({"days_n_old": len(od), "days_n_new": len(nd)})
    common, counts = _join(od, nd, DAY_KEY)
    res.update({f"days_{k}": v for k, v in counts.items()})
    for col in DAY_COLS:
        res[f"days_diff_{col}"] = int(_differs(common[f"{col}_old"], common[f"{col}_new"]).sum())
    dret = (common["ret_old"] - common["ret_new"]).abs()
    over = (dret > ret_tol) | (common["ret_old"].isna() != common["ret_new"].isna())
    res["days_ret_over_tol"] = int(over.sum())
    res["days_ret_max_abs_diff"] = float(dret.max()) if dret.notna().any() else 0.0
    for split in SPLITS:
        res[f"days_{split}_old"] = int((od["split"] == split).sum())
        res[f"days_{split}_new"] = int((nd["split"] == split).sum())

    flips = common[_differs(common["y_old"], common["y_new"])]
    res["label_changes"] = (flips[["ticker", "T", "ret_old", "ret_new", "y_old", "y_new"]]
                            .sort_values(DAY_KEY).reset_index(drop=True))
    return res


def waterfall(stages: list[tuple[str, Path, Path]], ret_tol: float = 1e-6) -> pd.DataFrame:
    """Eine Zeile pro Übergang (von -> nach) mit den Kennzahlen aus compare().

    Die Label-Wechsel aller Übergänge liegen zusätzlich in table.attrs['label_changes'].
    """
    rows, labels, prev = [], [], None
    for name, art_path, days_path in stages:
        cur = (name, pd.read_parquet(art_path), pd.read_parquet(days_path))
        if prev is not None:
            res = compare(prev[1], prev[2], cur[1], cur[2], ret_tol=ret_tol)
            flips = res.pop("label_changes")
            rows.append({"von": prev[0], "nach": name, **res})
            labels.append(flips.assign(von=prev[0], nach=name))
        prev = cur
    table = pd.DataFrame(rows)
    cols = ["von", "nach", "ticker", "T", "ret_old", "ret_new", "y_old", "y_new"]
    table.attrs["label_changes"] = (pd.concat(labels, ignore_index=True)[cols] if labels
                                    else pd.DataFrame(columns=cols))
    return table


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def main() -> None:
    ap = argparse.ArgumentParser(description="Abweichungskette zwischen Datenständen")
    ap.add_argument("--stage", nargs=3, action="append", required=True,
                    metavar=("NAME", "ARTICLES", "DAYS"), help="Stufe in Reihenfolge der Kette")
    ap.add_argument("--ret-tol", type=float, default=1e-6, help="Toleranz für Renditeabweichungen")
    ap.add_argument("--out", type=Path, help="CSV mit einer Zeile pro Übergang")
    ap.add_argument("--labels-out", type=Path, help="CSV mit allen Label-Wechseln")
    args = ap.parse_args()
    if len(args.stage) < 2:
        ap.error("mindestens zwei Stufen nötig")

    table = waterfall([(n, Path(a), Path(d)) for n, a, d in args.stage], ret_tol=args.ret_tol)
    labels = table.attrs["label_changes"]
    heads = [f"{v} -> {n}" for v, n in zip(table["von"], table["nach"])]
    width = max(len(h) for h in heads) + 2
    print(f"{'Kennzahl':26s}" + "".join(f"{h:>{width}s}" for h in heads))
    for col in table.columns[2:]:
        print(f"{col:26s}" + "".join(f"{_fmt(v):>{width}s}" for v in table[col]))
    if len(labels):
        print(f"\nLabel-Wechsel ({len(labels)}):")
        print(labels.head(20).to_string(index=False))

    for path, df in ((args.out, table), (args.labels_out, labels)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
            print(f"geschrieben: {path}")


if __name__ == "__main__":
    main()
