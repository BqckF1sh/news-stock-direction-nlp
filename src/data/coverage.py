"""Abdeckung der Rohdaten je Aktie: Grundlage für die Aktienauswahl.

Aufruf: python -m src.data.coverage
Ausgabe: reports/tables/coverage_by_year.csv, reports/tables/coverage_train.csv

Gezählt werden getaggte Meldungen vor dem Entity Matching. Die Auswahlentscheidung
nutzt nur den Trainingszeitraum.
"""

import pandas as pd

from src.config import DATA_RAW, MIN_DAY_COVERAGE, ROOT, START, TICKERS, TRAIN_END
from src.data.aggregate import load_articles
from src.data.calendar_mapping import assign_trading_day, trading_days

TABLES = ROOT / "reports" / "tables"


def main() -> None:
    bars = pd.read_parquet(DATA_RAW / "prices" / "daily_bars.parquet")
    days = trading_days(bars)
    news = load_articles()
    news["T"] = assign_trading_day(news["created_at"], days)
    news = news.dropna(subset=["T"])
    news = news[news["T"] >= pd.Timestamp(START).date()]
    news["year"] = pd.to_datetime(news["T"]).dt.year
    news["has_lead"] = news["lead_source"] != "none"

    cal = pd.DataFrame({"T": [d for d in days if d >= pd.Timestamp(START).date()]})
    cal["year"] = pd.to_datetime(cal["T"]).dt.year
    days_per_year = cal.groupby("year").size()

    by_year = news.groupby(["ticker", "year"]).agg(
        articles=("id", "size"), lead_share=("has_lead", "mean"),
        multi_ticker_share=("n_symbols", lambda s: (s > 1).mean()), days_with_news=("T", "nunique"))
    by_year["day_coverage"] = by_year["days_with_news"] / by_year.index.get_level_values("year").map(days_per_year)

    train_end = pd.Timestamp(TRAIN_END).date()
    n_train_days = int((cal["T"] <= train_end).sum())
    tr = news[news["T"] <= train_end]
    train = tr.groupby("ticker").agg(articles=("id", "size"), lead_share=("has_lead", "mean"),
                                     days_with_news=("T", "nunique"))
    train["day_coverage"] = train["days_with_news"] / n_train_days
    train = train.reindex(list(TICKERS)).fillna(0)
    train["selected"] = train["day_coverage"] >= MIN_DAY_COVERAGE

    TABLES.mkdir(parents=True, exist_ok=True)
    by_year.round(3).to_csv(TABLES / "coverage_by_year.csv")
    train.round(3).to_csv(TABLES / "coverage_train.csv")
    pd.set_option("display.width", 140)
    print(f"Meldungen gesamt (Aktie x Meldung): {len(news)}, eindeutige IDs: {news['id'].nunique()}")
    print(f"\nJe Aktie und Jahr:\n{by_year.round(2)}")
    print(f"\nTrainingszeitraum ({n_train_days} Handelstage), Kriterium day_coverage >= "
          f"{MIN_DAY_COVERAGE}:\n{train.round(2)}")


if __name__ == "__main__":
    main()
