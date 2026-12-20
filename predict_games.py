from datetime import date, timedelta
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline

from logistic_regression import (
    DATA_FILE,
    FEATURE_COLS,
    MODEL_FILE,
    prepare_dataframe,
)

LOG_FILE = Path("predictions_log.csv")


def prob_to_american_odds(prob: float) -> str:
    prob = min(max(prob, 0.001), 0.999)
    if prob >= 0.5:
        odds = -round((prob / (1.0 - prob)) * 100)
        return f"{odds}"
    odds = round(((1.0 - prob) / prob) * 100)
    return f"+{odds}"


def predict_upcoming_games(
    df: pd.DataFrame,
    days_ahead: int = 1,
    log_predictions: bool = True,
) -> pd.DataFrame:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"{MODEL_FILE} not found. Run logical_regression.py first."
        )

    model: Pipeline = joblib.load(MODEL_FILE)

    today = date.today()
    end_date = today + timedelta(days=days_ahead)

    unplayed = df[
        df["home_score"].isna() | df["away_score"].isna()
    ].dropna(subset=FEATURE_COLS).copy()

    upcoming = unplayed[
        (unplayed["date"] >= today.isoformat())
        & (unplayed["date"] <= end_date.isoformat())
    ].copy()

    if upcoming.empty:
        print(
            f"No unplayed games found between {today.isoformat()} "
            f"and {end_date.isoformat()}."
        )
        return upcoming

    home_probs = model.predict_proba(upcoming[FEATURE_COLS])[:, 1]
    upcoming["home_win_prob"] = home_probs
    upcoming["away_win_prob"] = 1.0 - home_probs
    upcoming["pick"] = upcoming.apply(
        lambda r: r["home"] if r["home_win_prob"] >= 0.5 else r["away"],
        axis=1,
    )
    upcoming["home_odds"] = [
        prob_to_american_odds(p) for p in upcoming["home_win_prob"]
    ]
    upcoming["away_odds"] = [
        prob_to_american_odds(p) for p in upcoming["away_win_prob"]
    ]

    display_df = upcoming[
        [
            "date",
            "game_id",
            "away",
            "home",
            "pick",
            "away_win_prob",
            "home_win_prob",
            "away_odds",
            "home_odds",
        ]
    ].copy()
    display_df["home_win_prob"] = (display_df["home_win_prob"] * 100).round(1)
    display_df["away_win_prob"] = (display_df["away_win_prob"] * 100).round(1)

    print("=== Upcoming Predictions ===")
    print(display_df.to_string(index=False))
    print()

    if log_predictions:
        log_cols = [
            "date",
            "game_id",
            "home",
            "away",
            "pick",
            "home_win_prob",
        ]
        new_rows = upcoming[log_cols].copy()
        new_rows["home_win_prob"] = new_rows["home_win_prob"].round(4)

        if LOG_FILE.exists():
            existing = pd.read_csv(LOG_FILE)
            combined = pd.concat([existing, new_rows], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["game_id"], keep="first"
            )
            combined.to_csv(LOG_FILE, index=False)
        else:
            new_rows.to_csv(LOG_FILE, index=False)

        print(f"Logged predictions to {LOG_FILE}.\n")

    return upcoming


def grade_logged_predictions(df: pd.DataFrame) -> None:
    if not LOG_FILE.exists():
        print("No predictions_log.csv found yet to grade.")
        return

    logged = pd.read_csv(LOG_FILE)
    finished = df.dropna(subset=["home_score", "away_score"])[
        ["game_id", "home_score", "away_score"]
    ].copy()

    merged = logged.merge(finished, on="game_id", how="inner")
    if merged.empty:
        print("No logged predictions have finished yet.")
        return

    actuals = (merged["home_score"] > merged["away_score"]).astype(int)
    probs = merged["home_win_prob"]
    preds = (probs >= 0.5).astype(int)

    acc = round(accuracy_score(actuals, preds) * 100, 2)
    brier = round(brier_score_loss(actuals, probs), 4)

    print(f"=== Live Future Test Results ({len(merged)} finished games) ===")
    print(f"Accuracy: {acc}% ({int((preds == actuals).sum())}/{len(merged)})")
    if actuals.nunique() > 1:
        print(f"Log Loss: {round(log_loss(actuals, probs), 4)}")
    print(f"Brier:    {brier}")


if __name__ == "__main__":
    df = prepare_dataframe(DATA_FILE)
    predict_upcoming_games(df, days_ahead=1, log_predictions=True)
    grade_logged_predictions(df)