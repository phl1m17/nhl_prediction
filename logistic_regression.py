from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path("nhl_25-27.csv")
MODEL_FILE = Path("nhl_model.joblib")

FEATURE_COLS = [
    "pre_elo_diff",
    "rest_diff",
    "b2b_diff",
    "sog_form_diff",
    "gd_form_diff",
    "goalie_sv_diff",
]


def prepare_dataframe(csv_path: Path = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.sort_values(["date", "game_id"]).reset_index(drop=True)
    df["season"] = df["season"].astype(str)

    df["pre_elo_diff"] = df["home_pre_elo"] - df["away_pre_elo"]
    df["eff_elo_diff"] = df["home_eff_elo"] - df["away_eff_elo"]
    df["rest_diff"] = df["home_rest"] - df["away_rest"]
    df["b2b_diff"] = df["home_b2b"] - df["away_b2b"]
    df["sog_form_diff"] = df["home_sog_diff"] - df["away_sog_diff"]
    df["gd_form_diff"] = df["home_gd_diff"] - df["away_gd_diff"]
    df["goalie_sv_diff"] = df["home_goalie_sv"] - df["away_goalie_sv"]

    return df


def evaluate_model(
    train_base: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    step_size: int = 100,
    c_value: float = 1.0,
) -> dict:
    all_actuals = []
    all_probs = []
    all_preds = []

    for start in range(0, len(eval_df), step_size):
        end = min(start + step_size, len(eval_df))

        train_df = pd.concat(
            [train_base, eval_df.iloc[:start]], ignore_index=True
        )
        test_df = eval_df.iloc[start:end]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[feature_cols])
        X_test = scaler.transform(test_df[feature_cols])

        model = LogisticRegression(C=c_value, max_iter=1000)
        model.fit(X_train, train_df["match_outcome"])

        probs = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)

        all_actuals.extend(test_df["match_outcome"].tolist())
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())

    return {
        "Accuracy": round(accuracy_score(all_actuals, all_preds) * 100, 2),
        "Log Loss": round(log_loss(all_actuals, all_probs), 4),
        "Brier": round(brier_score_loss(all_actuals, all_probs), 4),
    }


def compare_models(
    df: pd.DataFrame,
    train_season: str = "20252026",
    eval_season: str = "20262027",
    step_size: int = 100,
) -> None:
    played = df.dropna(
        subset=["home_score", "away_score"] + FEATURE_COLS
    ).copy()
    played["match_outcome"] = (
        played["home_score"] > played["away_score"]
    ).astype(int)

    train_base = played[played["season"] == train_season].reset_index(drop=True)
    eval_df = played[played["season"] == eval_season].reset_index(drop=True)

    feature_sets = {
        "Pre Elo only": ["pre_elo_diff"],
        "Elo + Rest + B2B + Form": [
            "pre_elo_diff",
            "rest_diff",
            "b2b_diff",
            "sog_form_diff",
            "gd_form_diff",
        ],
        "Elo + Rest + B2B + Form + Goalie": FEATURE_COLS,
    }
    c_values = [2.0, 1.0, 0.25, 0.1]

    rows = []
    for name, cols in feature_sets.items():
        for c in c_values:
            metrics = evaluate_model(
                train_base,
                eval_df,
                cols,
                step_size=step_size,
                c_value=c,
            )
            rows.append(
                {
                    "Feature Set": name,
                    "C": c,
                    **metrics,
                }
            )

    results_df = pd.DataFrame(rows).sort_values("Log Loss")
    print(
        f"Train season ({train_season}): {len(train_base)} games | "
        f"OOS eval season ({eval_season}): {len(eval_df)} games\n"
    )
    print(results_df.to_string(index=False))
    print()


def train_and_save_model(
    df: pd.DataFrame, c_value: float = 1.0
) -> Pipeline:
    played = df.dropna(
        subset=["home_score", "away_score"] + FEATURE_COLS
    ).copy()
    played["match_outcome"] = (
        played["home_score"] > played["away_score"]
    ).astype(int)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=c_value, max_iter=1000)),
        ]
    )
    pipeline.fit(played[FEATURE_COLS], played["match_outcome"])

    joblib.dump(pipeline, MODEL_FILE)
    print(f"Saved model trained on {len(played)} games to {MODEL_FILE}.")
    return pipeline


if __name__ == "__main__":
    df = prepare_dataframe(DATA_FILE)
    compare_models(
        df,
        train_season="20252026",
        eval_season="20262027",
        step_size=100,
    )
    train_and_save_model(df, c_value=1.0)