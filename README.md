# NHL Game Predictor

A machine learning pipeline that predicts NHL regular-season game outcomes using Elo ratings, rest/back-to-back schedules, rolling team form, and individual starting goalie save percentages.

Built with `nhlpy`, `pandas`, and `scikit-learn`, achieving **60.17% out-of-sample accuracy** and **0.6537 Log Loss** across 575 games in the 2026–27 season.

---

## Project Structure

```text
.
├── get_schedule.py          # Fetch NHL data and calculate elo
├── logical_regression.py    # Runs out-of-sample backtest, trains and saves final model
├── predict_games.py         # Loads saved model, predicts upcoming games
├── nhl_25-27.csv            # Generated dataset (2025–26 + 2026–27 seasons)
├── game_stats_cache.json    # Local cache for team game_story API responses
├── goalie_stats_cache.json  # Local cache for goalie boxscore API responses
├── nhl_model.joblib         # Saved scikit-learn Pipeline (StandardScaler + LogisticRegression)
└── predictions_log.csv      # Locked-in pre-game predictions for live tracking
```

---

## Features

All features are computed strictly **pre-game** (no data leakage) and expressed as **Home minus Away** differentials:

* **Elo Rating (`pre_elo_diff`)**: Margin-of-victory adjusted Elo carried across seasons with 30% mean regression between seasons and regulation vs. OT/SO outcome weighting.
* **Rest & Fatigue (`rest_diff`, `b2b_diff`)**: Days of rest (capped at 4) and back-to-back flags for each team.
* **Rolling 10-Game Form (`sog_form_diff`, `gd_form_diff`)**: Rolling 10-game Shots on Goal differential and Goal differential.
* **Goalie Matchup (`goalie_sv_diff`)**: Individual starting goalie's rolling 10-start Save %, shrunk toward league average (`0.905` with a 150-shot prior). For unplayed games, projects the expected starter using each team's recent tandem rotation and back-to-back switching logic.

---

## Model Performance

Evaluated using an expanding-window out-of-sample backtest (trained on all 1,312 games of `20252026`, tested in 100-game steps across 575 played games of `20262027`):

| Feature Set | C | Accuracy | Log Loss | Brier |
| :--- | :---: | :---: | :---: | :---: |
| **Elo + Rest + B2B + Form + Goalie** | **1.00** | **60.00%** | **0.6537** | **0.2312** |
| **Elo + Rest + B2B + Form + Goalie** | **0.25** | **60.17%** | **0.6539** | **0.2312** |
| Elo + Rest + B2B + Form | 1.00 | 59.48% | 0.6546 | 0.2316 |
| Pre Elo only | 1.00 | 59.48% | 0.6747 | 0.2408 |

---

## Setup & Installation

### Prerequisites

* **Python 3.10+**
* `pip`

### 1. Clone the Repository

```bash
git clone https://github.com/phl1m17/nhl_prediction.git
cd nhl_prediction
```

### 2. Install Dependencies

```bash
pip install nhl-api-py pandas scikit-learn joblib
```

---

## Usage

### 1. Fetch & Update Data
Downloads schedules, boxscores, and game stories, builds all features, and writes `nhl_25-27.csv`.

> **Note:** The first run fetches historical game stats for both seasons and takes a few minutes. All subsequent runs use `game_stats_cache.json` and `goalie_stats_cache.json` to only fetch newly finished games, completing in a few seconds.

```bash
python get_schedule.py
```

### 2. Backtest, Train & Save Model
Evaluates feature sets and regularization (`C`) values out-of-sample, then trains the final `StandardScaler` + `LogisticRegression` pipeline on all played games and saves it to `nhl_model.joblib`:

```bash
python logistic_regression.py
```

### 3. Predict Upcoming Games & Grade Live Results
Loads `nhl_model.joblib`, prints win probabilities and fair American moneyline odds for upcoming games, logs picks to `predictions_log.csv`, and grades any previously logged games that have finished:

```bash
python predict_games.py
```

---

## Daily Workflow

1. Run `python get_schedule.py` to pull last night's final scores and update rolling features.
2. Run `python logical_regression.py` to retrain and save the updated `nhl_model.joblib`.
3. Run `python predict_games.py` to grade yesterday's picks and generate today's predictions.
