from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date
import json
import math
from pathlib import Path
import time
from nhlpy import NHLClient

STATS_CACHE_FILE = Path("game_stats_cache.json")
GOALIE_CACHE_FILE = Path("goalie_stats_cache.json")


def _is_played(game: dict) -> bool:
    return game.get("home_score") not in ("", None) and game.get(
        "away_score"
    ) not in ("", None)


def load_json_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_json_cache(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def create_schedule(client: NHLClient, szn: str = "20262027") -> list[dict]:
    print(f"Fetching schedule for {szn}...")
    team_abbr = [team["abbr"] for team in client.teams.teams()]
    full_league_schedule: dict[int, dict] = {}

    def fetch_team_sched(abbr: str) -> dict:
        return client.schedule.team_season_schedule(team_abbr=abbr, season=szn)

    with ThreadPoolExecutor(max_workers=10) as executor:
        schedules = executor.map(fetch_team_sched, team_abbr)

    for team_sched in schedules:
        for game in team_sched.get("games", []):
            game_id = int(game["id"])
            if game.get("gameType") != 2 or game_id in full_league_schedule:
                continue

            home_team = game.get("homeTeam", {})
            away_team = game.get("awayTeam", {})
            period_desc = game.get("periodDescriptor") or {}

            full_league_schedule[game_id] = {
                "season": szn,
                "game_id": game_id,
                "date": game.get("gameDate", ""),
                "home": home_team.get("abbrev", ""),
                "away": away_team.get("abbrev", ""),
                "home_score": home_team.get("score", ""),
                "away_score": away_team.get("score", ""),
                "win_type": period_desc.get("periodType", ""),
            }

    games = sorted(
        full_league_schedule.values(),
        key=lambda g: (g["date"], g["game_id"]),
    )
    print(f"Found {len(games)} regular season games for {szn}.")
    return games


def get_game_box_counts(
    client: NHLClient, gameid: int
) -> tuple[int, int, int, int, int, int]:
    story = client.game_center.game_story(game_id=int(gameid))
    team_stats = story.get("summary", {}).get("teamGameStats", [])

    pp_stat = next(
        (s for s in team_stats if s.get("category") == "powerPlay"),
        {"homeValue": "0/0", "awayValue": "0/0"},
    )
    home_ppg, home_ppo = map(int, str(pp_stat["homeValue"]).split("/"))
    away_ppg, away_ppo = map(int, str(pp_stat["awayValue"]).split("/"))

    sog_stat = next(
        (s for s in team_stats if s.get("category") == "sog"),
        {"homeValue": 0, "awayValue": 0},
    )
    home_sog = int(sog_stat.get("homeValue", 0) or 0)
    away_sog = int(sog_stat.get("awayValue", 0) or 0)

    return home_ppg, home_ppo, away_ppg, away_ppo, home_sog, away_sog


def _extract_starter_info(goalies: list[dict]) -> tuple[int, int, int]:
    if not goalies:
        return 0, 0, 0

    starter = next((g for g in goalies if g.get("starter")), None)
    if starter is None:
        starter = goalies[0]

    gid = int(starter.get("playerId", 0) or 0)
    save_shots = starter.get("saveShotsAgainst")
    if isinstance(save_shots, str) and "/" in save_shots:
        saves_str, shots_str = save_shots.split("/", 1)
        return gid, int(saves_str), int(shots_str)

    saves = int(starter.get("saves", 0) or 0)
    shots = int(starter.get("shotsAgainst", 0) or 0)
    return gid, saves, shots


def get_game_goalie_counts(
    client: NHLClient, gameid: int
) -> tuple[int, int, int, int, int, int]:
    box = client.game_center.boxscore(game_id=int(gameid))
    p_stats = box.get("playerByGameStats", {})
    home_goalies = p_stats.get("homeTeam", {}).get("goalies", [])
    away_goalies = p_stats.get("awayTeam", {}).get("goalies", [])

    h_id, h_sv, h_sa = _extract_starter_info(home_goalies)
    a_id, a_sv, a_sa = _extract_starter_info(away_goalies)
    return h_id, h_sv, h_sa, a_id, a_sv, a_sa


def fetch_all_game_stats(
    client: NHLClient,
    games: list[dict],
    max_workers: int = 10,
    failed_ids: list[int] | None = None,
) -> dict[int, tuple[int, int, int, int, int, int]]:
    played_ids = [int(g["game_id"]) for g in games if _is_played(g)]
    raw_cache = load_json_cache(STATS_CACHE_FILE)
    results = {int(k): tuple(v) for k, v in raw_cache.items()}
    missing_ids = [gid for gid in played_ids if gid not in results]

    season_label = games[0]["season"] if games else "unknown"
    print(
        f"[{season_label} stats] {len(played_ids) - len(missing_ids)} cached, "
        f"{len(missing_ids)} to fetch..."
    )

    if not missing_ids:
        return results

    def fetch_one(
        gid: int,
    ) -> tuple[int, tuple[int, int, int, int, int, int], bool]:
        for attempt in range(3):
            try:
                return gid, get_game_box_counts(client, gid), False
            except Exception:
                if attempt == 2:
                    return gid, (0, 0, 0, 0, 0, 0), True
                time.sleep(0.5 * (attempt + 1))
        return gid, (0, 0, 0, 0, 0, 0), True

    failures: list[int] = []
    completed = 0
    total = len(missing_ids)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_one, gid) for gid in missing_ids]
        for future in as_completed(futures):
            gid, counts, failed = future.result()
            completed += 1
            results[gid] = counts
            if failed:
                failures.append(gid)

            if completed % 50 == 0 or completed == total:
                print(
                    f"[{season_label} stats] Fetched {completed}/{total} games..."
                )
                save_json_cache(
                    STATS_CACHE_FILE,
                    {str(k): list(v) for k, v in results.items()},
                )

    if failed_ids is not None:
        failed_ids.extend(failures)

    return results


def fetch_all_goalie_stats(
    client: NHLClient,
    games: list[dict],
    max_workers: int = 10,
    failed_ids: list[int] | None = None,
) -> dict[int, tuple[int, int, int, int, int, int]]:
    played_ids = [int(g["game_id"]) for g in games if _is_played(g)]
    raw_cache = load_json_cache(GOALIE_CACHE_FILE)
    results = {int(k): tuple(v) for k, v in raw_cache.items()}
    missing_ids = [gid for gid in played_ids if gid not in results]

    season_label = games[0]["season"] if games else "unknown"
    print(
        f"[{season_label} goalies] {len(played_ids) - len(missing_ids)} cached, "
        f"{len(missing_ids)} to fetch..."
    )

    if not missing_ids:
        return results

    def fetch_one(
        gid: int,
    ) -> tuple[int, tuple[int, int, int, int, int, int], bool]:
        for attempt in range(3):
            try:
                return gid, get_game_goalie_counts(client, gid), False
            except Exception:
                if attempt == 2:
                    return gid, (0, 0, 0, 0, 0, 0), True
                time.sleep(0.5 * (attempt + 1))
        return gid, (0, 0, 0, 0, 0, 0), True

    failures: list[int] = []
    completed = 0
    total = len(missing_ids)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_one, gid) for gid in missing_ids]
        for future in as_completed(futures):
            gid, counts, failed = future.result()
            completed += 1
            results[gid] = counts
            if failed:
                failures.append(gid)

            if completed % 50 == 0 or completed == total:
                print(
                    f"[{season_label} goalies] Fetched {completed}/{total} games..."
                )
                save_json_cache(
                    GOALIE_CACHE_FILE,
                    {str(k): list(v) for k, v in results.items()},
                )

    if failed_ids is not None:
        failed_ids.extend(failures)

    return results


def summarize_special_teams(games: deque) -> dict:
    if len(games) == 0:
        return {"pp_pct": None, "pk_pct": None}

    tot_ppg = sum(g["ppg"] for g in games)
    tot_ppo = sum(g["ppo"] for g in games)
    tot_ppga = sum(g["ppga"] for g in games)
    tot_ppoa = sum(g["ppoa"] for g in games)

    pp_pct = round((tot_ppg / tot_ppo) * 100.0, 2) if tot_ppo > 0 else None
    pk_pct = (
        round((1.0 - (tot_ppga / tot_ppoa)) * 100.0, 3)
        if tot_ppoa > 0
        else None
    )

    return {"pp_pct": pp_pct, "pk_pct": pk_pct}


def add_rest_features(games: list[dict], rest_cap: int = 4) -> list[dict]:
    ordered = sorted(
        games, key=lambda g: (g.get("date", ""), int(g["game_id"]))
    )
    last_game_date: dict[str, date] = {}

    for game in ordered:
        home, away = game["home"], game["away"]
        game_date = date.fromisoformat(game["date"])

        def get_rest(team: str) -> tuple[int, int]:
            prev = last_game_date.get(team)
            if prev is None:
                return rest_cap, 0
            days_off = max((game_date - prev).days - 1, 0)
            is_b2b = 1 if days_off == 0 else 0
            return min(days_off, rest_cap), is_b2b

        home_rest, home_b2b = get_rest(home)
        away_rest, away_b2b = get_rest(away)

        game.update(
            {
                "home_rest": home_rest,
                "away_rest": away_rest,
                "home_b2b": home_b2b,
                "away_b2b": away_b2b,
            }
        )

        if _is_played(game):
            last_game_date[home] = game_date
            last_game_date[away] = game_date

    return ordered


def add_team_form_features(
    client: NHLClient,
    games: list[dict],
    st_window: int | None = None,
    form_window: int = 10,
    failed_ids: list[int] | None = None,
) -> list[dict]:
    ordered = sorted(
        games, key=lambda g: (g.get("date", ""), int(g["game_id"]))
    )
    stat_cache = fetch_all_game_stats(
        client, ordered, max_workers=10, failed_ids=failed_ids
    )
    st_history: dict[str, deque] = {}
    form_history: dict[str, deque] = {}

    for game in ordered:
        game_id = int(game["game_id"])
        home, away = game["home"], game["away"]

        home_st_hist = st_history.setdefault(home, deque(maxlen=st_window))
        away_st_hist = st_history.setdefault(away, deque(maxlen=st_window))

        home_form_hist = form_history.setdefault(
            home, deque(maxlen=form_window)
        )
        away_form_hist = form_history.setdefault(
            away, deque(maxlen=form_window)
        )

        home_st = summarize_special_teams(home_st_hist)
        away_st = summarize_special_teams(away_st_hist)

        home_sog_diff = (
            round(
                sum(x["sog_diff"] for x in home_form_hist)
                / len(home_form_hist),
                3,
            )
            if home_form_hist
            else 0.0
        )
        away_sog_diff = (
            round(
                sum(x["sog_diff"] for x in away_form_hist)
                / len(away_form_hist),
                3,
            )
            if away_form_hist
            else 0.0
        )
        home_gd_diff = (
            round(
                sum(x["gd"] for x in home_form_hist) / len(home_form_hist),
                3,
            )
            if home_form_hist
            else 0.0
        )
        away_gd_diff = (
            round(
                sum(x["gd"] for x in away_form_hist) / len(away_form_hist),
                3,
            )
            if away_form_hist
            else 0.0
        )

        game.update(
            {
                "home_pp": home_st["pp_pct"],
                "home_pk": home_st["pk_pct"],
                "away_pp": away_st["pp_pct"],
                "away_pk": away_st["pk_pct"],
                "home_sog_diff": home_sog_diff,
                "away_sog_diff": away_sog_diff,
                "home_gd_diff": home_gd_diff,
                "away_gd_diff": away_gd_diff,
            }
        )

        if not _is_played(game):
            continue

        (
            home_ppg,
            home_ppo,
            away_ppg,
            away_ppo,
            home_sog,
            away_sog,
        ) = stat_cache[game_id]
        hs, a_s = int(game["home_score"]), int(game["away_score"])

        home_st_hist.append(
            {
                "ppg": home_ppg,
                "ppo": home_ppo,
                "ppga": away_ppg,
                "ppoa": away_ppo,
            }
        )
        away_st_hist.append(
            {
                "ppg": away_ppg,
                "ppo": away_ppo,
                "ppga": home_ppg,
                "ppoa": home_ppo,
            }
        )
        home_form_hist.append(
            {
                "sog_diff": home_sog - away_sog,
                "gd": hs - a_s,
            }
        )
        away_form_hist.append(
            {
                "sog_diff": away_sog - home_sog,
                "gd": a_s - hs,
            }
        )

    return ordered


def add_goalie_features(
    client: NHLClient,
    all_games: list[dict],
    goalie_window: int = 10,
    team_rotation_window: int = 9,
    prior_sv_pct: float = 0.905,
    prior_shots: float = 150.0,
    failed_ids: list[int] | None = None,
) -> list[dict]:
    ordered = sorted(
        all_games, key=lambda g: (g.get("date", ""), int(g["game_id"]))
    )
    goalie_cache = fetch_all_goalie_stats(
        client, ordered, max_workers=10, failed_ids=failed_ids
    )

    goalie_hist: dict[int, deque] = {}
    team_starters: dict[str, deque] = {}

    def get_goalie_sv_pct(goalie_id: int) -> float:
        hist = goalie_hist.get(goalie_id)
        if not hist:
            return prior_sv_pct
        tot_sv = sum(x[0] for x in hist)
        tot_sa = sum(x[1] for x in hist)
        return round(
            (tot_sv + prior_sv_pct * prior_shots) / (tot_sa + prior_shots), 4
        )

    def estimate_unplayed_sv_pct(team: str, is_b2b: int) -> float:
        recent = team_starters.get(team)
        if not recent:
            return prior_sv_pct

        counts = Counter(recent)
        last_starter = recent[-1]

        if is_b2b == 1 and len(counts) > 1:
            others = [g for g in counts if g != last_starter]
            other_total = sum(counts[g] for g in others)
            return round(
                sum(
                    get_goalie_sv_pct(g) * (counts[g] / other_total)
                    for g in others
                ),
                4,
            )


        total_starts = sum(counts.values())
        return round(
            sum(
                get_goalie_sv_pct(g) * (cnt / total_starts)
                for g, cnt in counts.items()
            ),
            4,
        )

    for game in ordered:
        game_id = int(game["game_id"])
        home, away = game["home"], game["away"]

        if _is_played(game) and game_id in goalie_cache:
            h_id, h_sv, h_sa, a_id, a_sv, a_sa = goalie_cache[game_id]

            game["home_goalie_id"] = h_id
            game["away_goalie_id"] = a_id
            game["home_goalie_sv"] = (
                get_goalie_sv_pct(h_id) if h_id else prior_sv_pct
            )
            game["away_goalie_sv"] = (
                get_goalie_sv_pct(a_id) if a_id else prior_sv_pct
            )

            if h_id and h_sa > 0:
                goalie_hist.setdefault(h_id, deque(maxlen=goalie_window)).append(
                    (h_sv, h_sa)
                )
                team_starters.setdefault(
                    home, deque(maxlen=team_rotation_window)
                ).append(h_id)
            if a_id and a_sa > 0:
                goalie_hist.setdefault(a_id, deque(maxlen=goalie_window)).append(
                    (a_sv, a_sa)
                )
                team_starters.setdefault(
                    away, deque(maxlen=team_rotation_window)
                ).append(a_id)
        else:
            game["home_goalie_id"] = 0
            game["away_goalie_id"] = 0
            game["home_goalie_sv"] = estimate_unplayed_sv_pct(
                home, int(game.get("home_b2b", 0))
            )
            game["away_goalie_sv"] = estimate_unplayed_sv_pct(
                away, int(game.get("away_b2b", 0))
            )

    return ordered


def add_elo(
    prev_szn: list[dict],
    curr_szn: list[dict],
    home_ice: float = 35.0,
    rest_weight: float = 8.0,
    rest_cap: int = 3,
    b2b_penalty: float = 20.0,
    st_weight: float = 0.75,
    st_cap_elo: float = 25.0,
    min_st_samples: int = 10,
) -> tuple[list[dict], list[dict]]:
    def regression_elo(team_elo: dict[str, float]) -> dict[str, float]:
        return {
            team: round((elo * 0.70) + (1500.0 * 0.30), 3)
            for team, elo in team_elo.items()
        }

    def probability(rating1: float, rating2: float) -> float:
        return 1.0 / (1.0 + math.pow(10.0, (rating2 - rating1) / 400.0))

    def rest_adjustment(game: dict, side: str) -> float:
        rest = game.get(f"{side}_rest")
        b2b = game.get(f"{side}_b2b", 0)
        if rest is None:
            return 0.0
        capped_rest = max(min(int(rest), rest_cap), 0)
        adj = capped_rest * rest_weight
        if int(b2b) == 1:
            adj -= b2b_penalty
        return adj

    def special_teams_adjustment(game: dict, games_played: int) -> float:
        if games_played < min_st_samples:
            return 0.0

        h_pp = game.get("home_pp")
        h_pk = game.get("home_pk")
        a_pp = game.get("away_pp")
        a_pk = game.get("away_pk")
        if None in (h_pp, h_pk, a_pp, a_pk):
            return 0.0

        pp_net_diff = (h_pp - a_pk) - (a_pp - h_pk)
        raw_shift = pp_net_diff * st_weight
        return max(min(raw_shift, st_cap_elo), -st_cap_elo)

    def calc_elo(
        szn: list[dict],
        team_elo: dict[str, float],
    ) -> dict[str, float]:
        ordered = sorted(
            szn, key=lambda g: (g.get("date", ""), int(g["game_id"]))
        )
        team_games_played: dict[str, int] = {}

        for game in ordered:
            home, away = game["home"], game["away"]
            team_elo.setdefault(home, 1500.0)
            team_elo.setdefault(away, 1500.0)

            home_pre = team_elo[home]
            away_pre = team_elo[away]

            home_rest_adj = rest_adjustment(game, "home")
            away_rest_adj = rest_adjustment(game, "away")

            played_so_far = min(
                team_games_played.get(home, 0),
                team_games_played.get(away, 0),
            )
            st_shift = special_teams_adjustment(game, played_so_far)

            home_eff = home_pre + home_ice + home_rest_adj + (st_shift / 2.0)
            away_eff = away_pre + away_rest_adj - (st_shift / 2.0)

            game["home_pre_elo"] = home_pre
            game["away_pre_elo"] = away_pre
            game["home_eff_elo"] = round(home_eff, 3)
            game["away_eff_elo"] = round(away_eff, 3)

            if not _is_played(game):
                continue

            hs, a_s = int(game["home_score"]), int(game["away_score"])
            win_type = (game.get("win_type") or "REG").upper()

            if win_type == "REG":
                home_outcome = 1.0 if hs > a_s else 0.0
            elif win_type in {"OT", "SO"}:
                home_outcome = 0.75 if hs > a_s else 0.25
            else:
                continue

            prob_home = probability(home_eff, away_eff)
            prob_away = 1.0 - prob_home

            margin = max(abs(hs - a_s), 1)
            multiplier = 0.6686 * math.log(margin) + 0.8048

            team_elo[home] = round(
                home_pre + 30.0 * multiplier * (home_outcome - prob_home), 3
            )
            team_elo[away] = round(
                away_pre
                + 30.0 * multiplier * ((1.0 - home_outcome) - prob_away),
                3,
            )

            team_games_played[home] = team_games_played.get(home, 0) + 1
            team_games_played[away] = team_games_played.get(away, 0) + 1

        return team_elo

    elos = calc_elo(prev_szn, {})
    elos = regression_elo(elos)
    calc_elo(curr_szn, elos)

    prev_sorted = sorted(
        prev_szn, key=lambda g: (g.get("date", ""), int(g["game_id"]))
    )
    curr_sorted = sorted(
        curr_szn, key=lambda g: (g.get("date", ""), int(g["game_id"]))
    )
    return prev_sorted, curr_sorted


def save_to_csv(games: list[dict], filename: str) -> None:
    if not games:
        return

    filepath = f"{filename}.csv"
    csv_cols = [
        "season",
        "game_id",
        "date",
        "home",
        "away",
        "home_score",
        "away_score",
        "win_type",
        "home_pre_elo",
        "away_pre_elo",
        "home_eff_elo",
        "away_eff_elo",
        "home_rest",
        "away_rest",
        "home_b2b",
        "away_b2b",
        "home_pp",
        "home_pk",
        "away_pp",
        "away_pk",
        "home_sog_diff",
        "away_sog_diff",
        "home_gd_diff",
        "away_gd_diff",
        "home_goalie_id",
        "away_goalie_id",
        "home_goalie_sv",
        "away_goalie_sv",
    ]

    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(games)

    print(f"Done. Wrote {len(games)} rows to {filepath}.")


if __name__ == "__main__":
    client = NHLClient()
    failed_ids: list[int] = []

    prev_szn = create_schedule(client, "20252026")
    curr_szn = create_schedule(client, "20262027")

    prev_szn = add_rest_features(prev_szn)
    curr_szn = add_rest_features(curr_szn)

    prev_szn = add_team_form_features(
        client,
        prev_szn,
        st_window=None,
        form_window=10,
        failed_ids=failed_ids,
    )
    curr_szn = add_team_form_features(
        client,
        curr_szn,
        st_window=None,
        form_window=10,
        failed_ids=failed_ids,
    )

    prev_szn, curr_szn = add_elo(prev_szn, curr_szn)

    all_games = add_goalie_features(
        client,
        prev_szn + curr_szn,
        goalie_window=10,
        team_rotation_window=9,
        failed_ids=failed_ids,
    )

    save_to_csv(all_games, "nhl_25-27")
    if failed_ids:
        print(f"Failed game IDs: {failed_ids}")