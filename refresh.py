"""Prize Pick Pros dashboard. Based on the NBA project by Samuel Scott and Yubi Joy Quinzon."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

STATS = ["points", "numMinutes", "fieldGoalsAttempted", "freeThrowsAttempted"]
COLS = STATS + "gameId personId gameDateTimeEst firstName lastName playerteamName opponentteamName gameType".split()
FEATURES = ["points5", "points20", "minutes10", "attempts10", "freeThrows10"]
WINDOWS = list(zip(FEATURES, [STATS[0], *STATS], [5, 20, 10, 10, 10]))


def load_games(source):
    parts = []
    for chunk in pd.read_csv(source, usecols=COLS, chunksize=100000, low_memory=False):
        dates = chunk.gameDateTimeEst.str[:10]
        keep = dates.ge("2018-07-01") & chunk.gameType.isin(["Regular Season", "Playoffs", "Play-in Tournament", "Play-In", "Emirates NBA Cup", "NBA Cup", "in-season-knockout"])
        if keep.any():
            parts.append(chunk.loc[keep].copy())
    games = pd.concat(parts, ignore_index=True)
    games["date"] = pd.to_datetime(games.gameDateTimeEst.str[:10], errors="coerce")
    for col in STATS:
        games[col] = pd.to_numeric(games[col], errors="coerce")
    games = games.dropna(subset=COLS + ["date"])
    games = games.loc[(games[STATS] >= 0).all(axis=1) & games.numMinutes.gt(0)]
    return games.drop_duplicates(["personId", "gameId"]).sort_values(["date", "gameId", "personId"]).reset_index(drop=True)


def build(games):
    group = games.groupby("personId", sort=False)
    for name, stat, window in WINDOWS:
        games[name] = group[stat].transform(lambda s: s.shift().rolling(window, min_periods=5).mean())
    eligible = games.dropna(subset=FEATURES).copy()
    last = games.date.max()
    # Fit on earlier seasons, estimate error distributions on the next year,
    # then score a separate, later 120-day period without refitting.
    test_start = last - pd.Timedelta(days=119)
    cal_start = test_start - pd.Timedelta(days=365)
    train = eligible.date.lt(cal_start)
    cal = eligible.date.ge(cal_start) & eligible.date.lt(test_start)
    test = eligible.date.ge(test_start)
    if min(train.sum(), cal.sum(), test.sum()) < 500:
        raise ValueError("Insufficient observations for chronological validation")
    teams = sorted(games.loc[games.date.ge(last - pd.Timedelta(days=200)), "playerteamName"].unique())
    indicators = pd.get_dummies(eligible.opponentteamName).reindex(columns=teams, fill_value=False)
    x = np.column_stack([eligible[FEATURES], indicators])
    model = Ridge(alpha=100).fit(x[train], eligible.loc[train, "points"])
    pred = model.predict(x)
    # Empirical error samples within scoring bands capture different spreads for stars and reserves.
    bounds = [6, 12, 18, 24]
    bands = np.searchsorted(bounds, pred, side="right")
    err = eligible.points.to_numpy() - pred
    distributions = []
    for band in range(len(bounds) + 1):
        pool = err[cal & (bands == band)]
        if len(pool) < 100:
            pool = err[cal]
        distributions.append(np.quantile(pool, (np.arange(1000) + .5) / 1000).round(4))
    scores = {}
    for line in (10.5, 15.5, 20.5, 23.5, 30.5):
        p = np.zeros(test.sum())
        for band, dist in enumerate(distributions):
            mask = bands[test] == band
            p[mask] = 1 - np.searchsorted(dist, line - pred[test][mask], side="right") / len(dist)
        truth = eligible.loc[test, "points"].gt(line)
        baseline = eligible.loc[train, "points"].gt(line).mean()
        scores[str(line)] = [round(np.mean((p-truth.astype(float))**2), 4),
                             round(np.mean((baseline-truth.astype(float))**2), 4)]
    players = []
    for pid, rows in group:
        latest = rows.iloc[-1]
        if latest.date < last - pd.Timedelta(days=120) or len(rows) < 5:
            continue
        inputs = [rows[stat].tail(window).mean() for _, stat, window in WINDOWS]
        base = model.intercept_ + model.coef_[:len(inputs)] @ inputs
        recent = rows.tail(10).iloc[::-1]
        history = [[r.date.date().isoformat(), r.opponentteamName, int(r.points), round(r.numMinutes, 1)]
                   for r in recent.itertuples()]
        meetings = rows.loc[rows.date.ge(last - pd.Timedelta(days=730))].groupby("opponentteamName").points
        players.append(dict(id=int(pid), name=f"{latest.firstName} {latest.lastName}", team=latest.playerteamName,
                            base=round(base, 4), games=history,
                            meetings={k: v.astype(int).tolist() for k, v in meetings}))
    return dict(schema=1, through=last.date().isoformat(), teams=dict(zip(teams, model.coef_[len(FEATURES):].round(4))),
                bands=bounds, errors=[d.tolist() for d in distributions], players=sorted(players, key=lambda p:p["name"]),
                validation=dict(start=test_start.date().isoformat(), games=int(test.sum()), brier=scores))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path, help="Kaggle archive or PlayerStatistics.csv")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.input.suffix == ".zip":
        with ZipFile(args.input) as archive, archive.open("PlayerStatistics.csv") as csv:
            games = load_games(csv)
    else:
        games = load_games(args.input)
    result = build(games)
    if len(result["teams"]) != 30 or not result["players"]:
        raise ValueError("Incomplete snapshot")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and json.loads(args.output.read_text())["through"] > result["through"]:
        raise ValueError("Refusing to replace newer data")
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, args.output)
    print(result["through"], len(result["players"]), "players", result["validation"])


if __name__ == "__main__":
    main()
