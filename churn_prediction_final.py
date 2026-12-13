"""XGBoost sur quatre dates, avec 24 essais Optuna.

Lancer depuis la racine du dossier, a cote des Parquet.
"""

from pathlib import Path

import duckdb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

DATES = ["2018-10-15", "2018-10-22", "2018-10-29", "2018-11-06"]
LATEST = pd.Timestamp(DATES[-1])
db = duckdb.connect(config={"threads": 3, "memory_limit": "1500MB"})
PAGES = {
    "songs": "NextSong", "likes": "Thumbs Up", "dislikes": "Thumbs Down",
    "adverts": "Roll Advert", "playlist": "Add to Playlist", "friends": "Add Friend",
    "downgrade": "Downgrade", "submit_downgrade": "Submit Downgrade",
    "upgrade": "Submit Upgrade", "help_page": "Help", "errors": "Error",
    "home": "Home", "logout": "Logout", "settings": "Settings",
}

def snapshots(path, dates, labeled):
    values = ", ".join(f"(TIMESTAMP '{date}')" for date in dates)
    page_counts = ", ".join(
        f"count(*) FILTER(WHERE page = '{page}') AS {name}"
        for name, page in PAGES.items()
    )
    label_join = "JOIN labels USING (userId)" if labeled else ""
    target = ", CAST(churn >= cutoff AND churn < cutoff + INTERVAL 14 DAY AS INT) AS target" if labeled else ""
    target = target.replace("CAST(churn >= cutoff AND churn < cutoff + INTERVAL 14 DAY AS INT)",
                            "CAST(coalesce(churn >= cutoff AND churn < cutoff + INTERVAL 14 DAY, false) AS INT)")
    eligible = "WHERE churn IS NULL OR churn >= cutoff" if labeled else ""
    cte_labels = f"""labels AS (
        SELECT userId, min(time) FILTER (WHERE page='Cancellation Confirmation') AS churn
        FROM read_parquet('{path}') GROUP BY userId
    ),""" if labeled else ""
    result = db.execute(f"""
        WITH {cte_labels}
        cutoff_dates(cutoff) AS (VALUES {values}),
        history AS (
            SELECT userId, cutoff, count(*) AS events,
                count(DISTINCT sessionId) AS sessions,
                count(DISTINCT CAST(time AS DATE)) AS active_days,
                count(DISTINCT artist) FILTER(WHERE page='NextSong') AS artists,
                date_diff('second', max(time), cutoff) / 86400.0 AS recency,
                date_diff('second', min(time), cutoff) / 86400.0 AS observed_days,
                date_diff('second', min(registration), cutoff) / 86400.0 AS tenure,
                count(*) FILTER(WHERE level='paid') AS paid_events,
                CAST(arg_max(level,time)='paid' AS INT) AS latest_paid,
                avg(length) FILTER(WHERE page='NextSong') AS mean_song_length,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY) AS week1,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 14 DAY
                                  AND time < cutoff - INTERVAL 7 DAY) AS week2,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 2 DAY) AS last2,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY AND page='NextSong') AS recent_songs,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY AND page='Thumbs Down') AS recent_dislikes,
                count(DISTINCT sessionId) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY) AS recent_sessions,
                {page_counts}
            FROM read_parquet('{path}') CROSS JOIN cutoff_dates
            WHERE time < cutoff AND auth='Logged In' AND page NOT IN ('Cancel','Cancellation Confirmation')
            GROUP BY userId, cutoff
        )
        SELECT history.* {target}
        FROM history {label_join}
        {eligible}
        ORDER BY userId, cutoff
    """).df()
    result["week_change"] = (result.week1 - result.week2) / (result.week1 + result.week2 + 1)
    result["paid_share"] = result.paid_events / result.events
    result["events_per_session"] = result.events / result.sessions
    result["events_per_day"] = result.events / result.active_days
    result["songs_per_day"] = result.songs / result.active_days
    for name in PAGES:
        result[name + "_share"] = result[name] / result.events
    return result

train = snapshots("train.parquet", DATES, labeled=True)
test = snapshots("test.parquet", DATES, labeled=False)
db.close()
print(train.groupby("cutoff")["target"].agg(["size", "sum", "mean"]), flush=True)
latest = train[train.cutoff.eq(LATEST)].reset_index(drop=True)
dev, holdout = train_test_split(latest, test_size=0.25, stratify=latest.target, random_state=2026)
features = [col for col in train if col not in {"userId", "cutoff", "target"}]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=2026)
folds = []
for fit_i, val_i in cv.split(dev, dev.target):
    val = dev.iloc[val_i]
    fit = train[train.userId.isin(dev.iloc[fit_i].userId)]
    folds.append((fit, val))

def model(params, seed):
    return XGBClassifier(**params, random_state=seed, n_jobs=3, tree_method="hist", eval_metric="logloss")

def cross_validate(params):
    ys, scores = [], []
    for fit, val in folds:
        candidate = model(params, 2026)
        candidate.fit(fit[features], fit.target)
        ys.append(val.target.to_numpy())
        scores.append(candidate.predict_proba(val[features])[:, 1])
    return np.concatenate(ys), np.concatenate(scores)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 90, 330, step=30),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_float("min_child_weight", 4, 45, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.8, 24, log=True),
    }
    y, scores = cross_validate(params)
    return roc_auc_score(y, scores)

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
study.optimize(objective, n_trials=24, callbacks=[
    lambda study, trial: print(f"Essai {trial.number + 1}/24 | meilleure AUC CV {study.best_value:.4f}", flush=True)
    if (trial.number + 1) % 6 == 0 else None
])
print("PARAMS", study.best_params, flush=True)

y_oof, oof = cross_validate(study.best_params)
fpr, tpr, thresholds = roc_curve(y_oof, oof)
threshold = float(thresholds[np.argmax(tpr - fpr)])

# Le lot réservé n'a participé ni aux essais Optuna ni au choix du seuil.
fit = train[train.userId.isin(dev.userId)]
candidate = model(study.best_params, 2026)
candidate.fit(fit[features], fit.target)
validation_scores = candidate.predict_proba(holdout[features])[:, 1]
print("AUC CV", study.best_value, "AUC reservee", roc_auc_score(holdout.target, validation_scores),
      "AUC binaire reservee", balanced_accuracy_score(holdout.target, validation_scores >= threshold),
      "seuil", threshold, flush=True)

# Pour l'export, j'utilise le modèle et le seuil qui viennent d'être évalués.
latest_test = test.sort_values("cutoff").drop_duplicates("userId", keep="last")
example = pd.read_csv("example_submission.csv")
assert len(example) == 2904 and list(example) == ["id", "target"] and example.id.is_unique
score_by_id = pd.Series(candidate.predict_proba(latest_test[features])[:, 1],
                        index=latest_test.userId)
aligned = example.id.astype(str).map(score_by_id)
print("Sans historique avant la coupure", aligned.isna().sum(),
      "alertes", (aligned.fillna(dev.target.mean()) >= threshold).sum(), flush=True)

destination = Path("output") / "experiments"
destination.mkdir(parents=True, exist_ok=True)
output = destination / "churn_xgboost_optuna.csv"
submission = example[["id"]].assign(target=(aligned.fillna(dev.target.mean()) >= threshold).astype(int))
with output.open("x", encoding="utf-8", newline="") as stream:
    submission.to_csv(stream, index=False)
verified = pd.read_csv(output)
assert list(verified) == ["id", "target"] and verified.id.equals(example.id)
assert set(verified.target) == {0, 1}
print("EXPORT", output, len(verified), flush=True)
