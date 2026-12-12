"""Mélange de XGBoost et d’une régression, avec activité plus récente.

Lancer depuis la racine du dossier, a cote des Parquet.
"""

from pathlib import Path

import duckdb
import numpy as np
import optuna
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

DATES = ["2018-10-15", "2018-10-22", "2018-10-29", "2018-11-06"]
LATEST = pd.Timestamp(DATES[-1])
TEST_DATE = "2018-11-20"
STALE_VALID_DATE = "2018-10-30"
db = duckdb.connect(config={"threads": 3, "memory_limit": "1500MB"})
PAGES = {
    "songs": "NextSong", "likes": "Thumbs Up", "dislikes": "Thumbs Down",
    "adverts": "Roll Advert", "playlist": "Add to Playlist", "friends": "Add Friend",
    "downgrade": "Downgrade", "submit_downgrade": "Submit Downgrade",
    "upgrade": "Submit Upgrade", "help_page": "Help", "errors": "Error",
    "home": "Home", "logout": "Logout", "settings": "Settings",
    "about": "About", "save_settings": "Save Settings", "upgrade_page": "Upgrade",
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
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 14 DAY) AS events14,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 28 DAY
                                  AND time < cutoff - INTERVAL 14 DAY) AS events14_prior,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY
                                  AND page='Thumbs Up') AS recent_likes,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY
                                  AND page='Roll Advert') AS recent_adverts,
                count(*) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY
                                  AND level='paid') AS recent_paid,
                count(DISTINCT CAST(time AS DATE)) FILTER(
                    WHERE time >= cutoff - INTERVAL 7 DAY) AS recent_days,
                count(DISTINCT CAST(time AS DATE)) FILTER(
                    WHERE time >= cutoff - INTERVAL 14 DAY AND time < cutoff - INTERVAL 7 DAY
                ) AS prior_days,
                count(DISTINCT sessionId) FILTER(
                    WHERE time >= cutoff - INTERVAL 14 DAY AND time < cutoff - INTERVAL 7 DAY
                ) AS prior_sessions,
                max(itemInSession) FILTER(WHERE time >= cutoff - INTERVAL 7 DAY) AS longest_recent_session,
                count(*) FILTER(WHERE hour(time) BETWEEN 0 AND 6) AS night_events,
                count(*) FILTER(WHERE dayofweek(time) IN (0, 6)) AS weekend_events,
                count(*) FILTER(WHERE page='NextSong' AND time >= cutoff - INTERVAL 2 DAY) AS songs_last2,
                min(level) <> max(level) AS changed_level,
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
    result["window_change"] = (result.events14 - result.events14_prior) / (
        result.events14 + result.events14_prior + 1
    )
    result["days_change"] = result.recent_days - result.prior_days
    result["sessions_change"] = (result.recent_sessions - result.prior_sessions) / (
        result.recent_sessions + result.prior_sessions + 1
    )
    result["recent_paid_share"] = result.recent_paid / result.week1.clip(lower=1)
    result["recent_song_share"] = result.recent_songs / result.week1.clip(lower=1)
    result["recent_like_share"] = result.recent_likes / result.week1.clip(lower=1)
    result["recent_ad_share"] = result.recent_adverts / result.week1.clip(lower=1)
    result["recent_dislike_share"] = result.recent_dislikes / result.week1.clip(lower=1)
    result["weekend_share"] = result.weekend_events / result.events
    result["night_share"] = result.night_events / result.events
    result["songs_last2_share"] = result.songs_last2 / result.last2.clip(lower=1)
    result["days_per_observation"] = result.active_days / (result.observed_days + 1)
    result["changed_level"] = result.changed_level.astype(int)
    return result


train = snapshots("train.parquet", DATES, labeled=True)
test = snapshots("test.parquet", [TEST_DATE], labeled=False)
stale = snapshots("train.parquet", [STALE_VALID_DATE], labeled=False)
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

def booster(params, seed):
    return XGBClassifier(**params, random_state=seed, n_jobs=3, tree_method="hist", eval_metric="logloss")

def cross_validate(factory, columns):
    ys, scores = [], []
    for fit, val in folds:
        candidate = factory()
        candidate.fit(fit[columns], fit.target)
        ys.append(val.target.to_numpy())
        scores.append(candidate.predict_proba(val[columns])[:, 1])
    return np.concatenate(ys), np.concatenate(scores)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 120, 330, step=30),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.09, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_float("min_child_weight", 4, 36, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.8, 24, log=True),
    }
    y, scores = cross_validate(lambda: booster(params, 2026), features)
    return roc_auc_score(y, scores)

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
study.enqueue_trial({"n_estimators": 330, "learning_rate": 0.02457, "max_depth": 4,
                     "min_child_weight": 4.92, "subsample": 0.861,
                     "colsample_bytree": 0.599, "reg_lambda": 9.23})
study.optimize(objective, n_trials=18, callbacks=[
    lambda study, trial: print(f"Essai {trial.number + 1}/18 | meilleure AUC CV {study.best_value:.4f}", flush=True)
    if (trial.number + 1) % 6 == 0 else None
])

linear_features = [
    "recency", "tenure", "latest_paid", "paid_share", "changed_level",
    "events_per_session", "active_days", "mean_song_length", "songs_share",
    "likes_share", "dislikes_share", "adverts_share", "downgrade_share",
    "submit_downgrade_share", "help_page_share", "errors_share", "recent_days",
    "prior_days", "week_change", "window_change", "recent_paid_share",
    "recent_dislike_share", "recent_song_share",
]
tree_factory = lambda: booster(study.best_params, 2026)
linear_factory = lambda: make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.15, max_iter=500)
)
y_oof, oof_tree = cross_validate(tree_factory, features)
_, oof_linear = cross_validate(linear_factory, linear_features)
weights = [0, 0.15, 0.30, 0.50, 1]
linear_weight = max(weights, key=lambda w: roc_auc_score(y_oof, (1-w)*oof_tree + w*oof_linear))
oof = (1-linear_weight)*oof_tree + linear_weight*oof_linear
fpr, tpr, thresholds = roc_curve(y_oof, oof)
# Choisir le milieu de la zone proche du maximum évite de dépendre d'un score isolé.
gain = tpr - fpr
near_best = thresholds[(gain >= gain.max() - 0.003) & np.isfinite(thresholds)]
threshold = float(np.median(near_best))
print("OOF AUC", roc_auc_score(y_oof, oof), "poids logistique", linear_weight, "seuil", threshold, flush=True)

def fit_models(rows):
    tree = tree_factory().fit(rows[features], rows.target)
    linear = linear_factory().fit(rows[linear_features], rows.target) if linear_weight else None
    return tree, linear

def predict(models, rows):
    tree, linear = models
    score = tree.predict_proba(rows[features])[:, 1]
    if linear is not None:
        score = (1-linear_weight)*score + linear_weight*linear.predict_proba(rows[linear_features])[:, 1]
    return score

models = fit_models(train[train.userId.isin(dev.userId)])
fresh = predict(models, holdout)
stale_holdout = holdout[["userId", "target"]].merge(
    stale.drop(columns="cutoff"), on="userId", how="inner", validate="one_to_one"
)
fresh_common = holdout[holdout.userId.isin(stale_holdout.userId)]
old_scores = predict(models, stale_holdout)
print("AUC reservee", roc_auc_score(holdout.target, fresh),
      "AUC binaire reservee", balanced_accuracy_score(holdout.target, fresh >= threshold),
      "utilisateurs", len(holdout), flush=True)
print("Comparaison 7 jours plus tot ROC AUC", roc_auc_score(stale_holdout.target, old_scores),
      "contre", roc_auc_score(fresh_common.target, predict(models, fresh_common)),
      "sur", len(fresh_common), flush=True)

# Réentraîner après le contrôle, avec les étiquettes disponibles avant la date du test.
models = fit_models(train)
example = pd.read_csv("example_submission.csv")
assert len(example) == 2904 and list(example) == ["id", "target"] and example.id.is_unique
latest_test = test[test.cutoff.eq(pd.Timestamp(TEST_DATE))]
score_by_id = pd.Series(predict(models, latest_test), index=latest_test.userId)
aligned = example.id.astype(str).map(score_by_id)
print("Sans historique authentifie", aligned.isna().sum(),
      "alertes", (aligned.fillna(dev.target.mean()) >= threshold).sum(), flush=True)

destination = Path("output") / "experiments"
destination.mkdir(parents=True, exist_ok=True)
output = destination / "churn_melange.csv"
submission = example[["id"]].assign(target=(aligned.fillna(dev.target.mean()) >= threshold).astype(int))
with output.open("x", encoding="utf-8", newline="") as stream:
    submission.to_csv(stream, index=False)
verified = pd.read_csv(output)
assert list(verified) == ["id", "target"] and verified.id.equals(example.id)
assert set(verified.target) == {0, 1}
print("EXPORT", output, len(verified), flush=True)
