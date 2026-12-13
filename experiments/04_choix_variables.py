"""Compare les groupes de variables du notebook sur le même lot de validation."""

import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def load_accounts():
    with duckdb.connect(config={"threads": 3, "memory_limit": "1500MB"}) as db:
        return db.execute("""
            WITH dates AS (
                SELECT TIMESTAMP '2018-11-06' AS cutoff
            ), cancellations AS (
                SELECT userId, min(time) AS cancelled_at
                FROM 'train.parquet'
                WHERE page = 'Cancellation Confirmation'
                GROUP BY userId
            ), history AS (
                SELECT userId, count(*) AS events,
                       count(*) FILTER (WHERE page = 'NextSong') AS songs,
                       count(*) FILTER (WHERE time >= cutoff - INTERVAL 14 DAY) AS recent,
                       count(*) FILTER (WHERE time >= cutoff - INTERVAL 28 DAY
                                        AND time < cutoff - INTERVAL 14 DAY) AS earlier,
                       date_diff('second', max(time), cutoff) / 86400.0 AS recency,
                       count(DISTINCT sessionId) AS sessions,
                       count(DISTINCT CAST(time AS DATE)) AS active_days,
                       avg(CAST(level = 'paid' AS INT)) AS paid_share,
                       avg(CAST(page = 'Thumbs Down' AS INT)) AS dislike_share,
                       avg(CAST(page = 'Roll Advert' AS INT)) AS ad_share
                FROM 'train.parquet' CROSS JOIN dates
                WHERE time < cutoff AND page NOT IN ('Cancel', 'Cancellation Confirmation')
                GROUP BY userId, cutoff
            )
            SELECT history.*,
                   CAST(coalesce(cancelled_at < cutoff + INTERVAL 14 DAY, false) AS INT) AS target
            FROM history LEFT JOIN cancellations USING (userId) CROSS JOIN dates
            WHERE cancelled_at IS NULL OR cancelled_at >= cutoff
            ORDER BY userId
        """).df()


def main():
    accounts = load_accounts()
    train, validation = train_test_split(
        accounts, test_size=0.25, stratify=accounts["target"], random_state=42
    )
    y = validation["target"].to_numpy()
    full = ["events", "songs", "recent", "earlier", "recency"]
    visit_features = ["sessions", "active_days"]
    groups = {
        "2": ["events", "songs"],
        "3": ["events", "songs", "recency"],
        "4": ["events", "songs", "recent", "recency"],
        "5": full,
        "7": full + visit_features,
        "10": full + visit_features + ["paid_share", "dislike_share", "ad_share"],
    }
    removals = {
        "total actions": {"events"},
        "song plays": {"songs"},
        "recent activity": {"recent"},
        "earlier activity": {"earlier"},
        "time since last action": {"recency"},
    }
    groups.update({name: [col for col in full if col not in removed]
                   for name, removed in removals.items()})

    predictions = {}
    results = {}
    for group, columns in groups.items():
        models = {
            "logistic": make_pipeline(StandardScaler(), LogisticRegression()),
            "xgboost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                     random_state=42, n_jobs=3),
        }
        predictions[group], results[group] = {}, {}
        for name, model in models.items():
            model.fit(train[columns], train["target"])
            score = model.predict_proba(validation[columns])[:, 1]
            predictions[group][name] = score
            results[group][name] = roc_auc_score(y, score)
        print(group, results[group])

    # Rééchantillonner les mêmes comptes pour estimer l’incertitude de l’écart.
    rng = np.random.default_rng(42)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    differences = {f"{name}_{larger}": [] for name in ("logistic", "xgboost")
                   for larger in ("3", "10")}
    for _ in range(400):
        sample = np.concatenate([rng.choice(positives, len(positives)),
                                 rng.choice(negatives, len(negatives))])
        for name in ("logistic", "xgboost"):
            baseline = roc_auc_score(y[sample], predictions["5"][name][sample])
            for other in ("3", "10"):
                score = roc_auc_score(y[sample], predictions[other][name][sample])
                differences[f"{name}_{other}"].append(score - baseline)
    intervals = {name: np.quantile(values, [0.025, 0.975]).tolist()
                 for name, values in differences.items()}
    print("Intervalles des ecarts autour du modele a cinq variables :", intervals)

    output = Path("output/experiments/choix_variables.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"auc": results, "intervals": intervals,
                                  "validation_size": len(validation),
                                  "validation_churn": int(y.sum())}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
