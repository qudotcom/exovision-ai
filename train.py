"""Train the classifier and measure it on stars it has never seen.

    pip install -r requirements-dev.txt
    python train.py

Reads data/koi_cumulative.csv. Writes model.txt (the model), model.json (its scores) and static/koi_sample.xlsx.

How the scores are made:
- stars are set aside, not rows, so two objects of the same star are never on both sides;
- there are five draws: each sets one star in five aside, so every object is predicted once,
  by a model that has never seen its star. The scores are those of the five draws together;
- the model saved is the one of the first draw. The settings below were chosen by
  cross-validation on its training stars only.
"""
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classifier import COLUMNS, FEATURES, LABELS, MODEL_PATH, features, measurements, read_labels

HERE = Path(__file__).parent
DATA = HERE / "data" / "koi_cumulative.csv"
SETTINGS = dict(
    objective="multiclass", num_class=len(LABELS), learning_rate=0.03, num_leaves=15, min_data_in_leaf=20,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    seed=0, deterministic=True, force_row_wise=True, num_threads=4, verbosity=-1,
)
ROUNDS = 285


def load():
    """Complete rows only. In this table an empty measurement nearly always means a false positive:
    that is a habit of the archive, and the model must not learn it."""
    table = pd.read_csv(DATA)
    values, problems = measurements(table)
    complete = np.array([not p for p in problems])
    return table[complete].reset_index(drop=True), values[complete], read_labels(table)[complete]


def draws(table, labels):
    """Five (training rows, test rows). Each star, with all its objects, is in one test only."""
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(table, labels, table["kepid"]))


def fit(x, labels, rows):
    return lgb.train(SETTINGS, lgb.Dataset(x[rows], labels[rows], feature_name=FEATURES), ROUNDS)


def simple_model(values, labels, rows):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(np.log10(np.maximum(values[rows], 0.001)), labels[rows])


def scores(shares, labels):
    guess, sure = shares.argmax(1), shares.max(1)
    right = guess == labels
    precision, recall, _, count = precision_recall_fscore_support(labels, guess, labels=range(len(LABELS)), average=None)
    decided = labels != LABELS.index("CANDIDATE")
    planet = shares[:, LABELS.index("CONFIRMED")] > shares[:, LABELS.index("FALSE POSITIVE")]
    return {
        "objects": len(labels),
        "accuracy": right.mean(),
        "by_label": {l: {"objects": int(n), "precision": p, "recall": r} for l, p, r, n in zip(LABELS, precision, recall, count)},
        "confusion_rows_are_true_labels": confusion_matrix(labels, guess).tolist(),
        "when_at_least_80_percent_sure": {"share_of_objects": (sure >= 0.8).mean(), "accuracy": right[sure >= 0.8].mean()},
        "when_less_sure": {"share_of_objects": (sure < 0.8).mean(), "accuracy": right[sure < 0.8].mean()},
        "confirmed_or_false_positive_only": {"objects": int(decided.sum()), "accuracy": (planet == (labels == LABELS.index("CONFIRMED")))[decided].mean()},
    }


def main():
    table, values, labels = load()
    x, stars = features(values), table["kepid"]
    shares, simple, common = np.empty((len(labels), len(LABELS))), np.empty(len(labels), int), np.empty(len(labels), int)
    accuracies = []
    for number, (train, test) in enumerate(draws(table, labels)):
        model = fit(x, labels, train)
        if number == 0:
            MODEL_PATH.write_text(model.model_to_string(), encoding="utf-8", newline="\n")  # same bytes on every system
            write_sample(table, test)
        shares[test] = model.predict(x[test])
        simple[test] = simple_model(values, labels, train).predict(np.log10(np.maximum(values[test], 0.001)))
        common[test] = np.bincount(labels[train]).argmax()
        accuracies.append((shares[test].argmax(1) == labels[test]).mean())

    report = {
        "data": {
            "source": "NASA Exoplanet Archive, cumulative table of Kepler Objects of Interest",
            "downloaded": "2026-12-23",
            "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "complete_objects": len(table),
            "stars": int(stars.nunique()),
        },
        "columns": {name: {"nasa": nasa, "unit": unit} for name, (nasa, unit) in COLUMNS.items()},
        "lightgbm": lgb.__version__,
        "five_draws": scores(shares, labels),
        "accuracy_of_each_draw": accuracies,
        "accuracy_of_the_saved_model": accuracies[0],
        "accuracy_of_simpler_answers": {
            "logistic_regression": (simple == labels).mean(),
            "always_the_most_common_label": (common == labels).mean(),
        },
    }
    rounded = json.loads(json.dumps(report), parse_float=lambda number: round(float(number), 4))
    (HERE / "model.json").write_text(json.dumps(rounded, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rounded, indent=2))


def write_sample(table, test):
    """An example to upload: 100 objects that the saved model has never seen."""
    rows = np.sort(np.random.default_rng(0).choice(test, 100, replace=False))
    names = {nasa: name for name, (nasa, _) in COLUMNS.items()} | {"koi_disposition": "Disposition_Using_Kepler_Data"}
    sample = table.iloc[rows].rename(columns=names)[["kepoi_name", "kepid", *COLUMNS, "Disposition_Using_Kepler_Data"]]
    (HERE / "static").mkdir(exist_ok=True)
    sample.to_excel(HERE / "static" / "koi_sample.xlsx", sheet_name="Data", index=False)


if __name__ == "__main__":
    main()
