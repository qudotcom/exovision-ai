"""ExoVision's classifier: the columns it reads, how it predicts, how it is fine-tuned."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

# The five measurements: column name -> (name in NASA's KOI table, unit)
COLUMNS = {
    "orbital_period": ("koi_period", "days"),
    "transit_depth": ("koi_depth", "ppm"),
    "transit_duration": ("koi_duration", "hours"),
    "planet_radius": ("koi_prad", "Earth radii"),
    "stellar_temperature": ("koi_steff", "kelvin"),
}
LABELS = ["FALSE POSITIVE", "CANDIDATE", "CONFIRMED"]
LABEL_COLUMNS = ("Disposition_Using_Kepler_Data", "koi_disposition")
FEATURES = [*COLUMNS, "star_size", "relative_duration"]

MODEL_PATH = Path(__file__).with_name("model.txt")
MIN_ROWS = 50  # with fewer labelled rows, the effect of fine-tuning cannot be measured

# Gentle on purpose: a few small trees on top of the original ones
FINE_TUNING = dict(
    objective="multiclass", num_class=len(LABELS), learning_rate=0.06, num_leaves=7, min_data_in_leaf=15,
    lambda_l2=5.0, feature_pre_filter=False, seed=0, deterministic=True, force_row_wise=True, verbosity=-1,
)
FINE_TUNING_ROUNDS = 40


class BadTable(ValueError):
    """The uploaded table cannot be used. The message is meant for the user."""


def find_column(table, *names):
    """The first column of the table with one of these names, whatever the case or the spaces around it."""
    present = {str(column).strip().lower(): column for column in table.columns}
    return next((present[name.lower()] for name in names if name.lower() in present), None)


def read_excel(file):
    """The sheet called Data, or the first sheet when there is none."""
    try:
        book = pd.ExcelFile(file, engine="openpyxl")
        table = pd.read_excel(book, sheet_name="Data" if "Data" in book.sheet_names else 0)
    except Exception as error:
        raise BadTable("This file could not be read as an Excel workbook (.xlsx).") from error
    if table.empty:
        raise BadTable("The sheet has no data rows.")
    return table


def as_numbers(column):
    """Cells that are not numbers become NaN. That includes dates, which Excel makes out of some decimals."""
    cells = column.map(lambda c: c if isinstance(c, (int, float, np.number, str)) and not isinstance(c, bool) else np.nan)
    return pd.to_numeric(cells, errors="coerce").to_numpy(float)


def measurements(table):
    """The five columns as numbers, and for each row the names of the values that are missing or impossible."""
    found = {name: find_column(table, name, nasa) for name, (nasa, _) in COLUMNS.items()}
    missing = [f"{name} (or {COLUMNS[name][0]})" for name, column in found.items() if column is None]
    if missing:
        raise BadTable("Missing columns: " + ", ".join(missing) + ".")
    values = np.column_stack([as_numbers(table[found[name]]) for name in COLUMNS])
    usable = np.isfinite(values) & (values > 0)
    depth = list(COLUMNS).index("transit_depth")
    usable[:, depth] |= values[:, depth] == 0  # the archive has a few depths rounded to zero
    problems = [[name for name, good in zip(COLUMNS, row) if not good] for row in usable]
    return values, problems


def features(values):
    """The five measurements, and two quantities computed from them that both grow with the size of the star."""
    period, depth, duration, radius, _ = values.T
    star_size = radius / np.sqrt(np.maximum(depth, 0.001))  # the depth is the square of planet size over star size
    relative_duration = duration / np.cbrt(period)  # how long the transit is for such an orbit
    return np.column_stack([values, star_size, relative_duration])


def unit_warning(values):
    """Depths are expected in parts per million. A fraction or a percentage is thousands of times too small."""
    expected = 84 * values[:, 3] ** 2  # depth in ppm in front of a star like the Sun
    if len(values) and np.median(values[:, 1] / expected) < 0.002:
        return "transit_depth looks far too small for these planet radii. It must be in ppm (1% is 10,000 ppm)."
    return None


def read_labels(table):
    """The label of each row as a number, -1 where the cell is empty."""
    column = find_column(table, *LABEL_COLUMNS)
    if column is None:
        raise BadTable("Fine-tuning needs a label column: " + " or ".join(LABEL_COLUMNS) + ".")
    text = table[column].astype("string").fillna("").str.strip().str.upper()
    unknown = sorted(set(text) - set(LABELS) - {""})
    if unknown:
        raise BadTable(f"Unknown label: {unknown[0]}. Use {', '.join(LABELS)}.")
    return text.map({label: number for number, label in enumerate(LABELS)}).fillna(-1).to_numpy(int)


def star_numbers(table):
    """One number per row, shared by the objects of a star when the table has a kepid column."""
    each_row = np.arange(len(table))
    column = find_column(table, "kepid")
    if column is None:
        return each_row
    stars = table[column].astype(object).where(table[column].notna(), [f"row {i}" for i in each_row])
    numbers = pd.factorize(stars)[0]
    return numbers if numbers.max() >= 4 else each_row  # five groups need at least five stars


class Classifier:
    """The original model, never modified, and the model in use, which fine-tuning may replace until the server stops."""

    def __init__(self, path=MODEL_PATH):
        self.original = lgb.Booster(model_file=str(path))
        if self.original.feature_name() != FEATURES:
            raise RuntimeError(f"{path} was trained on other columns: {self.original.feature_name()}")
        self.in_use = self.original
        self.tuned_on = 0

    def predict(self, table):
        """One result per row, in the order of the table. Rows with an unusable value get no prediction."""
        values, problems = measurements(table)
        complete = np.array([not p for p in problems])
        shares = np.full((len(table), len(LABELS)), np.nan)
        if complete.any():
            shares[complete] = self.in_use.predict(features(values[complete]))
        name_column = find_column(table, "kepoi_name", "name")
        names = table[name_column] if name_column is not None else [None] * len(table)
        results = []
        for share, problem, name in zip(shares, problems, names):
            result = {"name": None if name is None or pd.isna(name) else str(name)}
            if problem:
                result |= {"predicted_label": None, "confidence": None, "problem": "no usable " + ", ".join(problem)}
            else:
                result |= {"predicted_label": LABELS[int(share.argmax())], "confidence": float(share.max())}
                result["probabilities"] = {label: float(p) for label, p in zip(LABELS, share)}
            results.append(result)
        return results, unit_warning(values[complete])

    def fine_tune(self, table):
        """Continue the original model on the user's labelled rows, and use the result only if it does better.

        Both models are compared on the user's rows by 5-fold cross-validation: each row is predicted by a model
        that was not tuned on it, nor on another object of the same star when the table has a kepid column.
        """
        values, problems = measurements(table)
        labels = read_labels(table)
        rows = np.array([not p for p in problems]) & (labels >= 0)
        if rows.sum() < MIN_ROWS:
            raise BadTable(f"Fine-tuning needs at least {MIN_ROWS} complete, labelled rows. This file has {rows.sum()}.")
        x, y, stars = features(values[rows]), labels[rows], star_numbers(table[rows])
        if len(set(y)) < 2:
            raise BadTable("Fine-tuning needs at least two different labels. Here every row has the same one.")
        fold = np.random.default_rng(0).permutation(stars.max() + 1)[stars] % 5

        right_after = np.zeros(len(y), bool)
        for k in range(5):
            tuned = self._continue(x[fold != k], y[fold != k])
            right_after[fold == k] = tuned.predict(x[fold == k]).argmax(1) == y[fold == k]
        before = float((self.original.predict(x).argmax(1) == y).mean())
        after = float(right_after.mean())
        if after > before:
            self.in_use, self.tuned_on = self._continue(x, y), len(y)
        return {"rows": len(y), "skipped": int(len(table) - len(y)), "before": before, "after": after,
                "kept": after > before, "warning": unit_warning(values[rows])}

    def _continue(self, x, y):
        data = lgb.Dataset(x, y, feature_name=FEATURES)
        return lgb.train(FINE_TUNING, data, FINE_TUNING_ROUNDS, init_model=self.original)
