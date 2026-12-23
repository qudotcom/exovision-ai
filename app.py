"""ExoVision AI: upload a table of Kepler objects, get a label for each, or fine-tune the model on your own labels."""
import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from classifier import COLUMNS, BadTable, Classifier, read_excel

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB
classifier = Classifier()
measured = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))["five_draws"]


@app.get("/")
def index():
    return render_template("index.html", measured=measured)


@app.post("/api/process")
def process():
    """Form fields: file (an .xlsx workbook) and mode ('predict' or 'retrain')."""
    file, mode = request.files.get("file"), request.form.get("mode", "predict")
    if not file or not file.filename:
        raise BadTable("Choose an Excel file first.")
    if not file.filename.lower().endswith(".xlsx"):
        raise BadTable("Only .xlsx files are supported.")
    if mode == "predict":
        return predict(read_excel(file))
    if mode == "retrain":
        return retrain(read_excel(file))
    raise BadTable("Unknown mode. Use 'predict' or 'retrain'.")


def predict(table):
    results, warning = classifier.predict(table)
    return jsonify(
        mode="predict",
        model=f"fine-tuned on {classifier.tuned_on} rows" if classifier.tuned_on else "original",
        used_features=list(COLUMNS),
        warning=warning,
        results=results,
    )


def retrain(table):
    outcome = classifier.fine_tune(table)
    return jsonify(
        mode="retrain",
        samples_trained=outcome["rows"],
        samples_skipped=outcome["skipped"],
        accuracy_before=outcome["before"],
        accuracy_after=outcome["after"],
        kept=outcome["kept"],
        warning=outcome["warning"],
        results=[],
    )


@app.errorhandler(BadTable)
def bad_table(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(RequestEntityTooLarge)
def too_large(error):
    return jsonify(error="This file is larger than 16 MB."), 413


@app.errorhandler(500)
def unexpected(error):
    return jsonify(error="Something went wrong on the server. Its console has the details."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
