"""Run with: python -m pytest"""
import io
import json

import numpy as np
import pandas as pd
import pytest

import app as server
import classifier as c
import train

LABEL = "Disposition_Using_Kepler_Data"


@pytest.fixture
def send(monkeypatch):
    """Upload a table (or raw bytes) to a server that starts from the original model."""
    monkeypatch.setattr(server, "classifier", c.Classifier())
    client = server.app.test_client()

    def upload(content, mode="predict", name="koi.xlsx", sheet="Data"):
        if isinstance(content, pd.DataFrame):
            buffer = io.BytesIO()
            content.to_excel(buffer, sheet_name=sheet, index=False)
            content = buffer.getvalue()
        answer = client.post("/api/process", data={"file": (io.BytesIO(content), name), "mode": mode})
        return answer.status_code, answer.get_json()

    return upload


@pytest.fixture
def sample():
    return pd.read_excel("static/koi_sample.xlsx", sheet_name="Data")


def labels_of(answer):
    return [row["predicted_label"] for row in answer["results"]]


def test_the_page_and_its_example_file_are_served():
    client = server.app.test_client()
    page = client.get("/")
    assert page.status_code == 200 and b"/static/koi_sample.xlsx" in page.data
    assert client.get("/static/koi_sample.xlsx").status_code == 200


def test_every_row_of_the_example_gets_a_label(send, sample):
    code, answer = send(sample)
    assert code == 200 and answer["model"] == "original" and answer["warning"] is None
    assert len(answer["results"]) == len(sample) == 100
    for row, name in zip(answer["results"], sample["kepoi_name"]):
        assert row["name"] == name
        assert sum(row["probabilities"].values()) == pytest.approx(1)
        assert row["confidence"] == max(row["probabilities"].values()) == row["probabilities"][row["predicted_label"]]
    assert (np.array(labels_of(answer)) == sample[LABEL]).mean() > 0.6


def test_nasa_names_any_order_any_sheet(send, sample):
    nasa = sample.rename(columns={name: f" {other.upper()} " for name, (other, _) in c.COLUMNS.items()})
    assert send(nasa[nasa.columns[::-1]], sheet="Sheet1")[1]["results"] == send(sample)[1]["results"]


def test_rows_with_an_unusable_value_are_reported_not_guessed(send, sample):
    broken = sample.astype(object)
    broken.loc[0, "transit_depth"] = None
    broken.loc[1, "planet_radius"] = "unknown"
    broken.loc[2, ["orbital_period", "stellar_temperature"]] = [-3, 0]
    results = send(broken)[1]["results"]
    assert [r["predicted_label"] for r in results[:3]] == [None] * 3
    assert [r["problem"] for r in results[:3]] == [
        "no usable transit_depth", "no usable planet_radius", "no usable orbital_period, stellar_temperature"]
    assert results[3:] == send(sample)[1]["results"][3:]


def test_cells_that_excel_turned_into_dates_are_not_read_as_numbers(send, sample):
    dates = pd.date_range("2026-05-03", periods=len(sample))
    results = send(sample.assign(orbital_period=dates))[1]["results"]
    assert {r["problem"] for r in results} == {"no usable orbital_period"}


def test_a_depth_that_is_not_in_ppm_is_flagged(send, sample):
    assert "ppm" in send(sample.assign(transit_depth=sample["transit_depth"] / 10_000))[1]["warning"]


def test_fine_tuning_that_helps_is_used_and_leaves_the_model_file_alone(send):
    # A user who counts every candidate as a planet, on stars the model has never seen
    table, _, labels = train.load()
    rows = table.iloc[train.draws(table, labels)[0][1][:600]]
    rows = rows.assign(koi_disposition=rows["koi_disposition"].replace("CANDIDATE", "CONFIRMED"))
    file_before, first = c.MODEL_PATH.read_bytes(), send(rows)[1]
    code, answer = send(rows, "retrain")
    assert code == 200 and answer["samples_trained"] == 600 and answer["samples_skipped"] == 0
    assert answer["kept"] and answer["accuracy_after"] > answer["accuracy_before"] + 0.03
    second = send(rows)[1]
    assert second["model"] == "fine-tuned on 600 rows" and labels_of(second) != labels_of(first)
    assert c.MODEL_PATH.read_bytes() == file_before


def test_fine_tuning_that_does_not_help_is_dropped(send, sample):
    first = send(sample)[1]
    code, answer = send(sample.assign(**{LABEL: labels_of(first)}), "retrain")  # labels the original always finds
    assert code == 200 and answer["accuracy_before"] == 1 and not answer["kept"]
    assert send(sample)[1] == first


@pytest.mark.parametrize("change, message", [
    (lambda t: t.drop(columns=LABEL), "label column"),
    (lambda t: t.assign(**{LABEL: "PLANET"}), "Unknown label: PLANET"),
    (lambda t: t.assign(**{LABEL: np.nan}), "at least 50"),
    (lambda t: t.head(49), "at least 50"),
    (lambda t: t.assign(**{LABEL: "CONFIRMED"}), "two different labels"),
    (lambda t: t.drop(columns="planet_radius"), "planet_radius (or koi_prad)"),
])
def test_fine_tuning_explains_what_is_missing(send, sample, change, message):
    code, answer = send(change(sample), "retrain")
    assert code == 400 and message in answer["error"]


@pytest.mark.parametrize("kepid", [np.nan, 7, np.arange(100) % 3], ids=["empty", "one star", "three stars"])
def test_fine_tuning_works_with_few_or_no_star_numbers(send, sample, kepid):
    code, answer = send(sample.assign(kepid=kepid), "retrain")
    assert code == 200 and answer["samples_trained"] == 100


def test_a_file_that_is_too_large(send, sample, monkeypatch):
    monkeypatch.setitem(server.app.config, "MAX_CONTENT_LENGTH", 1000)
    code, answer = send(sample)
    assert code == 413 and "16 MB" in answer["error"]


@pytest.mark.parametrize("content, options, message", [
    (b"a,b\n1,2\n", {"name": "koi.csv"}, "Only .xlsx"),
    (b"this is not a workbook", {}, "could not be read"),
    (b"", {"name": ""}, "Choose an Excel file"),
    (pd.DataFrame({"orbital_period": []}), {}, "no data rows"),
    (pd.DataFrame({"orbital_period": [3.0]}), {}, "Missing columns: transit_depth (or koi_depth)"),
    (pd.DataFrame({"x": [1]}), {"mode": "guess"}, "Unknown mode"),
])
def test_files_that_cannot_be_used(send, content, options, message):
    code, answer = send(content, **options)
    assert code == 400 and message in answer["error"]


def test_a_file_without_a_single_usable_row(send, sample):
    code, answer = send(sample.assign(transit_depth=None))
    assert code == 200 and set(labels_of(answer)) == {None} and answer["warning"] is None


def test_the_published_score_is_the_one_of_the_saved_model():
    published = json.loads((train.HERE / "model.json").read_text(encoding="utf-8"))
    table, values, labels = train.load()
    training, test = train.draws(table, labels)[0]
    assert not set(table["kepid"].iloc[training]) & set(table["kepid"].iloc[test])
    guess = c.Classifier().original.predict(c.features(values[test])).argmax(1)
    assert (guess == labels[test]).mean() == pytest.approx(published["accuracy_of_the_saved_model"], abs=1e-4)
