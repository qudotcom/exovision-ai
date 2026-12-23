# ExoVision AI

Upload a table of objects found by the Kepler telescope and get a label for each one: confirmed planet, candidate or false positive. You can also fine-tune the model on your own labelled rows.

A hackathon project by the team **Kings of Centrale**, built with Flask and LightGBM.

![The page after classifying the example file](docs/screenshot.png)

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/qudotcom/exovision-ai.git
cd exovision-ai
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. The page has an example file to download: 100 objects from NASA's table that the model was not trained on.

On a Mac, LightGBM also needs OpenMP: `brew install libomp`.

## What the file must contain

An Excel workbook (`.xlsx`, 16 MB at most). The app reads the sheet called `Data`, or the first sheet if there is none. Our column names and NASA's both work.

| Column | In NASA's table | Unit |
| --- | --- | --- |
| `orbital_period` | `koi_period` | days |
| `transit_depth` | `koi_depth` | ppm (1% is 10,000 ppm) |
| `transit_duration` | `koi_duration` | hours |
| `planet_radius` | `koi_prad` | Earth radii |
| `stellar_temperature` | `koi_steff` | kelvin |

A row with a missing or impossible value gets no label, and the page says which value is the problem.

For fine-tuning, add a column `Disposition_Using_Kepler_Data` (or `koi_disposition`) with `CONFIRMED`, `CANDIDATE` or `FALSE POSITIVE`. You need at least 50 complete rows.

## How good it is

Measured on 9,201 objects around 7,927 stars, each one classified by a model that had never seen its star:

| | Right label |
| --- | --- |
| **ExoVision** | **74.3%** |
| Logistic regression on the same five columns | 56.4% |
| Always answering "false positive" | 49.8% |

| NASA's label | Objects | Found (recall) | Right when given (precision) |
| --- | --- | --- | --- |
| False positive | 4,582 | 83.8% | 82.8% |
| Candidate | 1,873 | 41.5% | 51.9% |
| Confirmed | 2,746 | 80.9% | 72.5% |

When the confidence shown is 80% or more, which is the case for 47% of the objects, the label is right 93% of the time. Below 80%, it is right 58% of the time.

These scores come from five draws. Each one sets a fifth of the stars aside for the test and trains on the others. The model in this repository is the one from the first draw, and its settings were chosen on its training stars only. It got 76.5% on its test stars, and the four other draws got between 72.8% and 74.8%.

To redo the training and the scores: `pip install -r requirements-dev.txt`, then `python train.py`.

## What fine-tuning does

It continues the training of the original model on your rows. The app then compares the two models on these rows, each row being classified by a model that was not tuned on it. The new model is used only if it finds more of your labels, and only until the server stops. The file `model.txt` never changes.

This is useful when your labels do not follow NASA's rules. In a test on 600 objects where the candidates were counted as confirmed, the share of labels found went from 83.5% to 88.8%. With NASA's own labels, fine-tuning brings little or nothing.

## Limits

- The model guesses NASA's label from five numbers. It does not look at the light curve, and it cannot confirm a planet.
- "Candidate" means that nobody has settled the question yet, so it is the hardest label to predict.
- The model was trained and tested on Kepler objects only.
- 363 objects of NASA's table have no depth, radius or temperature. They are left out of the training and of the scores.
- On the objects used for training, the model gets 81.5% right. New objects will not do as well.

## Without the page

```bash
curl -F file=@objects.xlsx -F mode=predict http://127.0.0.1:5000/api/process
```

The answer is JSON with one result per row: `predicted_label`, `confidence` and the three `probabilities`, or `problem` when the row cannot be used. With `mode=retrain`, it fine-tunes the model.

## Files

- `app.py` is the server, `classifier.py` reads the tables, classifies and fine-tunes, `templates/index.html` is the page.
- `train.py` trains the model and writes `model.txt` (the model) and `model.json` (its scores).
- `data/koi_cumulative.csv` holds eight columns of NASA's table.
- `test_app.py` holds the tests. Run them with `python -m pytest`.

## Credits

Data: [Kepler Objects of Interest, cumulative table](https://doi.org/10.26133/NEA4), NASA Exoplanet Archive, downloaded on 23 December 2026. Caltech runs the archive under contract with NASA, as part of the Exoplanet Exploration Program.

Made by **Kings of Centrale**. The code is under the [MIT licence](LICENSE).
