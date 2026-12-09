# Movie Recommendation System – Member 3

This starter project demonstrates MLflow experiment tracking and evaluation
for a content-based movie recommender using TF-IDF and cosine similarity.

## Setup (Windows PowerShell)

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by PowerShell policy, use the environment's Python
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install packages:

```powershell
python -m pip install -r requirements.txt
```

## Run Member 3 experiments

From the project root:

```powershell
python run_experiments.py
```

The script runs three configurations and logs parameters and evaluation
metrics to the local `mlruns` tracking store.

## Open the MLflow dashboard

Open a second terminal in the project root and run:

```powershell
python -m mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Then open http://127.0.0.1:5000 in your browser.

Press Ctrl+C in the dashboard terminal when finished.

## Metrics recorded

- `catalog_coverage`: fraction of the movie catalog that appears in at least
  one recommendation list.
- `intra_list_diversity`: one minus the average pairwise cosine similarity
  among movies in each recommendation list. Higher means more varied lists.
- `mean_recommendation_similarity`: average cosine similarity between each
  input movie and its recommended movies. This is descriptive, not a standalone
  quality score; high similarity can also produce repetitive recommendations.
- `evaluation_time_seconds`: time spent generating recommendation lists and
  calculating these evaluation metrics (not model training time).

## Important integration note

`data/sample_movies.csv` is only temporary sample data so Member 3 can work
before the team dataset is ready. Later, replace it with Member 1's processed
dataset and adapt `load_movies()` to the actual column names. Once Member 2's
recommendation code is ready, integrate their exact model-building and
recommendation functions here rather than maintaining two separate models.

These metrics are internal diagnostics. For a stronger evaluation, the team
should also prepare a small human-checked set of relevant movie pairs or
relevance judgments and report precision/recall or ranking metrics where
appropriate. Do not describe cosine similarity alone as recommendation accuracy.
