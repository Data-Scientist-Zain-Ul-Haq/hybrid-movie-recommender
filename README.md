# Hybrid Movie Recommendation System

Data Mining course project. A **hybrid recommender** that combines **content-based filtering** (TF-IDF + cosine similarity + k-NN) with
**collaborative filtering** (item-based k-NN and truncated SVD) on the MovieLens *latest-small* dataset, with a **Streamlit** demo app.

**Live demo:** _add your Streamlit link here after deploying (see "Deploy" below)_

## What the app does

| Tab | What you can show |
|---|---|
| For an existing user | Top-N movies for any of the 610 MovieLens users (random-user button), taste-profile chart, "because..." explanation and a model-contribution bar on every card |
| For a new user | Pick a few movies and rate them (or use a quick-start profile): cold-start recommendations without an account |
| Compare models | Content-based, Item-KNN, SVD and the hybrid side by side for the same person, plus list overlap |
| Similar movies | Content-only vs collaborative-only vs hybrid similarity side by side |
| Model results | The evaluation tables and figures produced by the notebooks |
| About | Method summary |

**Customisation (sidebar "Control panel")**

- *Quick presets:* Tuned (best offline accuracy), Personalised, Popular picks, Hidden gems, Content-heavy.
- *Recommendations:* list length, sort order, minimum match score.
- *Filters:* include / exclude genres (any or all), release-year range, minimum and maximum number of ratings, title search.
- *Hybrid model:* weights of content / item-KNN / SVD, confidence parameter, popularity weight gamma (live).
- *Appearance:* card grid or table view, 1-4 columns, accent colour (6 themes or a custom colour picker), text size, compact layout, hide Streamlit chrome, choose table columns.
- *Save / load settings:* download all settings as JSON and load them again later; recommendations can be downloaded as CSV.

## Project structure

```
hybrid-movie-recommender/
├── app.py                      Streamlit app: tabs and page layout (entry point for deployment)
├── ui/                         UI code: settings.py (state, presets, JSON), theme.py (CSS), engine.py (cached
│                               models + filtering), components.py (cards, table, charts), sidebar.py
├── setup_windows.bat           Windows: create .venv, install packages, register Jupyter kernel, run tests
├── run_app.bat                 Windows: start the app from the .venv
├── requirements.txt            runtime dependencies (used by Streamlit Cloud)
├── requirements-notebooks.txt  extra packages to re-run the notebooks
├── .streamlit/config.toml      theme / server settings
├── data/
│   ├── raw/                    MovieLens CSVs (+ README_DATA.md with citation and terms)
│   └── processed/              cleaned movies and train/val/test splits (written by notebook 02)
├── notebooks/                  run in this order
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_preprocessing_and_features.ipynb
│   ├── 03_content_based_filtering.ipynb
│   ├── 04_collaborative_filtering.ipynb
│   └── 05_hybrid_model_and_evaluation.ipynb
├── src/                        the code the notebooks AND the app share
│   ├── data.py  features.py  baseline.py  neighbors.py
│   ├── content_based.py  collaborative.py  hybrid.py
│   ├── evaluation.py  pipeline.py  config.py
├── models/config.json          tuned hyper-parameters (written by notebooks 03-05, read by the app)
├── reports/                    result tables (csv) and figures (png)
└── tests/                      pytest: model sanity tests + headless Streamlit UI tests
```

There is no virtual environment inside the project and none should be committed (`.gitignore` excludes `venv/`, `.venv/`, `env/`).
Models are not stored as pickles: the app re-trains them from the CSVs in about 3 seconds at start-up, which keeps the repository small
and avoids library-version problems.

## Method

1. **Bias baseline** - `mu + b_user + b_movie` (shrunk). All models predict the *residual* on top of it.
2. **Content-based** - each movie is a TF-IDF vector over genres, user tags and release decade. A candidate movie's residual is the similarity-weighted
   average of the user's residuals on the `k` most content-similar movies they rated (**cosine similarity**, **k-NN**).
3. **Item-based collaborative filtering** - adjusted-cosine similarity between movies computed from the rating matrix, with significance shrinkage `n/(n+beta)`.
4. **SVD collaborative filtering** - truncated SVD of the residual matrix; any user (also a brand-new one) is projected on the latent factors by ridge regression.
5. **Weighted hybrid**

   `score = baseline + w_cb*CB + c*(w_knn*KNN + w_svd*SVD) + (1-c)*(w_knn+w_svd)*CB`, with `c = n/(n+conf)` where `n` is the number of ratings of the movie.

   A movie without ratings has `c = 0`, so its prediction comes entirely from the content model (item cold-start).
6. **Popularity weight gamma** - when ordering a top-N list the movie bias is multiplied by gamma (1 = plain predicted rating). It trades offline accuracy for more personal lists.

Hyper-parameters are tuned on a validation split carved out of the training data; the test set is used once at the end.

## Results (20% held-out ratings of every user)

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (bias only / popularity) | 0.872 | 0.672 | 0.079 | 0.067 | 0.110 | 0.440 | 0.022 |
| Content-based (TF-IDF kNN) | 0.842 | 0.647 | 0.068 | 0.064 | 0.092 | 0.411 | 0.144 |
| Item-based KNN (CF) | 0.840 | 0.643 | 0.083 | 0.073 | 0.108 | 0.453 | 0.465 |
| SVD (CF) | 0.860 | 0.660 | 0.095 | **0.085** | 0.131 | 0.487 | 0.121 |
| Hybrid | **0.833** | **0.638** | **0.098** | 0.084 | **0.134** | **0.488** | 0.295 |

(Bold = best in column; Coverage is the share of the catalogue that is ever recommended and is not a "higher is better" score.)

* The hybrid has the **lowest rating-prediction error** and the **best precision, NDCG and hit-rate**; SVD is marginally ahead on recall. Ranking margins over SVD are small - this is a modest, honest gain, not a dramatic one.
* **Cold start:** for a movie with no training rating, item-KNN and SVD fall back to the baseline (RMSE about 1.00), while the content model and the hybrid reach about 0.93. Across all movie popularity levels the hybrid stays close to the best single model.
* **Tuned weights:** validation chose `w_content = 0`, i.e. on well-rated movies the collaborative models rank better than a genre/tag-only content model; the content model takes over through the confidence term for movies with few ratings.
* Lowering gamma makes lists more personal but lowers offline NDCG for every model (offline metrics reward popular movies); the hybrid stays ahead at every gamma (`reports/gamma_sensitivity_test.csv`).
* Limitations: small dataset, content limited to genres/tags/decade, random split, offline metrics only.

Details, figures and the cold-start analysis are in the notebooks, mainly `05_hybrid_model_and_evaluation.ipynb`.

## Run locally

**Windows (easiest):** double-click `setup_windows.bat` once (creates a git-ignored `.venv`, installs everything, runs the tests), then double-click `run_app.bat`.

**Any OS:** create a virtual environment **outside** the project folder (or use a git-ignored `.venv`), then:

```bash
pip install -r requirements-notebooks.txt     # or just requirements.txt to run only the app
streamlit run app.py                          # open http://localhost:8501
```

Re-run the pipeline (execute the notebooks in order; each one writes what the next one needs):

```bash
jupyter lab            # open notebooks/ and run 01 -> 05
python -m pytest -q    # optional sanity tests
```

## Deploy (free) on Streamlit Community Cloud

1. Create a **public GitHub repository** and push this folder (check that no `venv`/`.venv` folder is included):
   ```bash
   git init && git add . && git commit -m "Hybrid movie recommender"
   git branch -M main
   git remote add origin https://github.com/<your-username>/hybrid-movie-recommender.git
   git push -u origin main
   ```
2. Go to <https://share.streamlit.io>, sign in with GitHub and press **Create app**.
3. Choose your repository, branch `main`, main file path `app.py`. Under *Advanced settings* pick Python 3.11 or 3.12.
4. Press **Deploy**. The first start takes a minute (installing packages); afterwards the app trains in about 3 seconds.
5. Copy the `https://<name>.streamlit.app` link into this README and into your report.

Free apps go to sleep after some days without visitors; opening the link wakes them up. Alternative free hosts: Hugging Face Spaces (Streamlit SDK).

## Which technique is used where

| Technique | Where |
|---|---|
| Data cleaning, EDA, sparsity / long tail | notebooks 01-02, `src/data.py` |
| TF-IDF, cosine similarity | `src/features.py`, `src/content_based.py` |
| k-nearest neighbours | `src/neighbors.py` (used by content-based and item-KNN) |
| Collaborative filtering (item-based) | `src/collaborative.py` (`ItemKNNRecommender`) |
| SVD / dimensionality reduction | `src/collaborative.py` (`SVDRecommender`) |
| Hybrid (weighted + confidence switching) | `src/hybrid.py` |
| RMSE / MAE / Precision / Recall / NDCG / coverage, cold-start analysis | `src/evaluation.py`, notebook 05 |

## Credit

MovieLens data: F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015 (GroupLens Research, University of Minnesota).
