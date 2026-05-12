# cs163-group18-winfactors

CS 163, Group 18: "What Makes a Champion Win?" An analysis of what drives
victory in League of Legends Challenger-tier matches. We collect roughly 635K
player-match rows from the Riot Games API, engineer 16 per-player features,
fit per-champion L1-regularized logistic regression models across 172
champions, then cluster the resulting coefficient vectors using Ward linkage
with silhouette-chosen *k* and visualize the structure with PCA.

This repository holds the data pipeline, modeling notebooks, and dataset. The
public-facing site lives in a separate repository,
[cs163-group18](https://github.com/jimmyval123/cs163-group18), and is deployed
to Google App Engine.

Live site: https://cs-163-group-18.wl.r.appspot.com/

---

## 1. Repository layout

```
cs163-group18-winfactors/
├── data/
│   └── match_data/
│       └── challenger_matches.csv      # ~635K rows, one player-match per row
├── src/
│   ├── draft_pipeline.ipynb            # data collection: Riot API to CSV
│   ├── analysis_and_visualization.ipynb # feature engineering, modeling, plots
│   └── riot_api_key.txt                # gitignored; provide your own
├── .gitignore
├── LICENSE
└── README.md
```

| Directory | Purpose |
|---|---|
| `data/match_data/` | Flat CSV output of the collection pipeline. One row per player per match, ten rows per game. The directory is `.gitignored`; regenerate the CSV locally by running `src/draft_pipeline.ipynb`. |
| `src/` | All processing code. Two notebooks: one builds the dataset from the Riot API, the other handles analysis, modeling, and figure generation. The Riot API key lives here as a one-line text file and is not committed. |

---

## 2. Setup

### Requirements

- Python 3.11 or newer (developed against 3.13)
- Jupyter (Lab or Notebook)
- `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`,
  `plotly`, `requests`, `tqdm`
- A Riot Games API key from https://developer.riotgames.com/

### Install

```bash
python -m venv .venv
.venv\Scripts\activate              # PowerShell: .venv\Scripts\Activate.ps1
pip install pandas numpy scikit-learn scipy matplotlib seaborn plotly requests tqdm jupyter
```

### API key

Create `src/riot_api_key.txt` containing a single line with your Riot API key.
The data-collection notebook reads it from this path. The file is gitignored.

---

## 3. End-to-end pipeline

```
Riot Games API
      │  (1)  draft_pipeline.ipynb
      ▼
Challenger summoner list  →  recent match IDs  →  per-match player rows
      │
      ▼
data/match_data/challenger_matches.csv          (~635K rows × ~50 cols)
      │  (2)  analysis_and_visualization.ipynb
      ▼
Feature engineering         (27 raw to 16 selected; 4 derived: nonCsGold,
                             damageEfficiency, mitigationRatio,
                             physicalDamageRatio)
      │
      ▼
Per-role split → per-champion logistic regression (L1 / Lasso, standardized)
      │
      ├──→ champion-level coefficient matrix (172 × 16)
      │
      ▼
Ward agglomerative clustering on coefficient vectors
   (silhouette score chooses k)  +  PCA projection for visualization
      │
      ▼
Plotly figures and summary tables embedded directly into index.html
      │  (3)  manual copy to the website repo
      ▼
cs163-group18/index.html  →  gcloud app deploy  →  App Engine
      │
      ▼
https://cs-163-group-18.wl.r.appspot.com/
```

### Step 1: Data collection (`src/draft_pipeline.ipynb`)

Pulls the Challenger leaderboard, walks each player's recent match history,
fetches per-match detail from the `match-v5` endpoint, and flattens the ten
participants per match into rows. Rate-limited, with `tqdm` progress and key
rotation. Writes `data/match_data/challenger_matches.csv`.

### Step 2: Analysis and modeling (`src/analysis_and_visualization.ipynb`)

Loads the CSV, builds the derived features, drops redundant columns, splits
by `teamPosition` role, standardizes features within each role, and fits an
L1 logistic-regression model per champion-role pair. Champion-level
coefficient vectors are clustered with Ward linkage, and silhouette score
selects the number of clusters. PCA produces the two-dimensional scatter
visualizations shown on the site.

### Step 3: Publication

The notebook generates Plotly figures as embedded HTML and writes them into
the site template. The resulting static `index.html` is committed to the
website repo and deployed with `gcloud app deploy`.

---

## 4. System design

The architecture is minimal. All heavy computation runs offline in the
notebooks, and the deployed site is static.

```
   ┌─────────────────────────┐         ┌──────────────────────────┐
   │  Local dev machine      │         │  Google App Engine       │
   │                         │         │  (cs-163-group-18)       │
   │  ┌───────────────────┐  │ deploy  │                          │
   │  │ Jupyter notebooks │──┼────────►│  Static handlers serve   │
   │  │  + Riot API key   │  │ gcloud  │  index.html (Plotly      │
   │  └─────────┬─────────┘  │ app     │  figures embedded inline)│
   │            │            │ deploy  │                          │
   │            ▼            │         │           ▲              │
   │  challenger_matches.csv │         │           │ HTTPS        │
   │            │            │         │           │              │
   │            ▼            │         │   ┌───────┴───────┐      │
   │  index.html (built)     │         │   │   Visitors    │      │
   │            │            │         │   └───────────────┘      │
   │            └────────────┼─────────►                          │
   │                         │         │                          │
   └─────────────────────────┘         └──────────────────────────┘
            ▲
            │ requests (collection only)
            │
       Riot Games API
```

### Connections

The site has no runtime dependency on cloud storage or an inference service.
Models are trained offline, and their outputs are written into static figures
and tables that ship inside `index.html`. The Riot API is contacted only from
the local notebook environment, never from the deployed site.

### Current scaling

App Engine Standard auto-scales static-file serving by default. With no
application backend and figures pre-rendered, the production site handles
arbitrary read load on Google's infrastructure with no intervention from us.
Hosting stays within the free tier.

### Expected scaling if extended

The likely growth paths and how we would handle them:

- Larger dataset or more frequent refresh: move `challenger_matches.csv` to a
  GCS bucket, parallelize the collection notebook across multiple Riot API
  keys (the bottleneck is rate limits, not compute), and schedule it via
  Cloud Scheduler and a Cloud Run Job.
- Interactive per-query predictions: wrap the trained per-champion models in
  a Cloud Run inference service (FastAPI plus Docker) and have the website
  call it via fetch (see Section 5).
- Higher site traffic: the static deploy already scales horizontally on App
  Engine, so no change is needed until we approach the free-tier egress cap.

---

## 5. Inference service

There is no inference service deployed. This project does not include a
Docker container or a hosted prediction endpoint. All model training happens
in `src/analysis_and_visualization.ipynb`, and the outputs (feature
coefficients, cluster assignments, PCA projections) are exported as Plotly
figures embedded directly in the static site. The trained `sklearn` models
themselves are not persisted or served.

If we were to add inference, for example to predict win probability for a
champion given a hypothetical player stat line, the design would look like
this:

- Training code (today): `src/analysis_and_visualization.ipynb`, specifically
  the per-champion logistic regression fit cell.
- Docker location: a new `inference/` directory in this repo containing
  `Dockerfile`, `app.py` (FastAPI), and a `models/` subdirectory of pickled
  per-champion coefficient vectors.
- Service contract:
  - `POST /predict`: body `{champion, role, features: {kda, visionScore, ...}}`, returns `{win_probability}`.
  - `GET /champions`: lists available champions and the features each model expects.
  - `GET /healthz`: liveness probe.
- Deploy target: Google Cloud Run, with the App Engine front-end calling the
  Cloud Run URL.

---

## 6. Cloud-stored data

Nothing in this project reads from or writes to cloud storage at runtime. The
dataset (`data/match_data/challenger_matches.csv`) sits on the local
filesystem during analysis. The website is static, so everything a visitor
sees is pre-rendered into `index.html` as inline Plotly JSON.

If we extended the project to a refreshable dashboard:

- What we would store: the raw match CSV, the per-champion coefficient table,
  and the PCA and cluster artifacts as Parquet or JSON.
- Where: a Google Cloud Storage bucket, partitioned by collection date.
- How the site would consume it: the page would fetch the smaller JSON
  artifacts (coefficients, cluster labels, and PCA coordinates, totaling a
  few hundred KB) from a public GCS bucket on load and render Plotly
  client-side, instead of baking figures into HTML at build time.

---

## 7. Website

- URL: https://cs-163-group-18.wl.r.appspot.com/
- Source: [`cs163-group18`](https://github.com/jimmyval123/cs163-group18) (`index.html` and `app.yaml`)
- Hosting: Google App Engine Standard, Python 3.13 runtime, static handlers only
- Deploy command: `gcloud app deploy` from the website repo root
