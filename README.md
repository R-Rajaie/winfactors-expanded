# cs163-group18-winfactors

CS 163, Group 18 — *"What Makes a Champion Win?"* A data-driven analysis of what
drives victory in League of Legends Challenger-tier matches. We collect ~635K
player-match rows via the Riot Games API, engineer 16 per-player features, fit
per-champion L1-regularized logistic regression models for 172 champions, then
cluster the resulting coefficient vectors (Ward linkage, silhouette-chosen *k*)
and visualize the structure with PCA.

This repo holds the **data pipeline, modeling notebooks, and dataset**. The
public-facing site lives in a separate repo
([cs163-group18](https://github.com/jimmyval123/cs163-group18)) and is deployed
to Google App Engine.

**Live site:** https://cs-163-group-18.wl.r.appspot.com/

---

## 1. Repository layout

```
cs163-group18-winfactors/
├── data/
│   └── match_data/
│       └── challenger_matches.csv      # ~635K rows, one player-match per row
├── src/
│   ├── draft_pipeline.ipynb            # data collection: Riot API → CSV
│   ├── analysis_and_visualization.ipynb # feature engineering, modeling, plots
│   └── riot_api_key.txt                # gitignored — provide your own
├── .gitignore
├── LICENSE
└── README.md
```

| Directory | Purpose |
|---|---|
| `data/match_data/` | Flat CSV output of the collection pipeline. One row per player per match (10 rows per game). The directory is `.gitignored` — regenerate the CSV locally by running `src/draft_pipeline.ipynb`. |
| `src/` | All processing code. Two notebooks: one builds the dataset from the Riot API, the other does all analysis, modeling, and figure generation. Riot API key lives here as a one-line text file (not committed). |

---

## 2. Setup

**Requirements**

- Python 3.11+ (developed against 3.13)
- Jupyter (Lab or Notebook)
- `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `plotly`,
  `requests`, `tqdm`
- A Riot Games API key (https://developer.riotgames.com/)

**Install**

```bash
python -m venv .venv
.venv\Scripts\activate              # PowerShell: .venv\Scripts\Activate.ps1
pip install pandas numpy scikit-learn scipy matplotlib seaborn plotly requests tqdm jupyter
```

**API key**

Create `src/riot_api_key.txt` containing a single line — your Riot API key. The
data-collection notebook reads it from this path. The file is gitignored.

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
Feature engineering         (27 raw → 16 selected; 4 derived: nonCsGold,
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
Plotly figures + summary tables embedded directly into index.html
      │  (3)  manual copy to the website repo
      ▼
cs163-group18/index.html  →  gcloud app deploy  →  App Engine
      │
      ▼
https://cs-163-group-18.wl.r.appspot.com/
```

**Step 1 — Data collection (`src/draft_pipeline.ipynb`)**
Pulls the Challenger leaderboard, walks each player's recent match history,
fetches per-match detail from the `match-v5` endpoint, and flattens 10
participants per match into rows. Rate-limited with `tqdm` progress and key
rotation. Writes `data/match_data/challenger_matches.csv`.

**Step 2 — Analysis & modeling (`src/analysis_and_visualization.ipynb`)**
Loads the CSV, builds derived features, drops redundant ones, splits by
`teamPosition` role, standardizes features within role, and fits an L1
logistic-regression model per (champion, role). Champion-level coefficient
vectors are clustered with Ward linkage; silhouette score selects *k*.
PCA is used for the 2-D scatter visualizations on the site.

**Step 3 — Publication**
The notebook generates Plotly figures as embedded HTML and writes them into
the site template. The resulting static `index.html` is committed to the
website repo and deployed with `gcloud app deploy`.

---

## 4. System design

The system is intentionally minimal — all heavy computation happens **offline**
in the notebooks, and the deployed site is fully static.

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

**Connections.** The site has *no* runtime dependency on cloud storage or an
inference service. Models are trained offline; their outputs are baked into
static figures and tables that ship inside `index.html`. The Riot API is only
contacted from the local notebook environment, never from the deployed site.

**Scaling — current.** App Engine standard auto-scales static-file serving by
default. With no application backend and figures pre-rendered, the production
site handles arbitrary read load on Google's infrastructure with no
intervention from us. Cost is essentially the free tier.

**Scaling — expected if we extended this.** The natural growth paths and how
we would handle them:

- *Larger dataset / more frequent refresh.* Move `challenger_matches.csv` to a
  GCS bucket, parallelize the collection notebook across multiple Riot API
  keys (the bottleneck is rate limits, not compute), and schedule it via Cloud
  Scheduler + Cloud Run Job.
- *Interactive per-query predictions.* Wrap the trained per-champion models in
  a Cloud Run inference service (FastAPI + Docker) and have the website hit it
  via fetch — see §5.
- *Higher site traffic.* The static deploy already scales horizontally on GAE;
  no change needed until we hit the GAE free-tier egress cap.

---

## 5. Inference service

**Not currently deployed.** This project does **not** have a Docker container
or a hosted inference service. All model training happens in
`src/analysis_and_visualization.ipynb`, and the outputs — feature
coefficients, cluster assignments, PCA projections — are exported as Plotly
figures embedded directly in the static site. The trained `sklearn` models
themselves are not persisted or served.

If we were to add inference (e.g., "given a hypothetical player stat line,
predict win probability for champion X"), the most natural shape would be:

- **Location of training code (today):** `src/analysis_and_visualization.ipynb`
  (the per-champion LR fit cell).
- **Where Docker would live:** a new `inference/` directory in this repo with
  `Dockerfile`, `app.py` (FastAPI), and a `models/` subdir containing pickled
  per-champion coefficient vectors.
- **Service contract.**
  - `POST /predict` — body: `{champion: str, role: str, features: {kda: ..., visionScore: ..., ...}}` → `{win_probability: float}`.
  - `GET /champions` — list available champions and the features each model expects.
  - `GET /healthz` — liveness probe.
- **Deploy target.** Google Cloud Run, with the GAE front-end fetching against
  the Cloud Run URL.

---

## 6. Cloud-stored data

**Not currently used.** Nothing in this project reads from or writes to cloud
storage at runtime. The dataset (`data/match_data/challenger_matches.csv`)
lives on the local filesystem during analysis. The website is purely static —
all data the visitor sees is pre-rendered into `index.html` as inline Plotly
JSON.

If we extended this to a refreshable dashboard:

- *What we would store:* the raw match CSV, the per-champion coefficient
  table, and the PCA / cluster artifacts (as Parquet or JSON).
- *Where:* a Google Cloud Storage bucket, partitioned by collection date.
- *How the site would consume it:* the page would fetch the small JSON
  artifacts (coefficients + cluster labels + PCA coordinates, a few hundred KB
  total) from a public GCS bucket on load and render Plotly client-side,
  instead of baking figures into HTML at build time.

---

## 7. Website

- **URL:** https://cs-163-group-18.wl.r.appspot.com/
- **Source:** [`cs163-group18`](https://github.com/jimmyval123/cs163-group18) (`index.html` + `app.yaml`)
- **Hosting:** Google App Engine Standard (Python 3.13 runtime, static handlers only)
- **Deploy command:** `gcloud app deploy` from the website repo root
