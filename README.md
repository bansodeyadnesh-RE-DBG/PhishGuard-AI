# PhishGuard AI

An end-to-end machine learning phishing URL detection system featuring domain-aware data splitting, shortcut-bias auditing, a unified 28-feature lexical extractor, a FastAPI inference & SQLite history backend, and a live web dashboard.

## Architecture

```text
Raw URL ──► Unified URL Extractor (28 scheme-independent features)
                │
                ├──► Training Pipeline (StratifiedGroupKFold + Debiased HistGradientBoosting)
                │        └──► ml/artifacts/phishguard_model.joblib + model_metadata.json
                │
                └──► FastAPI Backend (/predict, /batch-predict, /history, /health)
                         ├──► Risk Score (0–100) + Risk Level + Lexical Explanations
                         ├──► SQLite Scan History (backend/phishguard.db)
                         └──► Web Scanner UI (frontend/)
```

## Engineering Highlights & Bias Audit

Building on the `LegitPhish` dataset (101,219 raw records from Mendeley Data), auditing the data surfaced three critical issues that naive pipelines miss:

1. **Feature-Extraction Leakage:** 1,308 records had `subdomain_count = -1` and `domain_name_length = 0` caused by missing URL schemes—100% of them belonged to the phishing class. Excluding them prevented the classifier from memorizing parser errors (`phishguard_model_ready.csv`: 99,564 records).
2. **Domain Leakage Prevention:** Splits (80% train / 10% validation / 10% test) were created using `StratifiedGroupKFold` grouped by `tldextract` registrable domains, guaranteeing **0 overlapping domains** across train, validation, and test sets.
3. **Shortcut-Bias Removal & Debiasing:**
   - In `LegitPhish`, `https_flag == 0` is 46,552 phishing vs. 3 legitimate, and 79% of phishing rows are raw IP addresses.
   - To eliminate training-serving skew and HTTP shortcut bias, all 28 features are computed directly from raw URLs via one shared module (`ml/features/url_extractor.py`) with `https_flag` excluded from the model.
   - Capping raw-IP phishing rows and augmenting bare legitimate homepages with benign paths in `train.csv` (leaving `validation.csv` and `test.csv` untouched) cut out-of-distribution false positives on real-world URLs from 70% to 20% while improving untouched test-set performance.

### Untouched Test Set Results (`HistGB_debiased`, threshold = `0.36`)

| Evaluation Slice | Precision | Recall | F1-Score | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|
| Full Test Set (9,957 URLs) | 0.9992 | 0.9990 | 0.9991 | 1.0000 | 0.0013 |
| HTTPS-Only Slice | 0.9655 | 0.9929 | 0.9790 | 0.9999 | 0.0013 |
| Non-IP Slice | 0.9963 | 0.9956 | 0.9960 | 1.0000 | 0.0013 |

## Project Structure

```text
PhishGuard-AI/
├── backend/
│   ├── main.py              # FastAPI app, routes, static UI mount
│   ├── predictor.py         # Model loader, risk scoring, signal explanations
│   ├── database.py          # SQLite scan history store
│   └── schemas.py           # Pydantic request/response contracts
├── frontend/
│   ├── index.html           # Single & batch scanner dashboard
│   ├── styles.css
│   └── app.js
├── ml/
│   ├── preprocessing/       # Cleaning, anomaly audit, domain-aware splitting
│   ├── analysis/            # Correlation, bias ablation, real-world smoke tests
│   ├── features/
│   │   └── url_extractor.py # Shared 28-feature lexical extractor
│   ├── training/            # Baseline comparison & debiased training pipeline
│   ├── artifacts/           # Trained joblib model & metadata JSON
│   └── reports/             # JSON audit & evaluation reports
├── tests/
│   └── test_api.py          # Pytest suite (extractor + API + SQLite isolation)
└── requirements.txt
```

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate   # Git Bash on Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated tests
pytest -v

# 4. Start the API + Web Dashboard
uvicorn backend.main:app --reload
```

- **Web Dashboard:** `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model load status, feature count, and active threshold |
| `POST` | `/predict` | Scan a single URL; returns verdict, risk score (0–100), and explanations |
| `POST` | `/batch-predict` | Scan up to 100 URLs in one request |
| `GET` | `/history?limit=20` | Retrieve aggregate scan counts and recent SQLite history |

## Known Limitations & Future Work

- **Dataset Path Distribution:** Legitimate URLs in `LegitPhish` are heavily skewed toward bare homepages. Blending a real-world deep-path benign crawl (e.g., Tranco + CommonCrawl) with `LegitPhish` would further reduce false positives on short-domain deep paths.
- **Lexical-Only Scope:** Predictions are intentionally sub-10ms lexical/structural checks without live network calls. Adding optional async DNS/WHOIS age and SSL certificate inspection would strengthen detection on newly registered domains.