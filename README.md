# PhishGuard AI

An end-to-end machine learning phishing URL detection platform combining a **debiased 28-feature lexical classifier** with an offline **Tranco Top-10K domain reputation guardrail**, served via FastAPI, SQLite, and a live web dashboard.

**Live Demo:** [https://phishguard-ai-1-udiw.onrender.com/](https://phishguard-ai-1-udiw.onrender.com/)  
*(Hosted on Render's free tier — the first request after 15 minutes of inactivity may take ~45 seconds to wake the server.)*

---

## Dashboard Previews

### Single URL Threat Analysis & Lexical Explanations
![PhishGuard AI Single URL Phishing Scan](docs/images/single-scan-phishing.png)

### Batch Scan & SQLite Scan History
![PhishGuard AI Recent Scan History Dashboard](docs/images/scan-history-dashboard.png)

---

## Architecture

```text
Raw URL ──► Unified URL Extractor (28 scheme-independent lexical features)
                │
                ├──► Training Pipeline (StratifiedGroupKFold + Debiased HistGradientBoosting)
                │        └──► ml/artifacts/phishguard_model.joblib + model_metadata.json
                │
                └──► Hybrid Inference Engine (backend/predictor.py)
                         ├──► Layer 1: HistGB_debiased ML Probability
                         ├──► Layer 2: Offline Tranco Top-10K Reputation Guardrail
                         │             (excludes shared hosting; never overrides hard red flags)
                         └──► FastAPI Backend (/predict, /batch-predict, /history, /health)
                                  ├──► Risk Score (0–100) + Risk Level + Signal Explanations
                                  ├──► SQLite Scan History (backend/phishguard.db)
                                  └──► Web Scanner UI (frontend/)
```

---

## Engineering Highlights & Bias Audit

Building on the `LegitPhish` dataset (101,219 raw records from Mendeley Data), auditing the data surfaced four real-world ML issues that naive pipelines miss:

1. **Feature-Extraction Leakage:** 1,308 records had `subdomain_count = -1` and `domain_name_length = 0` caused by missing URL schemes—100% of them belonged to the phishing class. Excluding them prevented the classifier from memorizing parser errors (`phishguard_model_ready.csv`: 99,564 records).
2. **Domain Leakage Prevention:** Splits (80% train / 10% validation / 10% test) were created using `StratifiedGroupKFold` grouped by `tldextract` registrable domains, guaranteeing **0 overlapping domains** across train, validation, and test sets.
3. **Shortcut-Bias Removal & Debiasing:**
   - In `LegitPhish`, `https_flag == 0` is 46,552 phishing vs. 3 legitimate, and 79% of phishing rows are raw IP addresses.
   - To eliminate training-serving skew and HTTP shortcut bias, all 28 features are computed directly from raw URLs via one shared module (`ml/features/url_extractor.py`) with `https_flag` excluded from the model.
   - Capping raw-IP phishing rows and augmenting bare legitimate homepages with benign paths in `train.csv` (leaving `validation.csv` and `test.csv` untouched) lifted untouched HTTPS-only F1 from `0.8758` to `0.9790` and reduced test-set FPR from `1.07%` to `0.13%`.
4. **Hybrid Domain Reputation Guardrail:** To prevent lexical false positives on legitimate high-entropy paths (such as GitHub Gist hex hashes, `.github.io` pages, or developer ports), inference combines the ML model with an offline **Tranco Top-10K** registrable-domain check—explicitly excluding shared-hosting platforms (`godaddysites.com`, `firebaseapp.com`, `weebly.com`, etc.) and never overriding hard malicious indicators (raw IPs, `@` host obfuscation, executable/script extensions).

---

## Evaluation Results

### Untouched Test Set (`HistGB_debiased`, calibrated threshold = `0.36`)

| Evaluation Slice | Precision | Recall | F1-Score | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|
| Full Test Set (9,957 URLs) | 0.9992 | 0.9990 | 0.9991 | 1.0000 | 0.0013 |
| HTTPS-Only Slice | 0.9655 | 0.9929 | 0.9790 | 0.9999 | 0.0013 |
| Non-IP Slice | 0.9963 | 0.9956 | 0.9960 | 1.0000 | 0.0013 |

### Real-World Out-of-Distribution Smoke Test (Hybrid Engine)

- **19 / 19** correctly classified (**0 false positives** across deep paths, hex hashes, dev ports, and subdomains; **0 false negatives** across lookalike domains, raw IP payloads, abused TLDs, `@` spoofing, and shared-hosting phishing).
- Typical single-URL inference latency: **~5 ms**.

---

## Project Structure

```text
PhishGuard-AI/
├── backend/
│   ├── main.py              # FastAPI app, routes, static UI mount
│   ├── predictor.py         # Hybrid ML + Tranco reputation engine & explanations
│   ├── database.py          # SQLite scan history store
│   ├── schemas.py           # Pydantic request/response contracts
│   └── requirements.txt     # Production & ML dependencies
├── docs/
│   └── images/              # README dashboard screenshots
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
│   ├── artifacts/           # Trained joblib model, metadata JSON, Tranco Top-10K
│   └── reports/             # JSON audit & evaluation reports
├── scripts/
│   └── fetch_tranco.py      # Offline Tranco Top-10K reputation list updater
└── tests/
    └── test_api.py          # Pytest suite (extractor + API + isolated SQLite)
```

---

## Quickstart (Local)

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate   # Git Bash on Windows

# 2. Install dependencies
pip install -r backend/requirements.txt

# 3. Run automated tests
pytest -v

# 4. Start the API + Web Dashboard
python -m uvicorn backend.main:app --reload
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

---

## Known Limitations & Future Work

- **Dataset Path Distribution:** Legitimate URLs in `LegitPhish` are heavily skewed toward bare homepages. Blending a larger real-world deep-path benign crawl (e.g., Tranco + CommonCrawl) with `LegitPhish` would further improve lexical-only generalization on lesser-known domains outside the Top-10K.
- **Offline Lexical + Reputation Scope:** Predictions are intentionally sub-10ms offline checks without live network calls. Adding optional async DNS/WHOIS domain-age and SSL certificate inspection would strengthen detection on brand-new lookalike domains.
