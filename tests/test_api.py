import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend import main as backend_main
from backend.database import ScanDatabase
from ml.features.url_extractor import FEATURE_NAMES, extract_url_features


@pytest.fixture()
def client(tmp_path, monkeypatch):
    test_db = ScanDatabase(db_path=tmp_path / "test_phishguard.db")
    monkeypatch.setattr(backend_main, "db", test_db)
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_feature_extractor_schema():
    feats = extract_url_features("https://github.com/fastapi/fastapi")
    assert list(feats.keys()) == FEATURE_NAMES
    assert len(feats) == 28
    assert feats["has_ip_address"] == 0
    assert feats["subdomain_count"] == 0


def test_feature_extractor_rejects_invalid_url():
    with pytest.raises(ValueError):
        extract_url_features("Offline")


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_count"] == 28


def test_predict_legitimate_and_phishing(client):
    legit_resp = client.post(
        "/predict",
        json={"url": "https://stackoverflow.com/questions/tagged/python"},
    )
    assert legit_resp.status_code == 200
    legit_data = legit_resp.json()
    assert legit_data["verdict"] == "legitimate"
    assert 0 <= legit_data["risk_score"] <= 100
    assert len(legit_data["explanations"]) >= 1

    phish_resp = client.post(
        "/predict",
        json={"url": "https://secure-paypal-login.verify-account.xyz/webscr/update.php?id=8821"},
    )
    assert phish_resp.status_code == 200
    phish_data = phish_resp.json()
    assert phish_data["verdict"] == "phishing"
    assert phish_data["risk_score"] >= 52


def test_predict_invalid_url_returns_422(client):
    resp = client.post("/predict", json={"url": "Offline"})
    assert resp.status_code == 422


def test_batch_predict_and_history_persistence(client):
    batch_resp = client.post(
        "/batch-predict",
        json={
            "urls": [
                "https://docs.python.org/3/library/sqlite3.html",
                "http://192.168.1.45/bins/payload.exe",
            ]
        },
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert batch_data["total"] == 2
    assert batch_data["phishing_count"] == 1
    assert batch_data["legitimate_count"] == 1

    hist_resp = client.get("/history?limit=10")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert hist_data["total_scans"] == 2
    assert len(hist_data["recent"]) == 2