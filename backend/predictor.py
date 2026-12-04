import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set
from urllib.parse import urlsplit

import joblib
import pandas as pd
from tldextract import TLDExtract

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.features.url_extractor import FEATURE_NAMES, extract_url_features

ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "phishguard_model.joblib"
META_PATH = ARTIFACTS_DIR / "model_metadata.json"
TRANCO_PATH = ARTIFACTS_DIR / "tranco_top10k.txt"

_TLD_EXTRACTOR = TLDExtract(suffix_list_urls=())

SHARED_HOSTING_DOMAINS = {
    "godaddysites.com", "blogspot.com", "wordpress.com", "wixsite.com",
    "weebly.com", "firebaseapp.com", "web.app", "herokuapp.com",
    "netlify.app", "vercel.app", "pages.dev", "000webhostapp.com",
    "glitch.me", "repl.co", "ngrok.io", "trycloudflare.com",
    "duckdns.org", "ddns.net", "serveo.net", "azurewebsites.net",
    "appspot.com", "workers.dev", "bit.ly", "tinyurl.com", "t.co",
}


def _extract_registrable_root(url: str) -> str:
    candidate = url.strip()
    candidate = candidate if "://" in candidate else "http://" + candidate
    hostname = (urlsplit(candidate).hostname or "").lower().rstrip(".")
    if not hostname:
        return ""
    ext = _TLD_EXTRACTOR(hostname)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}"
    return hostname


def _risk_level_from_score(score: int) -> str:
    if score >= 80:
        return "CRITICAL"
    if score >= 52:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"


def _build_explanations(
    url: str,
    features: Dict[str, float | int],
    trusted_root: str | None = None,
) -> List[Dict]:
    signals: List[Dict] = []

    if trusted_root:
        signals.append({
            "feature": "domain_reputation",
            "value": 1,
            "severity": "low",
            "reason": f"Registrable domain '{trusted_root}' is verified in the Tranco Top-10K reputation list.",
        })

    if features["has_ip_address"] == 1:
        signals.append({
            "feature": "has_ip_address",
            "value": 1,
            "severity": "high",
            "reason": "URL uses a raw IP address instead of a registered domain name.",
        })

    if features["suspicious_keyword_count"] >= 2:
        signals.append({
            "feature": "suspicious_keyword_count",
            "value": features["suspicious_keyword_count"],
            "severity": "high",
            "reason": f"Contains {features['suspicious_keyword_count']} credential/brand phishing keywords.",
        })
    elif features["suspicious_keyword_count"] == 1:
        signals.append({
            "feature": "suspicious_keyword_count",
            "value": 1,
            "severity": "medium",
            "reason": "Contains a sensitive account/login keyword in the URL.",
        })

    if features["has_suspicious_tld"] == 1:
        signals.append({
            "feature": "has_suspicious_tld",
            "value": 1,
            "severity": "high",
            "reason": "Uses a top-level domain frequently abused in phishing campaigns.",
        })

    if features["has_suspicious_extension"] == 1:
        signals.append({
            "feature": "has_suspicious_extension",
            "value": 1,
            "severity": "high",
            "reason": "Path ends with an executable or script file extension.",
        })

    if features["at_symbol_count"] > 0:
        signals.append({
            "feature": "at_symbol_count",
            "value": features["at_symbol_count"],
            "severity": "high",
            "reason": "Contains '@' symbol, which can disguise the actual destination host.",
        })

    if features["subdomain_count"] >= 3:
        signals.append({
            "feature": "subdomain_count",
            "value": features["subdomain_count"],
            "severity": "medium",
            "reason": f"Deep subdomain chain ({features['subdomain_count']} subdomains) often used to mimic trusted brands.",
        })

    if features["has_hyphen_in_domain"] == 1 and not trusted_root:
        signals.append({
            "feature": "has_hyphen_in_domain",
            "value": 1,
            "severity": "medium",
            "reason": "Hyphenated domain/subdomain pattern commonly seen in lookalike domains.",
        })

    if features["url_length"] >= 75 and not trusted_root:
        signals.append({
            "feature": "url_length",
            "value": features["url_length"],
            "severity": "medium",
            "reason": f"Unusually long URL ({features['url_length']} characters), often used to hide malicious paths.",
        })

    if features["digit_ratio"] >= 0.20 and not trusted_root:
        signals.append({
            "feature": "digit_ratio",
            "value": round(float(features["digit_ratio"]), 4),
            "severity": "medium",
            "reason": f"High proportion of digits ({features['digit_ratio'] * 100:.1f}%) in the URL.",
        })

    if features["has_double_slash_in_path"] == 1:
        signals.append({
            "feature": "has_double_slash_in_path",
            "value": 1,
            "severity": "medium",
            "reason": "Contains '//' inside the path, a common redirect obfuscation pattern.",
        })

    if url.strip().lower().startswith("http://"):
        signals.append({
            "feature": "scheme_advisory",
            "value": 0,
            "severity": "low",
            "reason": "Advisory: Uses unencrypted HTTP (excluded from ML model to avoid shortcut bias).",
        })

    if not signals:
        signals.append({
            "feature": "structural_check",
            "value": 0,
            "severity": "low",
            "reason": "No high-risk lexical or structural phishing patterns detected.",
        })

    return signals


class PhishGuardPredictor:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        meta_path: Path = META_PATH,
        tranco_path: Path = TRANCO_PATH,
    ):
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.tranco_path = Path(tranco_path)
        self.model = None
        self.metadata: Dict = {}
        self.feature_names: List[str] = FEATURE_NAMES
        self.threshold: float = 0.36
        self.phish_class_index: int = 0
        self.trusted_domains: Set[str] = set()

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        self.model = joblib.load(self.model_path)
        self.phish_class_index = list(self.model.classes_).index(0)

        if self.meta_path.exists():
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.feature_names = self.metadata.get("feature_names", FEATURE_NAMES)
            self.threshold = float(self.metadata.get("phishing_probability_threshold", 0.36))

        if self.tranco_path.exists():
            self.trusted_domains = {
                line.strip().lower()
                for line in self.tranco_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict_one(self, url: str) -> Dict:
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded.")

        start = time.perf_counter()
        features = extract_url_features(url)
        row_df = pd.DataFrame([features], columns=self.feature_names)

        raw_prob = float(self.model.predict_proba(row_df)[0, self.phish_class_index])

        # Layer 2: Tranco domain reputation check (never overrides hard malicious indicators)
        root_domain = _extract_registrable_root(url)
        has_hard_red_flag = (
            features["has_ip_address"] == 1
            or features["at_symbol_count"] > 0
            or features["has_suspicious_extension"] == 1
        )
        is_trusted_root = (
            bool(root_domain)
            and root_domain in self.trusted_domains
            and root_domain not in SHARED_HOSTING_DOMAINS
            and not has_hard_red_flag
        )

        # Dampen lexical false positives on verified Tranco root domains
        phish_prob = raw_prob * 0.10 if is_trusted_root else raw_prob

        verdict = "phishing" if phish_prob >= self.threshold else "legitimate"
        risk_score = int(round(phish_prob * 100))
        risk_level = _risk_level_from_score(risk_score)
        explanations = _build_explanations(
            url, features, trusted_root=root_domain if is_trusted_root else None
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "url": url.strip(),
            "verdict": verdict,
            "phishing_probability": round(phish_prob, 4),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "threshold_used": self.threshold,
            "explanations": explanations,
            "features": features,
            "latency_ms": latency_ms,
        }