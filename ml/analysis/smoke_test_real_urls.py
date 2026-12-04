import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.predictor import PhishGuardPredictor
from ml.features.url_extractor import extract_features_dataframe

TRAIN_PATH = BASE_DIR / "ml" / "datasets" / "train.csv"

REAL_WORLD_URLS = [
    # Legitimate URLs (diverse patterns: root, subdomains, digits, paths, queries)
    ("LEGIT", "https://gist.github.com/demersdesigns/4442cd84c1cc6c5ccda9b19eac1ba52b"),
    ("LEGIT", "https://example.github.io/README.md"),
    ("LEGIT", "https://example.com:8000/search?q=tabby"),
    ("LEGIT", "https://stackoverflow.com/questions/tagged/python"),
    ("LEGIT", "https://docs.python.org/3/library/sqlite3.html"),
    ("LEGIT", "https://github.com/fastapi/fastapi"),
    ("LEGIT", "https://en.wikipedia.org/wiki/Phishing"),
    ("LEGIT", "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/404"),
    ("LEGIT", "https://www.amazon.in/dp/B09G9HD6PD"),
    ("LEGIT", "https://mail.google.com/mail/u/0/#inbox"),
    ("LEGIT", "https://colab.research.google.com/notebooks/intro.ipynb"),
    ("LEGIT", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
    ("LEGIT", "https://learn.microsoft.com/en-us/windows/wsl/install"),
    # Realistic Phishing URLs
    ("PHISH", "https://secure-paypal-login.verify-account.xyz/webscr/update.php?id=8821"),
    ("PHISH", "http://192.168.1.45/bins/payload.exe"),
    ("PHISH", "https://login-microsoft-365.support-auth.top/verify/session"),
    ("PHISH", "https://keraekken-loagginnusa.godaddysites.com/"),
    ("PHISH", "https://appleid.apple.com.verify-billing.club/signin.php"),
    ("PHISH", "http://sbi-kyc-update-alert.online/confirm-account?user=99120"),
]

predictor = PhishGuardPredictor()
predictor.load()

print("=" * 92)
print("                 PHISHGUARD AI - REAL-WORLD URL SMOKE TEST")
print("=" * 92)
print(f"{'Expected':<9} {'Predicted':<11} {'Prob':>7} {'Score':>6}  URL")
print("-" * 92)

fp_urls = []
fn_urls = []

for expected, url in REAL_WORLD_URLS:
    res = predictor.predict_one(url)
    pred = "PHISH" if res["verdict"] == "phishing" else "LEGIT"
    mark = "OK" if pred == expected else "MISS <--"
    print(f"{expected:<9} {pred:<11} {res['phishing_probability']:>7.4f} {res['risk_score']:>5}   {url}  [{mark}]")
    if expected == "LEGIT" and pred == "PHISH":
        fp_urls.append((url, res))
    elif expected == "PHISH" and pred == "LEGIT":
        fn_urls.append((url, res))

print("\nSummary:")
print(f"  False Positives (Legit flagged as Phish) : {len(fp_urls)} / 10")
print(f"  False Negatives (Phish missed as Legit)  : {len(fn_urls)} / 6")

if fp_urls:
    print("\n[Diagnostic] Comparing first False Positive against Train medians (Legit vs Phish):")
    train_df = pd.read_csv(TRAIN_PATH)
    # Sample 10k rows for fast median comparison
    sample_train = train_df.sample(n=min(10000, len(train_df)), random_state=42)
    X_sample = extract_features_dataframe(sample_train["URL"])
    X_sample["ClassLabel"] = sample_train["ClassLabel"].values

    legit_med = X_sample[X_sample["ClassLabel"] == 1].drop(columns=["ClassLabel"]).median()
    phish_med = X_sample[X_sample["ClassLabel"] == 0].drop(columns=["ClassLabel"]).median()

    fp_url, fp_res = fp_urls[0]
    print(f"  Inspecting: {fp_url} (prob={fp_res['phishing_probability']})")
    print(f"  {'Feature':<28} {'URL Val':>10} {'Legit Med':>10} {'Phish Med':>10}")
    print("  " + "-" * 62)
    for feat, val in fp_res["features"].items():
        if val != legit_med[feat]:
            print(f"  {feat:<28} {float(val):>10.3f} {float(legit_med[feat]):>10.3f} {float(phish_med[feat]):>10.3f}")