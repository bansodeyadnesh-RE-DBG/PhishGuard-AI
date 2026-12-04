import io
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = BASE_DIR / "ml" / "artifacts" / "tranco_top10k.txt"
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
TOP_N = 10000

# Shared hosting / free site builders where untrusted users host arbitrary pages
EXCLUDED_SHARED_HOSTS = {
    "godaddysites.com", "blogspot.com", "wordpress.com", "wixsite.com",
    "weebly.com", "firebaseapp.com", "web.app", "herokuapp.com",
    "netlify.app", "vercel.app", "pages.dev", "000webhostapp.com",
    "glitch.me", "repl.co", "ngrok.io", "trycloudflare.com",
    "duckdns.org", "ddns.net", "serveo.net", "azurewebsites.net",
    "appspot.com", "workers.dev", "bit.ly", "tinyurl.com", "t.co",
}


def main():
    print(f"Downloading Tranco Top-{TOP_N} list from {TRANCO_ZIP_URL}...")
    req = urllib.request.Request(
        TRANCO_ZIP_URL,
        headers={"User-Agent": "PhishGuard-AI/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        zip_bytes = resp.read()

    domains = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                parts = line.strip().split(",")
                if len(parts) != 2:
                    continue
                domain = parts[1].strip().lower()
                if domain and domain not in EXCLUDED_SHARED_HOSTS:
                    domains.append(domain)
                if len(domains) >= TOP_N:
                    break

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(domains) + "\n", encoding="utf-8")
    print(f"Saved {len(domains)} trusted domains to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()