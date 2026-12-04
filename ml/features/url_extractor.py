import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

import pandas as pd
from tldextract import TLDExtract

# Offline-safe extractor using bundled Public Suffix List
_TLD_EXTRACTOR = TLDExtract(suffix_list_urls=())

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "online",
    "site", "info", "pw", "cc", "buzz", "icu", "work", "support",
    "zip", "mov", "ru", "cn", "click", "link", "live",
}

ACTION_KEYWORDS = {
    "login", "signin", "sign-in", "verify", "verification", "account",
    "update", "secure", "security", "banking", "confirm", "password",
    "credential", "billing", "wallet", "recover", "unlock", "auth",
    "webscr", "cmd", "alert", "suspend",
}

BRAND_KEYWORDS = {
    "paypal", "apple", "microsoft", "amazon", "google", "netflix",
    "facebook", "instagram", "chase", "wellsfargo", "sbi", "hdfc",
}

SUSPICIOUS_EXTENSIONS = (
    ".exe", ".zip", ".rar", ".apk", ".scr", ".bat", ".cmd",
    ".msi", ".js", ".vbs", ".php", ".cgi", ".bin", ".sh",
)

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "domain_name_length",
    "tld_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_mark_count",
    "equal_count",
    "at_symbol_count",
    "digit_count",
    "digit_ratio",
    "hostname_digit_count",
    "hostname_digit_ratio",
    "subdomain_count",
    "path_depth",
    "query_param_count",
    "url_entropy",
    "hostname_entropy",
    "has_ip_address",
    "has_hyphen_in_domain",
    "has_suspicious_tld",
    "suspicious_keyword_count",
    "has_suspicious_extension",
    "has_double_slash_in_path",
]


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_ip_address(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def extract_url_features(url: str) -> dict:
    """
    Extract 28 deterministic, scheme-independent lexical & structural features
    from a raw URL string. Used identically in training and FastAPI inference.
    """
    raw_url = str(url).strip()
    if not raw_url or raw_url.lower() in {"offline", "nan", "none"}:
        raise ValueError(f"Invalid URL: {url!r}")

    candidate = raw_url if "://" in raw_url else "http://" + raw_url
    parsed = urlsplit(candidate)

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError(f"Could not extract hostname from URL: {url!r}")

    path = parsed.path or ""
    query = parsed.query or ""

    is_ip = _is_ip_address(hostname)
    if is_ip:
        domain_name = hostname
        tld = ""
        subdomain_count = 0
        has_hyphen_in_domain = 0
    else:
        ext = _TLD_EXTRACTOR(hostname)
        domain_name = ext.domain or ""
        tld = ext.suffix or ""
        subdomains = [s for s in ext.subdomain.split(".") if s] if ext.subdomain else []
        subdomain_count = len(subdomains)
        has_hyphen_in_domain = int("-" in domain_name or "-" in (ext.subdomain or ""))

    url_len = len(raw_url)
    host_len = len(hostname)
    digit_count = sum(ch.isdigit() for ch in raw_url)
    host_digit_count = sum(ch.isdigit() for ch in hostname)

    # Path and query structure
    path_segments = [seg for seg in path.split("/") if seg]
    query_params = parse_qsl(query, keep_blank_values=True) if query else []

    # Check for '//' after the scheme
    after_scheme = raw_url.split("://", 1)[1] if "://" in raw_url else raw_url
    has_double_slash_in_path = int("//" in after_scheme)

    # Tokenize lowercased URL for keyword matching
   # Tokenize lowercased URL for keyword matching
    lower_url = raw_url.lower()
    tokens = set(re.split(r"[^a-z0-9-]+", lower_url))

    action_hits = sum(1 for kw in ACTION_KEYWORDS if kw in tokens or kw in lower_url)
    # Count brand keywords only if the registrable domain is NOT that brand itself
    brand_hits = sum(
        1 for brand in BRAND_KEYWORDS
        if brand != domain_name.lower() and (brand in tokens or brand in lower_url)
    )
    keyword_hits = action_hits + brand_hits

    # Suspicious TLD check (checks final suffix label, e.g., 'co.uk' -> 'uk')
    final_tld = tld.split(".")[-1].lower() if tld else ""
    has_suspicious_tld = int(final_tld in SUSPICIOUS_TLDS)

    # Suspicious file extension on path
    lower_path = path.lower()
    has_suspicious_ext = int(lower_path.endswith(SUSPICIOUS_EXTENSIONS))

    return {
        "url_length": url_len,
        "hostname_length": host_len,
        "domain_name_length": len(domain_name),
        "tld_length": len(tld),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": raw_url.count("."),
        "hyphen_count": raw_url.count("-"),
        "underscore_count": raw_url.count("_"),
        "slash_count": raw_url.count("/"),
        "question_mark_count": raw_url.count("?"),
        "equal_count": raw_url.count("="),
        "at_symbol_count": raw_url.count("@"),
        "digit_count": digit_count,
        "digit_ratio": round(digit_count / url_len, 6) if url_len > 0 else 0.0,
        "hostname_digit_count": host_digit_count,
        "hostname_digit_ratio": round(host_digit_count / host_len, 6) if host_len > 0 else 0.0,
        "subdomain_count": subdomain_count,
        "path_depth": len(path_segments),
        "query_param_count": len(query_params),
        "url_entropy": round(_shannon_entropy(raw_url), 6),
        "hostname_entropy": round(_shannon_entropy(hostname), 6),
        "has_ip_address": int(is_ip),
        "has_hyphen_in_domain": has_hyphen_in_domain,
        "has_suspicious_tld": has_suspicious_tld,
        "suspicious_keyword_count": keyword_hits,
        "has_suspicious_extension": has_suspicious_ext,
        "has_double_slash_in_path": has_double_slash_in_path,
    }


def extract_features_dataframe(urls) -> pd.DataFrame:
    """Batch-extract feature DataFrame in canonical FEATURE_NAMES column order."""
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


if __name__ == "__main__":
    samples = [
        "https://stackoverflow.com/questions/tagged/python",
        "https://secure-paypal-login.verify-account.xyz/webscr/update.php?id=8821",
        "http://192.168.1.45/bins/payload.exe",
    ]
    for s in samples:
        feats = extract_url_features(s)
        print(f"\nURL: {s}")
        print(f"  len={feats['url_length']}, subs={feats['subdomain_count']}, "
              f"qparams={feats['query_param_count']}, ip={feats['has_ip_address']}, "
              f"sus_tld={feats['has_suspicious_tld']}, kw={feats['suspicious_keyword_count']}, "
              f"ext={feats['has_suspicious_extension']}")