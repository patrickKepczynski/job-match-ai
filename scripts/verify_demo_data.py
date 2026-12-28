"""Verify privacy, provenance and retrieval properties of demo_data/.

Run from repository root with the application environment:
    python scripts/verify_demo_data.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_utils import (  # noqa: E402
    FICTIONAL_CVS,
    VALID_FIELDS,
    build_cv_digest,
    build_local_profile,
    extract_pdf_text,
    extract_skills,
    local_nearby_locations,
)
from pii import mask_pii  # noqa: E402
from search_utils import score_and_filter_jobs  # noqa: E402

DEMO_METADATA = ROOT / "demo_data" / "metadata.parquet"
DEMO_INDEX = ROOT / "demo_data" / "index.faiss"
CV_DIR = ROOT / "demo_data" / "fictional_cvs"
ORIGINAL_METADATA = ROOT / "metadata.parquet"

EMAIL_RE = re.compile(r'[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+')
URL_RE = re.compile(r'https?://|www\.', re.IGNORECASE)
PNR_RE = re.compile(r'(?<![\d])(?:19|20)?\d{6}[-+]?\d{4}(?![\d])')
PHONE_RE = re.compile(r'(?<![\w+])(?:\+46|0046|0)[\s\-\.\/\u2010-\u2015]?(?:\(0\))?[\s\-\.\/\u2010-\u2015]?\d[\d\s\-\.\/\u2010-\u2015]{6,}\d')


def token_shingles(text: str, size: int = 12) -> set[int]:
    words = re.findall(r"[a-zåäöé0-9]+", (text or "").lower())
    if len(words) < size:
        return set()
    return {hash(tuple(words[i:i + size])) for i in range(len(words) - size + 1)}


def main() -> int:
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        status = "OK" if condition else "FAIL"
        print(f"[{status}] {message}")
        if not condition:
            failures.append(message)

    demo = pd.read_parquet(DEMO_METADATA)
    original = pd.read_parquet(ORIGINAL_METADATA)

    # ---- Dataset shape and diversity ----
    check(2000 <= len(demo) <= 3000, f"row count within 2,000-3,000: {len(demo)}")
    expected_cols = [
        "id", "publication_date", "application_deadline", "employer_name", "headline",
        "occupation", "occupation_group", "occupation_field", "description_text",
        "workplace_address_municipality", "webpage_url", "logo_url",
    ]
    check(list(demo.columns) == expected_cols, "schema matches the application's 12 columns")
    check(demo["id"].is_unique, "demo IDs are unique")
    check(demo["id"].str.fullmatch(r"demo-\d{6}").all(), "all IDs use the demo-000000 format")
    check(demo["employer_name"].str.fullmatch(r"Demoarbetsgivare \d{4}").all(), "all employers are fictional demo identifiers")
    check(set(demo["occupation_field"]) == set(VALID_FIELDS), f"all {len(VALID_FIELDS)} occupation fields are represented")
    check(demo["workplace_address_municipality"].nunique() >= 250, f"municipality coverage: {demo['workplace_address_municipality'].nunique()}")
    check(demo["occupation"].nunique() >= 300, f"occupation title coverage: {demo['occupation'].nunique()}")
    check(demo["description_text"].str.len().between(300, 2500).all(), "all descriptions are bounded, reconstructed texts")
    check((demo["webpage_url"] == "").all() and (demo["logo_url"] == "").all(), "original URLs and logos are empty")
    check((demo["application_deadline"] == "").all(), "no synthetic application deadlines are shown")
    check(demo["description_text"].str.contains(r"personlig assistent", case=False, regex=True).sum() == 0, "no personal-assistant records in demo text")

    # ---- No copied original values ----
    check(demo["description_text"].isin(set(original["description_text"])).sum() == 0, "no original description_text copied verbatim")
    check(demo["headline"].isin(set(original["headline"])).sum() == 0, "no original headline copied verbatim")
    check(demo["employer_name"].isin(set(original["employer_name"])).sum() == 0, "no original employer_name copied")
    check(demo["id"].isin(set(original["id"])).sum() == 0, "no original advertisement IDs copied")
    original_urls = set(original["webpage_url"].dropna().astype(str)) | set(original["logo_url"].dropna().astype(str))
    demo_urls = set(demo["webpage_url"].astype(str)) | set(demo["logo_url"].astype(str))
    check(len((original_urls & demo_urls) - {""}) == 0, "no original URLs copied")

    demo_shingles: set[int] = set()
    for text in demo["description_text"]:
        demo_shingles |= token_shingles(text)
    overlaps = 0
    for text in original["description_text"]:
        if any(shingle in demo_shingles for shingle in token_shingles(text)):
            overlaps += 1
            if overlaps > 5:
                break
    check(overlaps == 0, "no 12-word shingles from original descriptions in demo descriptions")

    # ---- Privacy scan of demo metadata ----
    text_columns = ["employer_name", "headline", "occupation", "occupation_group", "occupation_field", "description_text", "workplace_address_municipality"]
    all_text = demo[text_columns].fillna("").astype(str).agg(" \n ".join, axis=1)
    check(all_text.map(lambda x: bool(EMAIL_RE.search(x))).sum() == 0, "no email addresses in demo metadata")
    check(all_text.map(lambda x: bool(URL_RE.search(x))).sum() == 0, "no URLs in demo metadata text")
    check(all_text.map(lambda x: bool(PNR_RE.search(x))).sum() == 0, "no PNR-shaped strings in demo metadata")
    check(all_text.map(lambda x: bool(PHONE_RE.search(x))).sum() == 0, "no phone-shaped strings in demo metadata")
    check(all_text.map(lambda x: mask_pii(x) == x).all(), "local PII masking changes nothing in demo metadata")
    forbidden_contact = ["[EMAIL]", "[PHONE]", "[NAME]", "[PNR]", "kontaktperson:", "rekryterare:", "e-post:", "telefon:"]
    check(all(all_text.str.contains(re.escape(term), case=False, regex=True).sum() == 0 for term in forbidden_contact), "no contact-section labels or placeholders in demo metadata")

    # ---- FAISS properties and alignment ----
    import faiss

    index = faiss.read_index(str(DEMO_INDEX))
    check(int(index.ntotal) == len(demo), f"FAISS rows ({index.ntotal}) equal metadata rows ({len(demo)})")
    check(int(index.d) == 384, f"FAISS dimension is 384 ({index.d})")
    check(index.metric_type == 0, "FAISS uses inner-product metric")
    xb = faiss.rev_swig_ptr(index.get_xb(), index.ntotal * index.d).reshape(index.ntotal, index.d)
    norms = np.linalg.norm(xb, axis=1)
    check(bool(np.isfinite(xb).all()), "all FAISS vectors are finite")
    check(bool(np.allclose(norms, 1.0, atol=1e-3)), f"all vectors normalized (norm range {norms.min():.4f}-{norms.max():.4f})")

    # ---- Fictional PDFs and real retrieval workflow ----
    municipalities = demo["workplace_address_municipality"].dropna().unique().tolist()
    expected_fields = {
        "data_bi_it.pdf": "Data/IT",
        "logistics_technical.pdf": "Transport, distribution, lager",
        "sales_administration.pdf": "Försäljning, inköp, marknadsföring",
    }
    mismatches = []
    for _, filename in FICTIONAL_CVS:
        path = CV_DIR / filename
        check(path.exists(), f"fictional CV exists: {filename}")
        if not path.exists():
            continue
        text = extract_pdf_text(path.read_bytes())
        digest = build_cv_digest(text, municipalities)
        profile = build_local_profile(digest)
        print(f"       {filename}: field={profile['target_field']!r}, city={profile['target_city']!r}, "
              f"skills={len(profile['keywords'])}, level={profile['experience_level']!r}")
        if profile["target_field"] != expected_fields.get(filename):
            mismatches.append(f"{filename}: expected {expected_fields.get(filename)}, got {profile['target_field']}")
    check(not mismatches, f"fictional CVs classify to expected fields: {mismatches or 'all matched'}")

    # Retrieval with the real local model.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    for _, filename in FICTIONAL_CVS:
        path = CV_DIR / filename
        if not path.exists():
            continue
        text = extract_pdf_text(path.read_bytes())
        digest = build_cv_digest(text, municipalities)
        profile = build_local_profile(digest)
        location = local_nearby_locations(profile["target_city"])
        result = score_and_filter_jobs(
            index, demo.set_index("id"), model, profile, location_terms=location["search"], top_k=4000
        )
        local_rows = result["local_results"]
        top_fields = local_rows["occupation_field"].tolist() if len(local_rows) else []
        check(len(local_rows) > 0, f"retrieval returns results for {filename} ({len(local_rows)} shown)")
        check(result["k"] == len(demo) and len(result["matches"]) > 0, f"small-dataset k handling works for {filename} (k={result['k']})")
        target_share = sum(field == profile["target_field"] for field in top_fields) / max(1, len(top_fields))
        check(
            top_fields and top_fields[0] == profile["target_field"] and target_share >= 0.8,
            f"results for {filename} are dominated by {profile['target_field']} ({target_share:.0%})",
        )
        check(
            {str(v).lower() for v in local_rows["workplace_address_municipality"]}.issubset(
                {str(v).lower() for v in location["search"]}
            ),
            f"geographic filter applied for {filename}",
        )

    print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
