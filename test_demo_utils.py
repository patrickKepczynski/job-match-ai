import json

import numpy as np
import pandas as pd
import pytest

from cv_utils import (
    build_cv_digest,
    build_local_profile,
    extract_pdf_text,
    extract_skills,
    local_nearby_locations,
    validate_profile_response,
)
from gemini_service import GeminiService, parse_json_response
from search_utils import normalize_recommendations, score_and_filter_jobs


def test_controlled_skill_extraction():
    skills = extract_skills("Erfarenhet av Python, SQL, Power BI och kundtjänst. Körkort krävs.")
    assert "Python" in skills
    assert "SQL" in skills
    assert "Power BI" in skills
    assert "Customer service" in skills


def test_digest_does_not_include_raw_contact_details():
    text = (
        "Alex Demo\nE-post: alex.demo@example.test\nTelefon: 070-000 00 01\n"
        "Ort: Stockholm\nLinkedin: linkedin.com/in/alex-demo\n"
        "3 års erfarenhet av Python, SQL, Power BI och dataanalys. Kandidatexamen.\n"
        "Svenska och Engelska."
    )
    digest = build_cv_digest(text, ["Stockholm", "Göteborg"])
    serialized = json.dumps(digest, ensure_ascii=False).lower()
    for forbidden in ("alex demo", "example.test", "070-000", "linkedin.com"):
        assert forbidden not in serialized
    assert digest["target_city"] == "Stockholm"
    assert digest["target_field"] == "Data/IT"
    assert "Python" in digest["skills"]


def test_local_profile_is_valid():
    digest = build_cv_digest(
        "Logistik och lager. Truckkort, orderplock, inventering och WMS. Ort: Göteborg. 6 års erfarenhet.",
        ["Göteborg", "Stockholm"],
    )
    profile = build_local_profile(digest)
    assert profile["source"] == "local"
    assert profile["target_city"] == "Göteborg"
    assert profile["target_field"] == "Transport, distribution, lager"
    assert profile["keywords"]
    assert profile["synonyms"]
    assert len(profile["anonymized_profile"]) <= 1200


def test_validate_profile_response_falls_back_on_bad_fields():
    fallback = build_local_profile(
        build_cv_digest("Python, SQL. Ort: Malmö.", ["Malmö"])
    )
    result = validate_profile_response(
        {
            "anonymized_profile": "A" * 5000,
            "search_query": "SQL",
            "target_field": "Okänt område",
            "target_city": "Okänd stad",
            "experience_level": "Senior",
            "keywords": ["SQL", "SQL"],
            "synonyms": [],
        },
        fallback,
        ["Malmö"],
    )
    assert len(result["anonymized_profile"]) <= 1200
    assert result["target_field"] == fallback["target_field"]
    assert result["target_city"] == "Malmö"
    assert result["experience_level"] == "Senior"
    assert result["source"] == "gemini"


def test_local_nearby_locations():
    stockholm = local_nearby_locations("Stockholm")
    assert "stockholm" in stockholm["search"]
    assert len(stockholm["search"]) > 1
    unknown = local_nearby_locations("Okändort")
    assert unknown["search"] == ["okändort"]


def test_extract_pdf_text_rejects_bad_input():
    with pytest.raises(ValueError):
        extract_pdf_text(b"")
    with pytest.raises(ValueError):
        extract_pdf_text(b"not a pdf")
    with pytest.raises(ValueError):
        extract_pdf_text(b"x" * (5 * 1024 * 1024 + 1))


def test_gemini_service_without_client():
    service = GeminiService(None, "gemini-3.1-flash-lite", max_calls=2)
    text, status = service.generate_text("prompt")
    assert text is None
    assert status == "not_configured"
    assert service.calls == 0


def test_gemini_service_rate_limit_and_usage_cap():
    class FakeModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            raise RuntimeError("429 quota exceeded")

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    client = FakeClient()
    service = GeminiService(client, "gemini-3.1-flash-lite", max_calls=2, max_retries=3, backoff_seconds=0)
    text, status = service.generate_text("prompt")
    assert text is None
    assert status == "rate_limited"
    assert service.calls == 2
    text, status = service.generate_text("prompt")
    assert status == "limit_reached"
    assert service.calls == 2


def test_gemini_service_success_and_json_parsing():
    class FakeResponse:
        text = '```json\n{"score": 4, "ok": true}\n```'

    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == "gemini-3.1-flash-lite"
            assert kwargs["config"]["response_mime_type"] == "application/json"
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    service = GeminiService(FakeClient(), "gemini-3.1-flash-lite", max_calls=3)
    text, status = service.generate_text("prompt")
    assert status == "ok"
    assert parse_json_response(text) == {"score": 4, "ok": True}
    assert parse_json_response("not json") is None


def test_retrieval_handles_small_dataset_and_keyword_boost():
    import faiss

    rows = pd.DataFrame({
        "id": ["a", "b", "c", "d"],
        "headline": ["Python Data Engineer", "Säljare", "Python-utvecklare", "Lagerarbetare"],
        "occupation": ["Dataingenjör", "Säljare", "Systemutvecklare", "Lagerarbetare"],
        "occupation_group": ["Data/IT", "Försäljning", "Data/IT", "Lager"],
        "occupation_field": ["Data/IT", "Försäljning, inköp, marknadsföring", "Data/IT", "Transport, distribution, lager"],
        "description_text": [
            "Python SQL Azure dataanalys",
            "Kundkontakt och försäljning",
            "Python SQL Azure utveckling",
            "Truck och lager",
        ],
        "workplace_address_municipality": ["Stockholm", "Stockholm", "Solna", "Göteborg"],
        "publication_date": ["2026-04-27"] * 4,
        "application_deadline": [""] * 4,
        "employer_name": ["Demoarbetsgivare 0001"] * 4,
        "webpage_url": [""] * 4,
        "logo_url": [""] * 4,
    }).set_index("id")

    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.8, 0.2, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype="float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(3)
    index.add(vectors)

    class DummyModel:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0, 0.0]], dtype="float32")

    profile = {
        "anonymized_profile": "Python och SQL",
        "search_query": "Python SQL Data/IT",
        "target_field": "Data/IT",
        "synonyms": ["Data Engineer", "Systemutvecklare"],
        "target_city": "Stockholm",
        "experience_level": "Medior",
        "keywords": ["Python"],
    }
    result = score_and_filter_jobs(
        index, rows, DummyModel(), profile, location_terms=["stockholm", "solna"], top_k=4000
    )
    # 4 rows < top_k; all returned FAISS indices must be valid.
    assert result["k"] == 4
    assert len(result["local_results"]) >= 1
    assert set(result["local_results"].index).issubset({"a", "c"})
    # Keyword boost adds +5 per hit and can exceed the base 60-99 range only when capped at 100.
    assert result["local_results"]["match_score"].max() <= 100
    assert "keyword_hits" in result["local_results"].columns


def test_location_filter_uses_word_boundaries():
    import faiss

    rows = pd.DataFrame({
        "id": ["a", "b"],
        "headline": ["Data Engineer", "Lagerarbetare"],
        "occupation": ["Dataingenjör", "Lagerarbetare"],
        "occupation_group": ["Data/IT", "Transport"],
        "occupation_field": ["Data/IT", "Transport, distribution, lager"],
        "description_text": ["Arbetar i ljusa lokaler med Python.", "Lagerarbete i Göteborg."],
        "workplace_address_municipality": ["Stockholm", "Göteborg"],
    }).set_index("id")
    vectors = np.eye(2, dtype="float32")
    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    class DummyModel:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0]], dtype="float32")

    profile = {
        "anonymized_profile": "Data",
        "search_query": "Data/IT",
        "target_field": "Data/IT",
        "synonyms": [],
        "keywords": [],
    }
    # "ale" is a municipality name; it must not match the substring in "lokaler".
    result = score_and_filter_jobs(index, rows, DummyModel(), profile, location_terms=["stockholm", "ale"], top_k=10)
    assert list(result["local_results"].index) == ["a"]


def test_normalize_recommendations_rejects_invalid_and_missing_reason():
    matches = pd.DataFrame({"x": [1, 2]}, index=pd.Index(["demo-000001", "demo-000002"]))
    raw = [
        {"id": "demo-000001", "category": "MATCH", "reason": "Bra matchning."},
        {"id": "demo-000001", "category": "MATCH", "reason": "Dubblett."},
        {"id": "demo-999999", "category": "MATCH", "reason": "Påhittad."},
        {"id": "demo-000002", "category": "STRETCH", "reason": ""},
    ]
    recs = normalize_recommendations(raw, matches)
    assert len(recs) == 1
    assert recs[0]["id"] == "demo-000001"
    assert recs[0]["reason"] == "Bra matchning."
