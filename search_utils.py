"""Pure retrieval, filtering and ranking helpers preserved from the original app."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def _text_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series("", index=frame.index, dtype="object")
    return frame[column].fillna("").astype(str)


def score_and_filter_jobs(
    index,
    metadata: pd.DataFrame,
    model,
    profile: dict,
    location_terms: list[str] | None = None,
    top_k: int = 4000,
    local_limit: int = 15,
    rerank_limit: int = 30,
) -> dict[str, Any]:
    """Embed the profile query, retrieve, filter and keyword-boost jobs.

    The scoring and filtering rules mirror the original app: cosine-equivalent
    inner product, the original match-score curve, geographic filtering,
    occupation filtering with fallback, and +5 points per keyword hit.
    """
    empty = {
        "matches": pd.DataFrame(),
        "local_results": pd.DataFrame(),
        "rerank_candidates": pd.DataFrame(),
        "candidate_count": 0,
        "k": 0,
        "broadened": False,
    }
    if index is None or metadata is None or len(metadata) == 0:
        return empty
    if int(getattr(index, "ntotal", 0)) != len(metadata):
        raise ValueError("FAISS-indexet och metadata har olika antal rader.")

    query_text = str(profile.get("search_query") or profile.get("anonymized_profile") or "").strip()
    if not query_text:
        return empty

    query_embedding = model.encode([f"query: {query_text}"], normalize_embeddings=True).astype("float32")
    k = min(int(top_k), int(index.ntotal))
    if k <= 0:
        return empty

    distances, indices = index.search(query_embedding, k)
    idx = np.asarray(indices[0])
    dist = np.asarray(distances[0], dtype=float)
    valid = (idx >= 0) & (idx < len(metadata))
    if not bool(valid.any()):
        return empty
    idx = idx[valid]
    dist = dist[valid]

    candidates = metadata.iloc[idx].copy()
    candidates["distance"] = dist
    candidates["match_score"] = (
        ((candidates["distance"] - 0.4) / (0.75 - 0.4)) * 38 + 60
    ).clip(60, 99).round(0).astype(int)

    # Geographic hard filter (municipality or free text), preserving the
    # original three-column behaviour.
    terms = sorted({str(t).strip().lower() for t in (location_terms or []) if str(t).strip()}, key=len, reverse=True)
    if terms:
        # Word boundaries prevent short municipality names (for example "Ale")
        # from matching inside unrelated words while preserving the original
        # municipality/headline/description filtering columns.
        location_pattern = r"(?<!\w)(?:" + "|".join(re.escape(term) for term in terms) + r")(?!\w)"
        municipality = _text_series(candidates, "workplace_address_municipality")
        headline = _text_series(candidates, "headline")
        description = _text_series(candidates, "description_text")
        location_mask = (
            municipality.str.contains(location_pattern, case=False, na=False, regex=True)
            | headline.str.contains(location_pattern, case=False, na=False, regex=True)
            | description.str.contains(location_pattern, case=False, na=False, regex=True)
        )
        candidates = candidates[location_mask].copy()

    # Occupation / synonym filter with the original safe fallback.
    target_field = str(profile.get("target_field") or "").strip()
    synonyms = [str(s).strip() for s in (profile.get("synonyms") or []) if str(s).strip()]
    valid_terms = [term for term in (synonyms + [target_field]) if len(term) > 2]
    broadened = False
    if valid_terms and not candidates.empty:
        field_pattern = "|".join(re.escape(term) for term in valid_terms)
        mask = (
            _text_series(candidates, "occupation_field").str.contains(field_pattern, case=False, na=False, regex=True)
            | _text_series(candidates, "occupation_group").str.contains(field_pattern, case=False, na=False, regex=True)
            | _text_series(candidates, "headline").str.contains(field_pattern, case=False, na=False, regex=True)
            | _text_series(candidates, "description_text").str.contains(field_pattern, case=False, na=False, regex=True)
        )
        strict_matches = candidates[mask]
        if not strict_matches.empty:
            candidates = strict_matches.copy()
        else:
            broadened = True

    # Keyword boosting: +5 percentage points per detected keyword occurrence.
    keywords = [str(k).strip() for k in (profile.get("keywords") or []) if str(k).strip()]
    candidates["keyword_hits"] = 0
    if keywords and not candidates.empty:
        keyword_pattern = "|".join(re.escape(keyword) for keyword in keywords)
        headline = _text_series(candidates, "headline")
        description = _text_series(candidates, "description_text")
        hits = headline.str.count(keyword_pattern, flags=re.IGNORECASE) + description.str.count(
            keyword_pattern, flags=re.IGNORECASE
        )
        candidates["keyword_hits"] = hits.fillna(0).astype(int)
        candidates["match_score"] = (candidates["match_score"] + candidates["keyword_hits"] * 5).clip(0, 100)
        candidates = candidates.sort_values(by="match_score", ascending=False, kind="mergesort")

    top_matches = candidates.head(100).copy()
    return {
        "matches": top_matches,
        "local_results": top_matches.head(local_limit).copy(),
        "rerank_candidates": top_matches.head(rerank_limit).copy(),
        "candidate_count": int(len(candidates)),
        "k": int(k),
        "broadened": broadened,
    }


def build_rank_prompt(profile: dict, matches: pd.DataFrame, max_candidates: int = 30) -> str:
    """Build the bounded Gemini re-ranking prompt without any raw CV text."""
    candidates = matches.head(max_candidates)
    if candidates.empty:
        return ""
    jobs_context = ""
    for idx, row in candidates.iterrows():
        headline = str(row.get("headline", "") or "")[:160]
        occupation = str(row.get("occupation", "") or "")[:120]
        description = str(row.get("description_text", "") or "")[:200]
        jobs_context += f"\n[ID: {idx}] {headline} ({occupation})\n{description}...\n"
    profile_text = str(profile.get("anonymized_profile", "") or "")[:1200]
    experience_level = str(profile.get("experience_level", "Okänd") or "Okänd")[:40]
    return f"""
Du agerar som en objektiv utvärderare. Baserat på profilen nedan, välj ut de bästa jobben (max 15).
Profilen är en lokal, PII-maskad sammanfattning och innehåller ingen rå CV-text.
Kandidatnivå: {experience_level}.

Viktigt: Tilltala användaren direkt i du-form (använd "du", "dig", "din") i din motivering. Undvik att skriva "kandidaten".
Hitta inte på jobb, ID:n eller motiveringar. Använd endast ID:n från listan.

KATEGORISERA VARJE JOBB ENLIGT FÖLJANDE MATRIS:
- "MATCH": Passar din nuvarande tekniska och professionella nivå.
- "STRETCH": Seniora roller (5+ år) som matchar din domän men kräver mer erfarenhet.

Returnera EXAKT en JSON-lista enligt formatet nedan (Använd ID från kontexten):
[ {{ "id": "ID_FRÅN_LISTAN", "category": "MATCH", "reason": "Din personliga motivering till varför just du passar för detta jobb." }} ]

PROFIL: {profile_text}

JOBB-KANDIDATER: {jobs_context}
""".strip()


def normalize_recommendations(raw: object, matches: pd.DataFrame, max_results: int = 15) -> list[dict[str, str]]:
    """Validate Gemini recommendations against real candidate IDs.

    Missing/empty explanations are dropped rather than fabricated.
    """
    if isinstance(raw, dict):
        for key in ("recommendations", "jobs", "results", "matches"):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            raw = []
    if not isinstance(raw, list) or matches is None or len(matches) == 0:
        return []
    valid_lookup = {str(index_value): index_value for index_value in matches.index}
    output: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if raw_id is None:
            continue
        key = str(raw_id)
        if key not in valid_lookup or key in seen:
            continue
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            continue
        category = str(item.get("category", "STRETCH")).strip().upper()
        if category not in {"MATCH", "STRETCH"}:
            category = "STRETCH"
        seen.add(key)
        output.append({
            "id": valid_lookup[key],
            "category": category,
            "reason": reason.strip()[:600],
        })
        if len(output) >= max_results:
            break
    return output
