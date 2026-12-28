"""Build the privacy-transformed demonstration dataset and local FAISS index.

This script reads the original local metadata.parquet ONLY to:
  * inspect validated occupational taxonomy fields,
  * select a representative sample after excluding private-household records,
  * detect controlled-vocabulary skills locally.

No original free-text description, employer name, advertisement ID or URL is
copied into demo_data/. The root-level original files are never modified.

Usage (from repository root):
    python scripts/build_demo_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_utils import (  # noqa: E402
    FIELD_DEFAULT_SKILLS,
    FICTIONAL_CVS,
    SKILL_VOCAB,
    VALID_FIELDS,
    extract_skills,
)

SOURCE_METADATA = ROOT / "metadata.parquet"
DEMO_DIR = ROOT / "demo_data"
DEMO_METADATA = DEMO_DIR / "metadata.parquet"
DEMO_INDEX = DEMO_DIR / "index.faiss"
CV_DIR = DEMO_DIR / "fictional_cvs"
MODEL_NAME = "intfloat/multilingual-e5-small"
SNAPSHOT_DATE = "2026-04-27"
TARGET_ROWS = 2400
SEED = 20260427

EXCLUDE_PATTERN = (
    r"personlig assistent|barnflicka|barnvakt|privatchaufför|"
    r"privatperson|privat arbetsgivare|arbetsgivare är en privatperson"
)

FIELD_TEMPLATES = {
    "Hälso- och sjukvård": {
        "focus": "vård och patientbemötande",
        "tasks": [
            "ge personcentrerad omvårdnad och stöd till patienter",
            "dokumentera insatser i journal enligt gällande rutiner",
            "samarbeta i team med sjuksköterskor, läkare och övrig vårdpersonal",
            "följa hygien-, läkemedels- och patientsäkerhetsrutiner",
            "informera patienter och närstående på ett tydligt och tryggt sätt",
        ],
    },
    "Försäljning, inköp, marknadsföring": {
        "focus": "försäljning, kundrelationer och marknadsföring",
        "tasks": [
            "möta kunder, identifiera behov och presentera passande lösningar",
            "följa upp säljprocessen från första kontakt till avslut",
            "dokumentera kundkontakter och affärer i CRM-system",
            "ta fram och följa upp kampanjer och marknadsaktiviteter",
            "analysera försäljningsunderlag och föreslå förbättringar",
        ],
    },
    "Pedagogik": {
        "focus": "undervisning och pedagogiskt stöd",
        "tasks": [
            "planera, genomföra och utvärdera undervisning",
            "anpassa innehåll och arbetssätt efter elevers förutsättningar",
            "dokumentera och följa upp elevers utveckling",
            "samarbeta med kollegor, vårdnadshavare och andra aktörer",
            "skapa en trygg, inkluderande och strukturerad lärmiljö",
        ],
    },
    "Yrken med social inriktning": {
        "focus": "socialt stöd och samhällsinsatser",
        "tasks": [
            "utreda behov och fatta beslut enligt gällande regelverk",
            "ge stöd, vägledning och praktisk hjälp i vardagen",
            "dokumentera insatser och samverka med berörda parter",
            "arbeta förebyggande och främja delaktighet",
            "följa upp insatser och anpassa stödet över tid",
        ],
    },
    "Administration, ekonomi, juridik": {
        "focus": "administration, ekonomi och kvalificerat kontorsarbete",
        "tasks": [
            "hantera administration, dokumentation och ärendeuppföljning",
            "sammanställa underlag och rapporter i kalkylprogram",
            "ge service och information till kunder, kollegor och chefer",
            "kontrollera fakturor, ekonomiska underlag och rutiner",
            "bidra till ordning, struktur och effektiva arbetsflöden",
        ],
    },
    "Hotell, restaurang, storhushåll": {
        "focus": "service, mat och gästupplevelse",
        "tasks": [
            "förbereda, tillaga och servera mat enligt rutiner",
            "möta gäster med god service och uppmärksamt bemötande",
            "arbeta med livsmedelshygien, egenkontroll och ordning",
            "hantera varor, lager och utrustning i det dagliga arbetet",
            "samarbeta i team under högt tempo och varierande arbetstider",
        ],
    },
    "Transport, distribution, lager": {
        "focus": "lager, logistik och transporter",
        "tasks": [
            "ta emot, plocka, packa och kontrollera varor",
            "registrera lagerrörelser och inventeringar i verksamhetens system",
            "köra truck eller hantera annan lagerutrustning på ett säkert sätt",
            "planera och genomföra leveranser eller interna transporter",
            "arbeta med ordning, säkerhet och effektiva varuflöden",
        ],
    },
    "Data/IT": {
        "focus": "systemutveckling, data och it-drift",
        "tasks": [
            "utveckla, testa och underhålla system och tekniska lösningar",
            "analysera data och ta fram rapporter eller dashboards",
            "arbeta med databaser, integrationer och API:er",
            "felsöka tekniska problem och dokumentera lösningar",
            "samarbeta med verksamheten för att omsätta behov till lösningar",
        ],
    },
    "Yrken med teknisk inriktning": {
        "focus": "teknisk utveckling och projektarbete",
        "tasks": [
            "planera och följa upp tekniska projekt och leveranser",
            "ta fram underlag, ritningar och tekniska specifikationer",
            "analysera och lösa tekniska problem i produktion eller utveckling",
            "samarbeta med ingenjörer, produktion och externa parter",
            "säkerställa kvalitet, dokumentation och arbetsmiljö",
        ],
    },
    "Bygg och anläggning": {
        "focus": "byggproduktion och anläggningsarbete",
        "tasks": [
            "utföra bygg- och anläggningsarbete enligt ritning och instruktion",
            "montera, reparera och underhålla konstruktioner och ytor",
            "arbeta säkert med maskiner, verktyg och material",
            "samarbeta med arbetslag och rapportera framdrift",
            "kontrollera kvalitet och följa arbetsmiljöregler på arbetsplatsen",
        ],
    },
    "Installation, drift, underhåll": {
        "focus": "installation, drift och underhåll av teknik",
        "tasks": [
            "installera, serva och reparera tekniska system och fordon",
            "förebygga driftstopp genom planerat underhåll",
            "felsöka och åtgärda tekniska fel enligt rutin",
            "dokumentera utfört arbete och beställda reservdelar",
            "arbeta säkert och samverka med kunder och kollegor",
        ],
    },
    "Industriell tillverkning": {
        "focus": "industriell produktion och tillverkning",
        "tasks": [
            "ställa in, övervaka och köra produktionsutrustning",
            "utföra montering, svetsning eller maskinbearbetning",
            "kontrollera kvalitet och dokumentera avvikelser",
            "arbeta med ständiga förbättringar och ordning på arbetsplatsen",
            "följa säkerhetsrutiner och samarbeta i produktionslaget",
        ],
    },
    "Chefer och verksamhetsledare": {
        "focus": "ledarskap och verksamhetsutveckling",
        "tasks": [
            "leda, fördela och följa upp teamets arbete",
            "ansvara för budget, resurser och verksamhetsuppföljning",
            "utveckla rutiner och förbättra verksamhetens resultat",
            "samarbeta med medarbetare, kunder och intressenter",
            "arbeta med rekrytering, introduktion och kompetensutveckling",
        ],
    },
    "Sanering och renhållning": {
        "focus": "städning, sanering och renhållning",
        "tasks": [
            "utföra städning, lokalvård eller sanering enligt schema",
            "hantera material, avfall och rengöringsmedel på ett säkert sätt",
            "kontrollera kvalitet och rapportera avvikelser",
            "arbeta med god hygien och följa miljö- och säkerhetsrutiner",
            "samarbeta med kollegor och bemöta kunder eller boende",
        ],
    },
    "Säkerhet och bevakning": {
        "focus": "säkerhet, bevakning och trygghet",
        "tasks": [
            "övervaka och skydda personer, lokaler och egendom",
            "utföra kontroller, rondering och säkerhetsbedömningar",
            "förebygga incidenter och agera vid avvikelser",
            "dokumentera händelser och rapportera enligt rutin",
            "bemöta besökare och samarbeta med räddningstjänst och polis",
        ],
    },
    "Naturbruk": {
        "focus": "naturbruk, utemiljö och djur",
        "tasks": [
            "sköta växter, parker, skog eller djur enligt säsong",
            "använda maskiner och redskap på ett säkert sätt",
            "underhålla utemiljöer och sköta löpande drift",
            "dokumentera arbete och följa miljö- och säkerhetsrutiner",
            "arbeta utomhus i varierande väder och samarbeta i team",
        ],
    },
    "Kultur, media, design": {
        "focus": "kultur, media och visuell kommunikation",
        "tasks": [
            "ta fram, bearbeta och publicera innehåll",
            "planera och genomföra projekt inom kultur eller media",
            "samarbeta med uppdragsgivare, kollegor och publik",
            "dokumentera, arkivera och kvalitetssäkra material",
            "använda digitala verktyg för produktion och presentation",
        ],
    },
    "Naturvetenskap": {
        "focus": "laboratoriearbete, analys och forskning",
        "tasks": [
            "utföra provtagning, analyser och laboratoriearbete enligt metod",
            "dokumentera resultat och kvalitetssäkra mätdata",
            "analysera underlag och sammanställa rapporter",
            "följa säkerhets-, miljö- och kvalitetsrutiner",
            "samarbeta med kollegor och bidra till utveckling av metoder",
        ],
    },
    "Kropps- och skönhetsvård": {
        "focus": "skönhetsvård och kundservice",
        "tasks": [
            "utföra behandlingar och ge professionell rådgivning",
            "bemöta kunder med service och lyhördhet",
            "följa hygien-, säkerhets- och kvalitetsrutiner",
            "boka tider, hantera betalningar och dokumentera kundbesök",
            "hålla salong, verktyg och produkter i ordning",
        ],
    },
    "Hantverk": {
        "focus": "hantverk, tillverkning och reparation",
        "tasks": [
            "tillverka, reparera eller anpassa produkter för hand",
            "använda verktyg, maskiner och material på ett säkert sätt",
            "kontrollera kvalitet och dokumentera utfört arbete",
            "planera arbetet utifrån beställning och tidsram",
            "samarbeta med kunder och kollegor i verkstaden",
        ],
    },
    "Militära yrken": {
        "focus": "militär tjänstgöring och säkerhet",
        "tasks": [
            "delta i övning, utbildning och daglig tjänstgöring",
            "följa order, säkerhetsregler och rutiner",
            "samarbeta i grupp under varierande förhållanden",
            "använda och underhålla utrustning enligt instruktion",
            "dokumentera och rapportera enligt gällande rutiner",
        ],
    },
}

INTRO_VARIANTS = [
    "Rollen som {occupation} inom {field} utgår från {municipality}.",
    "Denna demotjänst beskriver arbetet som {occupation} inom {field} i {municipality}.",
    "Som {occupation} inom {field} arbetar du i en fiktiv verksamhet i {municipality}.",
    "I denna demonstration söks en {occupation} inom {field}, med placering i {municipality}.",
]

GENERIC_TASKS = [
    "planera och prioritera sina arbetsuppgifter",
    "samarbeta med kollegor och kommunicera tydligt",
    "dokumentera och följa upp sitt arbete",
]

DISCLAIMER = (
    "Detta är en syntetisk demotext skapad av yrkesklassificering och en kontrollerad "
    "kompetensvokabulär. Den beskriver ingen verklig arbetsgivare, vakans, lön eller "
    "anställningsvillkor."
)


def select_demo_rows(source: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filter unsafe/unsuitable records and sample a diverse demonstration set."""
    required = ["occupation", "occupation_group", "occupation_field", "workplace_address_municipality"]
    eligible = source.copy()
    for column in required + ["headline", "description_text", "employer_name"]:
        eligible[column] = eligible[column].fillna("").astype(str)

    excluded_private = (
        eligible["occupation"].str.contains(EXCLUDE_PATTERN, case=False, regex=True)
        | eligible["headline"].str.contains(EXCLUDE_PATTERN, case=False, regex=True)
        | eligible["description_text"].str.contains(EXCLUDE_PATTERN, case=False, regex=True)
        | eligible["employer_name"].str.contains(r"privatperson|privat|familj|hushåll", case=False, regex=True)
    )
    valid_taxonomy = (
        eligible["occupation_field"].isin(VALID_FIELDS)
        & (eligible["occupation"].str.strip() != "")
        & (eligible["occupation_group"].str.strip() != "")
        & (eligible["workplace_address_municipality"].str.strip() != "")
    )
    eligible = eligible[valid_taxonomy & ~excluded_private].copy()
    if eligible.empty:
        raise RuntimeError("No eligible rows remained after filtering.")

    rng = np.random.default_rng(SEED)
    eligible["_random"] = rng.random(len(eligible))

    # Start with one row per municipality to cover all 290 municipalities.
    first_per_municipality = (
        eligible.sort_values("_random")
        .groupby("workplace_address_municipality", as_index=False)
        .head(1)
    )
    selected_indices: list[int] = first_per_municipality.index.tolist()

    field_counts = eligible["occupation_field"].value_counts()
    target = min(TARGET_ROWS, len(eligible))
    quotas = {field: min(70, int(field_counts.get(field, 0))) for field in VALID_FIELDS}
    remaining = target - sum(quotas.values())
    if remaining > 0:
        weights = field_counts / field_counts.sum()
        for field in VALID_FIELDS:
            cap = int(field_counts.get(field, 0)) - quotas.get(field, 0)
            add = min(cap, int(remaining * float(weights.get(field, 0))))
            quotas[field] = quotas.get(field, 0) + max(0, add)
        leftover = target - sum(quotas.values())
        fractional_order = sorted(
            VALID_FIELDS,
            key=lambda f: (-(remaining * float(weights.get(f, 0)) - int(remaining * float(weights.get(f, 0)))), f),
        )
        while leftover > 0:
            progressed = False
            for field in fractional_order:
                if leftover <= 0:
                    break
                if quotas[field] < int(field_counts.get(field, 0)):
                    quotas[field] += 1
                    leftover -= 1
                    progressed = True
            if not progressed:
                break

    selected_set = set(selected_indices)

    def round_robin(candidates: pd.DataFrame, need: int) -> list[int]:
        if need <= 0 or candidates.empty:
            return []
        ordered = candidates.sort_values(["_random"])
        groups = [group.index.tolist() for _, group in ordered.groupby("occupation", sort=False)]
        picked: list[int] = []
        position = 0
        while len(picked) < need:
            added = False
            for group in groups:
                if position < len(group):
                    picked.append(group[position])
                    added = True
                    if len(picked) >= need:
                        break
            if not added:
                break
            position += 1
        return picked

    for field in VALID_FIELDS:
        already = [idx for idx in selected_indices if eligible.at[idx, "occupation_field"] == field]
        need = max(0, quotas.get(field, 0) - len(already))
        if need == 0:
            continue
        pool = eligible[
            (eligible["occupation_field"] == field) & (~eligible.index.isin(selected_set))
        ]
        picks = round_robin(pool, need)
        selected_indices.extend(picks)
        selected_set.update(picks)

    selected = eligible.loc[selected_indices].copy()
    stats = {
        "source_rows": int(len(source)),
        "excluded_private_household_and_invalid": int(len(source) - len(eligible)),
        "eligible_rows": int(len(eligible)),
        "selected_rows": int(len(selected)),
        "fields": int(selected["occupation_field"].nunique()),
        "municipalities": int(selected["workplace_address_municipality"].nunique()),
        "occupations": int(selected["occupation"].nunique()),
    }
    return selected, stats


def choose_skills(row: pd.Series, rng: np.random.Generator) -> tuple[list[str], bool]:
    extracted = extract_skills(row.get("description_text", ""), limit=8)
    defaults = list(FIELD_DEFAULT_SKILLS.get(row["occupation_field"], ["Communication"]))
    skills = list(extracted)
    if len(skills) < 4:
        for skill in defaults:
            if skill not in skills:
                skills.append(skill)
            if len(skills) >= 5:
                break
    else:
        # Keep extracted skills, and add one field-relevant default for breadth.
        for skill in defaults:
            if skill not in skills and len(skills) < 8:
                skills.append(skill)
                break
    return skills[:8], bool(extracted)


def build_description(row: pd.Series, skills: list[str], rng: np.random.Generator) -> str:
    field = row["occupation_field"]
    occupation = row["occupation"]
    municipality = row["workplace_address_municipality"]
    template = FIELD_TEMPLATES.get(
        field,
        {"focus": "yrkesrollen", "tasks": list(GENERIC_TASKS)},
    )
    tasks = list(template["tasks"])
    # Rotate task selection deterministically so descriptions vary.
    start = int(rng.integers(0, len(tasks))) if tasks else 0
    chosen: list[str] = []
    for offset in range(len(tasks)):
        task = tasks[(start + offset) % len(tasks)]
        if task not in chosen:
            chosen.append(task)
        if len(chosen) >= 3:
            break
    if len(chosen) < 3:
        for task in GENERIC_TASKS:
            if task not in chosen:
                chosen.append(task)
            if len(chosen) >= 3:
                break
    intro = INTRO_VARIANTS[int(rng.integers(0, len(INTRO_VARIANTS)))].format(
        occupation=occupation, field=field, municipality=municipality
    )
    skills_text = ", ".join(skills)
    tasks_text = "\n".join(f"- {task}" for task in chosen)
    requirement_skills = ", ".join(skills[:3])
    return (
        f"{intro} Rollen är kopplad till området {template['focus']}.\n\n"
        f"Viktiga kompetenser: {skills_text}.\n\n"
        f"Arbetsuppgifter:\n{tasks_text}\n\n"
        f"Krav och meriter:\n"
        f"- Relevant erfarenhet eller utbildning inom {field}\n"
        f"- Goda kunskaper i {requirement_skills}\n"
        f"- Förmåga att samarbeta, kommunicera och arbeta strukturerat\n\n"
        f"Arbetsmiljö:\n"
        f"- Rollen innebär både självständigt arbete och samarbete med kollegor.\n"
        f"- Arbetet sker i en fiktiv verksamhet i {municipality}.\n\n"
        f"{DISCLAIMER}"
    )


def create_fictional_cvs() -> None:
    """Create three fictional PDF CVs used by the public demo."""
    import fitz  # PyMuPDF

    CV_DIR.mkdir(parents=True, exist_ok=True)
    cvs = {
        "data_bi_it.pdf": [
            "FIKTIVT CV FÖR DEMONSTRATION",
            "",
            "Alex Demo",
            "Data / BI / IT",
            "Ort: Stockholm",
            "E-post: alex.demo@example.test",
            "Telefon: 070-000 00 01",
            "LinkedIn: linkedin.com/in/alex-demo",
            "",
            "PROFIL",
            "Data- och BI-inriktad utvecklare med 3 års erfarenhet av att bygga rapporter,",
            "datamodeller och automatiserade dataflöden. Arbetar strukturerat och trivs med",
            "att omsätta verksamhetsbehov till användbara analyser och tekniska lösningar.",
            "",
            "ERFARENHET",
            "Dataanalytiker / BI-utvecklare, fiktiv verksamhet (2023-2026)",
            "- Utvecklade dashboards i Power BI och rapporter i Excel.",
            "- Skrev SQL-frågor och byggde ETL-flöden mot databaser och API:er.",
            "- Arbetade med Python för dataanalys, kvalitetskontroll och automatisering.",
            "- Använde Git och Azure i utvecklings- och driftarbete.",
            "",
            "UTBILDNING",
            "Kandidatexamen i datavetenskap, fiktivt lärosäte (2023)",
            "",
            "KOMPETENSER",
            "Python, SQL, Power BI, Excel, Data analysis, Data visualization, ETL,",
            "Databases, APIs, Azure, Git, Machine learning, Communication, Problem solving",
            "",
            "SPRÅK",
            "Svenska, Engelska",
        ],
        "logistics_technical.pdf": [
            "FIKTIVT CV FÖR DEMONSTRATION",
            "",
            "Robin Exempel",
            "Logistik / Teknisk drift",
            "Ort: Göteborg",
            "E-post: robin.exempel@example.test",
            "Telefon: 070-000 00 02",
            "",
            "PROFIL",
            "Logistikmedarbetare med 6 års erfarenhet från lager, distribution och teknisk",
            "drift. Van vid truckkörning, orderplock, inventering och säkert arbete enligt",
            "rutiner. Söker en roll inom logistik, transport eller teknisk drift.",
            "",
            "ERFARENHET",
            "Lager- och logistikmedarbetare, fiktiv verksamhet (2020-2026)",
            "- Arbetade med varumottagning, orderplock, packning och inventering.",
            "- Körde motviktstruck och hanterade gods enligt säkerhetsrutiner.",
            "- Registrerade lagerrörelser i WMS och SAP.",
            "- Deltog i förbättringsarbete med Lean, 5S och arbetsmiljöfrågor.",
            "",
            "UTBILDNING",
            "Yrkesutbildning inom logistik och transport, fiktiv skola (2020)",
            "",
            "KOMPETENSER",
            "Logistics, Warehouse, Order picking, Inventory, Forklift, WMS, SAP,",
            "Driving licence, Health and safety, Lean, Customer service, Problem solving",
            "",
            "SPRÅK",
            "Svenska, Engelska",
        ],
        "sales_administration.pdf": [
            "FIKTIVT CV FÖR DEMONSTRATION",
            "",
            "Samira Prov",
            "Försäljning / Administration",
            "Ort: Malmö",
            "E-post: samira.prov@example.test",
            "Telefon: 070-000 00 03",
            "",
            "PROFIL",
            "Serviceinriktad säljare och administratör med 5 års erfarenhet av kundkontakt,",
            "försäljning och ekonomisk administration. Van vid CRM-system, fakturering och",
            "att bygga långsiktiga kundrelationer.",
            "",
            "ERFARENHET",
            "Säljare / administratör, fiktiv verksamhet (2021-2026)",
            "- Mötte kunder, tog fram offerter och följde upp försäljning i CRM.",
            "- Hanterade administration, fakturering och leverantörskontakter.",
            "- Arbetade med kampanjer och marknadsföring i sociala medier.",
            "- Förhandlade avtal och samarbetade med säljteam och ekonomi.",
            "",
            "UTBILDNING",
            "Kandidatexamen i företagsekonomi, fiktivt lärosäte (2021)",
            "",
            "KOMPETENSER",
            "Sales, Customer service, Negotiation, CRM, Excel, Administration,",
            "Invoicing, Marketing, Budget, Communication, Problem solving, Time management",
            "",
            "SPRÅK",
            "Svenska, Engelska, Spanska",
        ],
    }
    for filename, lines in cvs.items():
        path = CV_DIR / filename
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4 points
        rect = fitz.Rect(48, 48, 547, 794)
        text = "\n".join(lines)
        # Keep all text on one page; reduce font size if needed.
        for size in (10.5, 10.0, 9.5, 9.0):
            if page.insert_textbox(rect, text, fontsize=size, fontname="helv", lineheight=1.35) >= 0:
                break
        else:
            raise RuntimeError(f"Could not fit fictional CV into one page: {filename}")
        doc.save(str(path))
        doc.close()
    # Sanity check that every configured fictional CV exists and is named as expected.
    expected = {filename for _, filename in FICTIONAL_CVS}
    actual = {p.name for p in CV_DIR.glob("*.pdf")}
    if not expected.issubset(actual):
        raise RuntimeError(f"Missing fictional CVs: {sorted(expected - actual)}")


def prepare_embedding_text(row: pd.Series) -> str:
    headline = str(row.get("headline", ""))
    occ = str(row.get("occupation", ""))
    grp = str(row.get("occupation_group", ""))
    field = str(row.get("occupation_field", ""))
    desc = str(row.get("description_text", ""))
    context = f"Yrke: {occ}. Bransch: {field} ({grp})."
    truncated_desc = " ".join(desc.split()[:500])
    return f"passage: Titel: {headline}. {context} Innehåll: {truncated_desc}"


def build_embeddings(demo: pd.DataFrame) -> None:
    import faiss
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    texts = [prepare_embedding_text(row) for _, row in demo.iterrows()]
    embeddings = model.encode(
        texts,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype("float32")
    if embeddings.shape != (len(demo), 384):
        raise RuntimeError(f"Unexpected embedding shape: {embeddings.shape}")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError("Embeddings are not normalized.")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(DEMO_INDEX))


def main() -> None:
    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(
            "Original local metadata.parquet is required to build the demo dataset."
        )
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    source = pd.read_parquet(SOURCE_METADATA)
    selected, stats = select_demo_rows(source)
    rng = np.random.default_rng(SEED + 1)

    rows = []
    extracted_count = 0
    for position, (_, row) in enumerate(selected.iterrows(), start=1):
        skills, had_extracted = choose_skills(row, rng)
        extracted_count += int(had_extracted)
        occupation = str(row["occupation"]).strip()
        headline = f"{occupation} – {skills[0]} (demo)" if skills else f"{occupation} (demo)"
        if len(headline) > 100:
            headline = f"{occupation[:80]} (demo)"
        rows.append({
            "id": f"demo-{position:06d}",
            "publication_date": SNAPSHOT_DATE,
            "application_deadline": "",
            "employer_name": f"Demoarbetsgivare {position:04d}",
            "headline": headline,
            "occupation": occupation,
            "occupation_group": str(row["occupation_group"]).strip(),
            "occupation_field": str(row["occupation_field"]).strip(),
            "description_text": build_description(row, skills, rng),
            "workplace_address_municipality": str(row["workplace_address_municipality"]).strip(),
            "webpage_url": "",
            "logo_url": "",
        })

    demo = pd.DataFrame(rows)
    demo.to_parquet(DEMO_METADATA, engine="pyarrow", compression="snappy", index=False)
    create_fictional_cvs()
    build_embeddings(demo)

    summary = {
        **stats,
        "rows": int(len(demo)),
        "fields": int(demo["occupation_field"].nunique()),
        "municipalities": int(demo["workplace_address_municipality"].nunique()),
        "occupations": int(demo["occupation"].nunique()),
        "rows_with_extracted_skills": int(extracted_count),
        "rows_with_default_skill_fill": int(len(demo) - extracted_count),
        "metadata_bytes": DEMO_METADATA.stat().st_size,
        "index_bytes": DEMO_INDEX.stat().st_size,
        "snapshot_date": SNAPSHOT_DATE,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
