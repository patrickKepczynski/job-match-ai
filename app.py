import os
import json
import datetime
from pathlib import Path

import pandas as pd
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
import gc
from zoneinfo import ZoneInfo

from pii import mask_pii
from cv_utils import (
    FICTIONAL_CVS,
    MAX_PDF_BYTES,
    VALID_FIELDS,
    build_cv_digest,
    build_local_profile,
    extract_pdf_text,
    local_nearby_locations,
    validate_profile_response,
)
from search_utils import (
    build_rank_prompt,
    normalize_recommendations,
    score_and_filter_jobs,
)
from gemini_service import GeminiService, parse_json_response

BASE_DIR = Path(__file__).resolve().parent


def get_setting(key, default=None):
    """Read a Streamlit secret first, then an environment variable."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


def as_bool(value, default=True):
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


DEMO_MODE = as_bool(get_setting("DEMO_MODE", "true"), True)
# Gemini is opt-in twice: ENABLE_GEMINI must be true AND the visitor must
# consent. It is disabled by default for the initial public demo, even if an
# older GEMINI_API_KEY still exists in Streamlit Cloud secrets.
ENABLE_GEMINI = as_bool(get_setting("ENABLE_GEMINI", "false"), False)
GEMINI_MODEL = str(get_setting("GEMINI_MODEL", "gemini-3.1-flash-lite") or "gemini-3.1-flash-lite")
try:
    MAX_GEMINI_CALLS = int(get_setting("MAX_GEMINI_CALLS_PER_SESSION", 6) or 6)
except (TypeError, ValueError):
    MAX_GEMINI_CALLS = 6
MAX_GEMINI_CALLS = max(1, MAX_GEMINI_CALLS)
GEMINI_API_KEY = str(get_setting("GEMINI_API_KEY", "") or "").strip()
AZURE_CONNECTION_STRING = get_setting("AZURE_STORAGE_CONNECTION_STRING", None)

DATA_DIR = BASE_DIR / "demo_data" if DEMO_MODE else BASE_DIR
LOCAL_METADATA = str(DATA_DIR / "metadata.parquet")
LOCAL_INDEX = str(DATA_DIR / "index.faiss")
CV_DIR = BASE_DIR / "demo_data" / "fictional_cvs"


# ==========================================
# 1. KONFIGURATION & GRÄNSSNITT (UI)
# ==========================================
st.set_page_config(page_title="AI-driven jobbmatchning", page_icon="🤖", layout="wide")

st.markdown("""
    <style>

    /* Kapar topp-paddingen på hela sidan med 50% */
    .block-container {
        padding-top: 3rem !important;
        padding-bottom: 1rem !important;
    }

    /* Global bakgrundsfärg för applikationen */
    .stApp, .stMain, [data-testid="stAppViewMain"] {
        background-color: #134a57 !important;
    }

    /* Solid mörkgrå bakgrund för Streamlit-containers (CV-uppladdning och jobbkort)
       eftersom transparent bakgrund skapar renderingsproblem på vissa enheter. */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {
        background-color: #1e1f20 !important;
        border-color: #3f0980 !important;
        border-radius: 12px !important;
    }

    /* Säkerställ hög kontrast (vit text) inuti de mörka korten */
    [data-testid="stVerticalBlockBorderWrapper"] p,
    [data-testid="stVerticalBlockBorderWrapper"] h1,
    [data-testid="stVerticalBlockBorderWrapper"] h2,
    [data-testid="stVerticalBlockBorderWrapper"] h3,
    [data-testid="stVerticalBlockBorderWrapper"] h4,
    [data-testid="stVerticalBlockBorderWrapper"] span,
    [data-testid="stVerticalBlockBorderWrapper"] label,
    [data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] {
        color: #ffffff !important;
    }

    /* Länkar ställs till ljusblå för tydlig Call-to-Action */
    [data-testid="stVerticalBlockBorderWrapper"] a {
        color: #4da3ff !important;
        text-decoration: none !important;
        font-weight: 600 !important;
    }

    /* Visuell feedback för filuppladdningszonen (Dropzone) */
    [data-testid="stFileUploadDropzone"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px dashed rgba(255, 255, 255, 0.3) !important;
        border-radius: 8px !important;
    }

    /* ---------------------------------------------------- */
    /* STIL FÖR INFO-KNAPPEN (Mobil & Desktop)              */
    /* ---------------------------------------------------- */

    /* Behållaren är nu 100% bred tack vare Python-koden.
       Nu krymper vi själva knappen och centrerar den! */
    div.stButton button {
        background-color: #0b3b60 !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        color: #ffffff !important;
        padding: 0.4rem 2rem !important;

        /* DEN ULTIMATA LÖSNINGEN: */
        width: max-content !important; /* Åsidosätter Streamlits 100%-bredd på knappen */
        margin: 0 auto !important;     /* Centrerar knappen i den breda behållaren */
        display: block !important;     /* Krävs för att margin: auto ska fungera */

        border-radius: 8px !important;
        transition: all 0.3s ease !important;
    }

    div.stButton button:hover {
        background-color: #115386 !important;
        border-color: #4da3ff !important;
        color: #ffffff !important;
    }

    div.stButton button:focus:not(:active) {
        border-color: #4da3ff !important;
        color: #ffffff !important;
        box-shadow: none !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ==========================================
# 2. GEMINI-CONFIGURATION (VALFRI)
# ==========================================

gemini_client = None
gemini_init_error = None
if ENABLE_GEMINI and GEMINI_API_KEY:
    try:
        from google import genai
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception:
        gemini_init_error = "Gemini-klienten kunde inte initieras. Lokal matchning används."

if "gemini_service" not in st.session_state:
    st.session_state.gemini_service = GeminiService(
        gemini_client,
        model_name=GEMINI_MODEL,
        max_calls=MAX_GEMINI_CALLS,
        max_retries=2,
        backoff_seconds=1.5,
    )
if "external_processing_consent" not in st.session_state:
    st.session_state.external_processing_consent = False
if "profile_notice" not in st.session_state:
    st.session_state.profile_notice = ""


# ==========================================
# 3. DATA- OCH MODELLHANTERING
# ==========================================

def get_cache_trigger():
    """Datumnyckel för Azure-synkronisering i produktionsläge."""
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    if now_utc.time() < datetime.time(3, 15):
        trigger_date = (now_utc - datetime.timedelta(days=1)).date()
    else:
        trigger_date = now_utc.date()
    return trigger_date.strftime("%Y-%m-%d")


@st.cache_data(show_spinner=False)
def download_data_from_azure(cache_trigger, conn_str):
    """Nedladdning för Azure-konfigurerade produktioner. Ingen CV-data cachas här."""
    updated_files = []
    try:
        from azure.storage.blob import BlobServiceClient
        temp_service_client = BlobServiceClient.from_connection_string(conn_str)
        container_client = temp_service_client.get_container_client("job-data")
        files_to_sync = [
            ("metadata.parquet", LOCAL_METADATA),
            ("index.faiss", LOCAL_INDEX),
        ]
        for blob_name, local_path in files_to_sync:
            blob_client = container_client.get_blob_client(blob_name)
            should_update = False
            if not os.path.exists(local_path):
                should_update = True
            else:
                blob_props = blob_client.get_blob_properties()
                if blob_props.last_modified.timestamp() > os.path.getmtime(local_path):
                    should_update = True
            if should_update:
                with open(local_path, "wb") as f:
                    f.write(blob_client.download_blob().readall())
                updated_files.append(blob_name)
        return {"status": "success", "updated": updated_files}
    except Exception:
        return {"status": "error"}


if DEMO_MODE:
    if not (os.path.exists(LOCAL_METADATA) and os.path.exists(LOCAL_INDEX)):
        st.error("Kritiskt fel: Demodata saknas i demo_data/. Kör scripts/build_demo_data.py.")
        st.stop()
elif AZURE_CONNECTION_STRING:
    with st.spinner("Säkerställer senaste datan från Azure..."):
        result = download_data_from_azure(get_cache_trigger(), AZURE_CONNECTION_STRING)
    if result["status"] != "success":
        if os.path.exists(LOCAL_METADATA) and os.path.exists(LOCAL_INDEX):
            st.warning("Kunde inte nå Azure just nu. Använder befintliga lokala filer.")
        else:
            st.error("Kritiskt fel: Kunde inte hämta data från Azure och inga lokala filer finns.")
            st.stop()
else:
    if not (os.path.exists(LOCAL_METADATA) and os.path.exists(LOCAL_INDEX)):
        st.error("Kritisk brist: Lokala sökfiler saknas och Azure är inte konfigurerat.")
        st.stop()


@st.cache_resource(max_entries=1)
def load_embedding_model():
    """Laddar embeddingsmodellen en gång per process (ingen användardata)."""
    return SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")


@st.cache_resource(max_entries=1)
def load_search_assets(timestamp, metadata_path, index_path):
    """Läser in delade, icke-personliga sökassets."""
    try:
        index = faiss.read_index(index_path)
        metadata = pd.read_parquet(metadata_path)
        if "id" in metadata.columns:
            metadata = metadata.set_index("id")
        if len(metadata) != int(index.ntotal):
            raise ValueError("FAISS-indexet och metadata har olika antal rader.")
        return index, metadata
    except Exception as exc:
        st.error(f"Fel vid inläsning av lokala datafiler: {exc}")
        st.stop()


file_ts = os.path.getmtime(LOCAL_METADATA) if os.path.exists(LOCAL_METADATA) else 0
try:
    model_ai = load_embedding_model()
except Exception:
    st.error("Kunde inte ladda embeddingsmodellen intfloat/multilingual-e5-small.")
    st.stop()
index, metadata = load_search_assets(file_ts, LOCAL_METADATA, LOCAL_INDEX)
KNOWN_MUNICIPALITIES = [
    str(m) for m in metadata.get("workplace_address_municipality", pd.Series(dtype=str)).dropna().unique()
    if str(m).strip()
]


# ==========================================
# 4. HJÄLPFUNKTIONER FÖR PROFIL, ORTER & LLM
# ==========================================

def gemini_is_active():
    """True only when Gemini is configured, consented to, and within the session limit."""
    service = st.session_state.get("gemini_service")
    return bool(
        ENABLE_GEMINI
        and service
        and service.configured
        and st.session_state.get("external_processing_consent", False)
        and not service.limit_reached
    )


def status_message(status):
    if status == "limit_reached":
        return "Sessionsgränsen för Gemini-anrop är nådd. Lokal matchning används."
    if status == "not_configured":
        return ""
    return "Gemini kunde inte användas just nu. Lokal matchning används."


def get_nearby_locations(city, use_gemini):
    """Gemini commute estimate when consented; deterministic local fallback otherwise."""
    city_clean = (city or "").strip()
    if not city_clean:
        return {"display": [], "search": []}
    if use_gemini:
        prompt = f"""
        Lista relevanta kommuner och större stadsdelar inom cirka 60 minuters pendlingsresa från {city_clean}.
        Svara ENDAST i detta JSON-format:
        {{
            "municipalities": ["Kommun 1", "Kommun 2"],
            "neighborhoods": ["Stadsdel 1", "Stadsdel 2"]
        }}
        """
        text, status = st.session_state.gemini_service.generate_text(prompt, temperature=0.1)
        data = parse_json_response(text) if status == "ok" else None
        if isinstance(data, dict):
            known = {m.lower(): m for m in KNOWN_MUNICIPALITIES}
            raw_municipalities = data.get("municipalities", [])
            municipalities = []
            if isinstance(raw_municipalities, list):
                for value in raw_municipalities:
                    if not isinstance(value, str):
                        continue
                    mapped = known.get(value.strip().lower())
                    if mapped and mapped.lower() not in [m.lower() for m in municipalities]:
                        municipalities.append(mapped.lower())
            if city_clean.lower() not in municipalities:
                if city_clean.lower() in known:
                    municipalities.insert(0, city_clean.lower())
            neighborhoods = []
            raw_neighborhoods = data.get("neighborhoods", [])
            if isinstance(raw_neighborhoods, list):
                neighborhoods = [
                    str(v).strip().lower() for v in raw_neighborhoods
                    if isinstance(v, str) and str(v).strip()
                ][:20]
            if municipalities:
                return {
                    "display": municipalities,
                    "search": list(dict.fromkeys(municipalities + neighborhoods)),
                }
        if status != "ok":
            st.session_state.profile_notice = status_message(status)
    return local_nearby_locations(city_clean)


def build_profile_prompt(digest):
    """Build the Gemini profile prompt from the controlled local digest only."""
    digest_text = json.dumps(digest, ensure_ascii=False)
    return f"""
    Du är en strikt rekryteringsassistent. Din uppgift är att analysera en lokal,
    PII-maskad och strukturerad CV-sammanfattning för en AI-sökmotor.

    Viktigt:
    - Du får ENDAST en strukturerad digest med kontrollerade kompetensnyckelord,
      yrkesområde, ort, erfarenhetsnivå, utbildning, språk och yrkestitlar.
      Ingen rå CV-text finns och du ska inte hitta på personuppgifter.
    - target_city ska vara samma som digest.target_city eller en tom sträng.
    - target_field ska vara ett av de giltiga yrkesområdena nedan.
    - synonyms: 3-5 yrkestitlar eller nära relaterade sökord.
    - keywords: upp till 12 viktiga hårdkompetenser.
    - anonymized_profile och search_query ska vara på svenska och innehålla
      yrkesinriktning, erfarenhetsnivå och kompetenser, inte personuppgifter.

    Giltiga yrkesområden:
    {json.dumps(VALID_FIELDS, ensure_ascii=False)}

    Svara EXAKT i detta JSON-format:
    {{
      "anonymized_profile": "Kort, yrkesinriktad sammanfattning...",
      "search_query": "Söksträng med yrkesinriktning och kompetenser...",
      "target_field": "Huvudsakligt yrkesområde",
      "synonyms": ["synonym1", "synonym2", "synonym3"],
      "target_city": "Stadens namn eller tom sträng",
      "experience_level": "Student/Junior",
      "keywords": ["viktigaste", "hårdkompetenserna"]
    }}

    LOKAL STRUKTURERAD CV-DIGEST:
    {digest_text}
    """


def analyze_cv_profile(cv_text, use_gemini, municipalities):
    """Derive a search profile locally, optionally enhanced by Gemini.

    Only the bounded structured digest is sent to Gemini, never raw CV text.
    """
    digest = build_cv_digest(cv_text, municipalities)
    local_profile = build_local_profile(digest)
    if not use_gemini:
        return local_profile, "local"
    prompt = build_profile_prompt(digest)
    text, status = st.session_state.gemini_service.generate_text(prompt, temperature=0.1)
    if status == "ok" and text:
        parsed = parse_json_response(text)
        if isinstance(parsed, dict):
            profile = validate_profile_response(parsed, local_profile, municipalities)
            return profile, "ok"
        return local_profile, "empty_response"
    return local_profile, status


def process_cv_bytes(file_bytes):
    """Extract, locally minimise and profile a PDF; never persist its content."""
    try:
        raw_text = extract_pdf_text(file_bytes)
    except ValueError as exc:
        st.warning(str(exc))
        return False

    # Mask locally before analysis. raw_text stays in memory for this request only.
    masked_text = mask_pii(raw_text)
    use_gemini = gemini_is_active()
    profile, status = analyze_cv_profile(masked_text, use_gemini, KNOWN_MUNICIPALITIES)
    # Drop references to raw CV text as soon as the digest/profile is built.
    del raw_text, masked_text

    st.session_state.user_data = profile
    source_label = "Gemini-bearbetad profil" if status == "ok" else "lokal profil"
    st.session_state.messages.append({
        "role": "info",
        "content": f"Profilanalys slutförd ({source_label}). Matchar primärt mot {profile.get('target_field', 'okänt yrkesområde')}.",
    })
    if status not in ("ok", "local"):
        st.session_state.profile_notice = status_message(status)

    target_city = str(profile.get("target_city", "") or "").strip()
    if target_city:
        st.session_state.messages.append({
            "role": "info",
            "content": f"Utgår från {target_city.title()} 🚀",
        })
        st.session_state.user_data["target_cities"] = get_nearby_locations(
            target_city, status == "ok" and gemini_is_active()
        )
        st.session_state.step = "SEARCHING"
        st.rerun()
    else:
        st.session_state.messages.append({
            "role": "info",
            "content": "Vilken stad söker du jobb i?",
        })
        st.session_state.step = "AWAITING_LOCATION"
        st.rerun()
    return True


@st.dialog("Hur funkar det?")
def show_how_it_works():
    if ENABLE_GEMINI and st.session_state.gemini_service.configured:
        semantic_text = (
            "DIN CV-text analyseras lokalt. Om du godkänner extern AI-bearbetning skickas endast en lokal, "
            "PII-maskad och strukturerad sammanfattning (kompetensnyckelord, yrkesområde, ort och erfarenhetsnivå) "
            "till Google Gemini för profilanalys, ortsförslag och omrankning. Annars körs lokal vektorsökning, "
            "yrkesfilter, nyckelordsboost och geografisk filtrering utan extern AI."
        )
    else:
        semantic_text = (
            "DIN CV-text analyseras lokalt. I den offentliga demon är extern AI-bearbetning (Gemini) avstängd. "
            "Appen använder lokal vektorsökning, yrkesfilter, nyckelordsboost och geografisk filtrering och visar "
            "resultat utan LLM-motivering. Gemini-integrationen finns kvar för en framtida uttryckligen aktiverad "
            "driftsättning; först då kan en lokal, PII-maskad och strukturerad sammanfattning skickas efter "
            "uttryckligt godkännande."
        )
    intro_html = """<div style="background-color: rgba(0, 0, 0, 0.2); padding: 25px; border-radius: 12px; color: #ffffff; font-size: 15px; line-height: 1.6;">
<p style="margin-top: 0;"><b>En datadriven AI-motor för smart jobbmatchning – i ett integritetsmedvetet demoläge.</b></p>
<p>Denna applikation analyserar CV:n med semantisk AI för att identifiera relevanta jobb baserat på faktisk innebörd – inte enbart nyckelord.</p>
<ul style="margin-top: 15px; margin-bottom: 15px; padding-left: 20px;">
<li style="margin-bottom: 8px;"><b>Matchningsgrad (%):</b> Beräknas via vektorlikhet mellan profil och annons samt nyckelordsboostning. Det är en heuristisk poäng, inte en sannolikhet för anställning.</li>
<li style="margin-bottom: 8px;"><b>Demodata:</b> I det offentliga demoläget visas ett mindre, privat transformerat demonstrationsdataset baserat på ett historiskt Platsbanken-underlag (snapshot 2026-04-27). Arbetsgivare och annons-ID:n är fiktiva, länkar är borttagna och texterna är syntetiskt återuppbyggda. Det är inte aktiva lediga jobb och ingen daglig synkronisering pågår.</li>
<li style="margin-bottom: 8px;"><b>Semantisk sökning:</b> __SEMANTIC__</li>
<li style="margin-bottom: 8px;"><b>Utan extern AI:</b> Appen fortsätter med lokala resultat utan påhittade motiveringar eller betyg.</li>
<li style="margin-bottom: 8px;"><b>Integritet:</b> E-post, telefonnummer, personnummer och LinkedIn/GitHub-länkar maskas lokalt med mönstermatchning. Mönstermatchning är inte en garanti för anonymitet; namn och adress kan finnas kvar i den lokala texten. Uppladdade PDF-filer bearbetas i minnet på den server som är värd för appen – inte i din webbläsare – och sparas eller loggas inte av appen.</li>
</ul>
<p style="margin-bottom: 0;">Projektet är ett portfolioarbete. Originalets Microsoft Fabric- och Azure-infrastruktur är historisk dokumentation och är inte aktiv i demoläget.</p>
</div>"""
    st.markdown(intro_html.replace("__SEMANTIC__", semantic_text), unsafe_allow_html=True)


# ==========================================
# 5. TILLSTÅNDSHANTERING (SESSION STATE)
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "step" not in st.session_state:
    st.session_state.step = "AWAITING_CV"
if "user_data" not in st.session_state:
    st.session_state.user_data = {}


# ==========================================
# 6. ANVÄNDARGRÄNSSNITT (FRONTEND)
# ==========================================
st.markdown("<h1 style='text-align: center; color: #f1cf0e;'>AI-driven jobbmatchning 🤖</h1>", unsafe_allow_html=True)

if DEMO_MODE:
    st.info(
        "🧪 **Demoläge:** Resultaten bygger på ett privat transformerat demonstrationsdataset "
        "från ett historiskt Platsbanken-underlag (snapshot 2026-04-27). "
        "Arbetsgivare och annons-ID:n är fiktiva, texterna är återuppbyggda och länkarna är borttagna. "
        "Detta är inte aktiva lediga tjänster och ingen daglig synkronisering pågår."
    )

spacer_left_btn, center_btn, spacer_right_btn = st.columns([1, 2, 1])
with center_btn:
    if st.button("ℹ️ Hur funkar det?", use_container_width=True):
        show_how_it_works()

for msg in st.session_state.messages:
    if msg["role"] == "info":
        st.markdown(f"<div style='text-align: center; font-size: 16px; color: #ffffff; margin-bottom: 20px;'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)


def render_job_card(actual_id, job, category=None, reason=None):
    employer_text = job.get("employer_name") if pd.notna(job.get("employer_name")) else "Okänd arbetsgivare"
    kommun_text = job.get("workplace_address_municipality") if pd.notna(job.get("workplace_address_municipality")) and job.get("workplace_address_municipality") != "" else "Okänd ort"
    pub_raw = str(job.get("publication_date", ""))
    pub_date = pub_raw[:10] if pub_raw not in ("nan", "None", "") and pub_raw else "Okänt"
    dead_raw = str(job.get("application_deadline", ""))
    deadline = dead_raw[:10] if dead_raw not in ("nan", "None", "") and dead_raw else "Okänt"
    job_url = str(job.get("webpage_url", "") or "").strip()
    headline = str(job.get("headline", "") or "Demotjänst")

    with st.container(border=True):
        logo_col, text_col = st.columns([1, 6])
        with logo_col:
            logo_url = job.get("logo_url")
            if pd.notna(logo_url) and str(logo_url).startswith("http") and not DEMO_MODE:
                st.image(logo_url, use_container_width=True)
            else:
                st.markdown("<h1 style='text-align: center;'>🏢</h1>", unsafe_allow_html=True)
        with text_col:
            if job_url.startswith("http") and not DEMO_MODE:
                st.markdown(f"#### [{headline}]({job_url})")
            else:
                st.markdown(f"#### {headline}")
            st.markdown(f"**{employer_text}** - {kommun_text}")
            st.write(job.get("occupation", ""))
            st.caption(
                f"Publicerad: {pub_date} | Sista ansökan: {deadline} | "
                f"Annons-ID: {actual_id} | Matchningsgrad: {job['match_score']}%"
            )
            if category == "MATCH" and reason:
                st.success(f"**🟢 KÄRN-KOMPETENS:** {reason}")
            elif category == "STRETCH" and reason:
                st.warning(f"**🟠 STRETCH-MÅL:** {reason}")
            elif category is None:
                st.caption("Visad utan LLM-motivering.")
            if kommun_text and kommun_text != "Okänd ort":
                map_query = kommun_text.replace(" ", "+") if DEMO_MODE else f"{employer_text} {kommun_text}".replace(" ", "+")
                st.markdown(f"[📍 Visa på Google Maps](https://www.google.com/maps/search/?api=1&query={map_query})")


# ==========================================
# 7. UPPSTART: FILUPPLADDNING, FIKTIVA CV & CV-ANALYS
# ==========================================
if st.session_state.step == "AWAITING_CV":
    try:
        job_count = f"{len(metadata):,}".replace(",", " ")
    except Exception:
        job_count = "tusentals"

    spacer_left, center_upload, spacer_right = st.columns([1, 2, 1])
    with center_upload:
        with st.container(border=True):
            service = st.session_state.gemini_service
            if DEMO_MODE:
                st.markdown(
                    f"<h3 style='color: #ffffff; margin-top: 0;'>Få en skräddarsydd matchning mot {job_count} demotjänster</h3>",
                    unsafe_allow_html=True,
                )
                if service.configured:
                    intro_copy = (
                        "📄 Testa direkt med ett fiktivt CV eller ladda upp ditt eget CV i PDF-format. "
                        "Matchningen sker lokalt; Gemini används endast om du godkänner det."
                    )
                else:
                    intro_copy = (
                        "📄 Testa direkt med ett fiktivt CV eller ladda upp ditt eget CV i PDF-format. "
                        "Matchningen sker lokalt utan extern AI i detta demoläge."
                    )
                st.markdown(
                    f"<div style='color: #ffffff; font-size: 14px; margin-bottom: 15px;'>{intro_copy}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div style='color: #ffffff; font-size: 12px; margin-bottom: 10px;'>"
                    "Demodata: ett privat transformerat demonstrationsdataset från ett historiskt "
                    "Platsbanken-underlag (snapshot 2026-04-27). Inte aktiva tjänster."
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<h3 style='color: #ffffff; margin-top: 0;'>Få en skräddarsydd matchning mot {job_count}* lediga jobb på Platsbanken</h3>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div style='color: #ffffff; font-size: 14px; margin-bottom: 15px;'>📄 Ladda upp ditt CV i PDF-format så initieras AI-matchningen.</div>",
                    unsafe_allow_html=True,
                )
                if file_ts > 0:
                    cet_tz = ZoneInfo("Europe/Stockholm")
                    dt_utc = datetime.datetime.fromtimestamp(file_ts, tz=datetime.timezone.utc)
                    dt_cet = dt_utc.astimezone(cet_tz)
                    st.markdown(
                        f"<div style='color: #ffffff; font-size: 12px; font-style: italic; text-align: left; margin-top: 5px;'>"
                        f"*Jobbannonser uppdaterade den {dt_cet.strftime('%Y-%m-%d')}, kl. {dt_cet.strftime('%H:%M')}</div>",
                        unsafe_allow_html=True,
                    )

            if service.configured:
                st.checkbox(
                    "Jag godkänner att en lokal, PII-maskad och strukturerad sammanfattning av mitt CV "
                    "(kompetensnyckelord, yrkesområde, ort och erfarenhetsnivå – inte rå PDF-text) skickas "
                    "till Google Gemini för profilanalys, ortsförslag och omrankning.",
                    key="gemini_consent",
                )
                st.session_state.external_processing_consent = bool(st.session_state.get("gemini_consent", False))
                st.caption(
                    f"Aktuell modell: {GEMINI_MODEL}. Utan godkännande körs lokal semantisk matchning utan extern AI. "
                    "På Googles kostnadsfria nivå kan innehållet användas för att förbättra Googles produkter "
                    "och granskas enligt Googles villkor; kontrollera aktuella villkor och undvik känsliga personuppgifter."
                )
            else:
                st.session_state.external_processing_consent = False
                if not ENABLE_GEMINI:
                    st.info(
                        "Extern AI-bearbetning (Gemini) är avstängd i detta demoläge. Appen använder lokal semantisk "
                        "sökning, yrkesfilter, nyckelordsboost och geografisk filtrering utan extern AI."
                    )
                elif gemini_init_error:
                    st.warning(gemini_init_error)
                else:
                    st.info(
                        "Gemini är inte konfigurerat i den här miljön. Appen använder lokal semantisk "
                        "sökning, yrkesfilter, nyckelordsboost och geografisk filtrering utan extern AI."
                    )

            st.markdown(
                "<div style='color: #ffffff; font-size: 14px; margin-top: 6px; margin-bottom: 4px;'>"
                "<b>Testa direkt med ett fiktivt CV (inga personuppgifter krävs):</b></div>",
                unsafe_allow_html=True,
            )
            cv_labels = [label for label, _ in FICTIONAL_CVS]
            selected_label = st.selectbox("Fiktivt CV", cv_labels, key="fictional_cv_choice", label_visibility="collapsed")
            selected_file = dict((label, filename) for label, filename in FICTIONAL_CVS)[selected_label]
            if st.button("Använd valt fiktivt CV", use_container_width=True):
                cv_path = CV_DIR / selected_file
                if not cv_path.exists():
                    st.warning("Det valda fiktiva CV:et saknas i demo_data/fictional_cvs/.")
                elif process_cv_bytes(cv_path.read_bytes()):
                    st.stop()

            st.markdown(
                "<div style='color: #ffffff; font-size: 13px; margin-top: 14px; margin-bottom: 4px;'>"
                "<b>Eller ladda upp ditt eget CV som PDF:</b></div>",
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader("Ladda upp CV som PDF", type=["pdf"], key="cv_uploader")
            if uploaded_file is not None:
                if uploaded_file.size > MAX_PDF_BYTES:
                    st.warning(f"PDF-filen är för stor (max {MAX_PDF_BYTES // (1024 * 1024)} MB).")
                elif process_cv_bytes(uploaded_file.getvalue()):
                    st.stop()

            st.caption(
                "Integritet: Uppladdade PDF-filer bearbetas i minnet på den server som är värd för appen – inte i din "
                "webbläsare – för den här sessionen. Appen sparar eller loggar inte CV-innehållet. Mönstermatchning "
                "garanterar inte anonymitet. Skanna inte in onödiga personuppgifter och ladda inte upp känsliga "
                "dokument i en offentlig demo."
            )


# ==========================================
# 8. FALLBACK: INVÄNTAR GEOGRAFISK INPUT
# ==========================================
if st.session_state.step == "AWAITING_LOCATION":
    if prompt := st.chat_input("Vilken stad söker du jobb i?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Beräknar pendlingsområde och närliggande orter..."):
            location_info = get_nearby_locations(prompt, gemini_is_active())
            st.session_state.user_data["target_cities"] = location_info
            display_cities = location_info.get("display", [prompt])
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Initierar sökning inom området: {', '.join(display_cities).title()}.",
            })
            st.session_state.step = "SEARCHING"
            st.rerun()


# ==========================================
# 9. SÖKMOTOR & RAG-PIPELINE
# ==========================================
if st.session_state.step == "SEARCHING":
    with st.spinner("Matchar din profil mot relevanta jobb..."):
        loc_data = st.session_state.user_data.get("target_cities", {"display": [], "search": []})
        st.info(f"🔍 Letar efter jobb i: {', '.join(loc_data.get('display', [])).title() or 'valt område'}")

        if st.session_state.get("profile_notice"):
            st.warning(st.session_state.profile_notice)
            st.session_state.profile_notice = ""

        try:
            result = score_and_filter_jobs(
                index,
                metadata,
                model_ai,
                st.session_state.user_data,
                location_terms=loc_data.get("search", []),
            )
        except Exception:
            st.error("Sökningen kunde inte genomföras. Kontrollera att demodata och index är giltiga.")
            st.session_state.step = "DONE"
            st.stop()

        matches = result["matches"]
        local_results = result["local_results"]
        if result["broadened"]:
            st.toast("⚠️ Strikta sökord gav 0 träffar lokalt. Breddar sökningen...", icon="🔄")

        if matches.empty:
            st.warning("Inga matchningar hittades i det valda området. Prova en annan ort eller yrkesinriktning.")
        else:
            llm_recommendations = None
            llm_failure = None
            if gemini_is_active():
                rank_prompt = build_rank_prompt(st.session_state.user_data, result["rerank_candidates"])
                if rank_prompt:
                    text, status = st.session_state.gemini_service.generate_text(rank_prompt, temperature=0.5)
                    if status == "ok" and text:
                        parsed = parse_json_response(text)
                        recs = normalize_recommendations(parsed, matches)
                        if recs:
                            llm_recommendations = recs
                        else:
                            llm_failure = "empty_response"
                    else:
                        llm_failure = status
                else:
                    llm_failure = "empty_prompt"

            st.markdown("---")
            spacer_left, center_col, spacer_right = st.columns([1, 2, 1])
            with center_col:
                if llm_recommendations:
                    st.markdown(f"### {len(llm_recommendations)} AI-omrankade matchningar i ditt område! 🎯")
                    st.caption(
                        "Filtrerade via semantisk sökning, yrkesfilter och nyckelordsboost och omrankade av Gemini. "
                        "Motiveringarna är genererade av en språkmodell och ska ses som vägledning."
                    )
                    valid_rendered = 0
                    safe_ids = {str(x) for x in matches.index}
                    for rec in llm_recommendations:
                        if str(rec["id"]) not in safe_ids:
                            continue
                        job = matches.loc[rec["id"]]
                        render_job_card(rec["id"], job, rec.get("category"), rec.get("reason"))
                        valid_rendered += 1
                    if valid_rendered == 0:
                        st.warning("Inga rekommendationer kunde kopplas till sökresultatet. Lokala resultat visas i stället.")
                        llm_recommendations = None

                if not llm_recommendations:
                    st.markdown(f"### {len(local_results)} semantiska matchningar i ditt område 📄")
                    if llm_failure:
                        st.warning("Gemini kunde inte användas för omrankning just nu. Lokala resultat visas utan LLM-motivering.")
                    elif not ENABLE_GEMINI:
                        st.caption("Resultat utan LLM-omrankning: lokal semantisk sökning, yrkesfilter, nyckelordsboost och geografisk filtrering (extern AI-bearbetning är avstängd i detta demoläge).")
                    elif not st.session_state.gemini_service.configured:
                        st.caption("Resultat utan LLM-omrankning: lokal semantisk sökning, yrkesfilter, nyckelordsboost och geografisk filtrering (Gemini är inte konfigurerat).")
                    elif not st.session_state.external_processing_consent:
                        st.caption("Resultat utan LLM-omrankning: lokal semantisk sökning, yrkesfilter, nyckelordsboost och geografisk filtrering. Du har inte godkänt extern AI-bearbetning.")
                    else:
                        st.caption("Resultat utan LLM-omrankning: lokal semantisk sökning, yrkesfilter, nyckelordsboost och geografisk filtrering.")
                    st.caption("Ingen AI-motivering har genererats för dessa kort.")
                    for actual_id, job in local_results.iterrows():
                        render_job_card(actual_id, job, None, None)

            if "candidates" in locals():
                del candidates
            if "matches" in locals():
                del matches
            gc.collect()

        st.session_state.step = "DONE"

st.caption(
    "AI Career-Agent är ett portfolioarbete. Demodata är syntetiskt återuppbyggd och visar inte aktuella vakanser. "
    "Läs README för datakälla, begränsningar och integritetsinformation."
)
