import os
import re
import time
import json
import datetime
import numpy as np
import pandas as pd
import fitz  # PyMuPDF
import faiss
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer
import gc  #(Garbage Collector för RAM-städning)
from zoneinfo import ZoneInfo
from azure.storage.blob import BlobServiceClient
from pii import mask_pii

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

# Autentisering mot Google Gemini API
try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception as e:
    st.error("Kunde inte ladda API-nyckel. Kontrollera secrets.toml.")
    st.stop()


# ==========================================
# 2. DATA- OCH MODELLHANTERING
# ==========================================

# Vi mappar de lokala filnamnen vid lokal testmiljö, så att vi kan köra utan Azure-anslutning när vi utvecklar.
LOCAL_METADATA = "metadata.parquet"  # Innehåller annons-datan 
LOCAL_INDEX = "index.faiss"     # FAISS-indexet 

def get_cache_trigger():
    """
    Skapar en unik nyckel som ändras kl 03:05 UTC varje dag.
    Detta tvingar Streamlit att köra download_data_from_azure() 
    på nytt efter att GitHub Actions har kört sin ping.
    """
    # Vi utgår från UTC-tid eftersom vår YAML-fil körs i UTC
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    
    # Om klockan är före 03:15 UTC, betrakta det som "gårdagens" körning
    if now_utc.time() < datetime.time(3, 15):
        trigger_date = (now_utc - datetime.timedelta(days=1)).date()
    else:
        trigger_date = now_utc.date()
        
    return trigger_date.strftime("%Y-%m-%d")

@st.cache_data(show_spinner=False)
def download_data_from_azure(cache_trigger, conn_str):
    """
    Kärnlogik för nedladdning. Helt fri från st.spinner och st.toast.
    Returnerar en lista med filer som uppdaterades, eller ett felmeddelande.
    """
    updated_files = []
    
    try:
        temp_service_client = BlobServiceClient.from_connection_string(conn_str)
        container_client = temp_service_client.get_container_client("job-data")

        files_to_sync = [
            ("metadata.parquet", LOCAL_METADATA), 
            ("index.faiss", LOCAL_INDEX)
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

    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- 1. KÖR NEDLADDNINGEN ---
if "AZURE_STORAGE_CONNECTION_STRING" in st.secrets:
    conn_str = st.secrets["AZURE_STORAGE_CONNECTION_STRING"]
    
    # Kör UI-logiken HÄR, utanför cachen
    with st.spinner("Säkerställer senaste datan från Azure..."):
        # Notera att vi anropar rätt funktion här!
        result = download_data_from_azure(get_cache_trigger(), conn_str)
    
    if result["status"] != "success":
        if os.path.exists(LOCAL_METADATA) and os.path.exists(LOCAL_INDEX):
            st.warning(f"Kunde inte nå Azure just nu. Använder befintliga sparade filer. Fel: {result['message']}")
        else:
            st.error(f"Kritiskt fel: Kunde inte hämta data från Azure och inga lokala filer finns. Fel: {result['message']}")
            st.stop()
else:
    if not (os.path.exists(LOCAL_METADATA) and os.path.exists(LOCAL_INDEX)):
        st.error("Kritisk brist: AZURE_STORAGE_CONNECTION_STRING saknas i secrets.toml")
        st.stop()


# --- 2. LADDA MODELLER OCH ASSETS ---

@st.cache_resource(max_entries=1) # Max entries stoppar minnesläckan över tid!
def load_embedding_model():
    #Laddar in AI-modellen till RAM-minnet en gång per session.
    return SentenceTransformer('intfloat/multilingual-e5-small')

@st.cache_resource(max_entries=1) # Max entries
def load_search_assets(timestamp):
    #Läser in FAISS-indexet och metadatan från hårddisken till RAM-minnet.
    try:
        index = faiss.read_index(LOCAL_INDEX)
        
        # Använder Pandas Parquet för snabbare och extremt minnessnål laddning
        # Eftersom vi sparade "category" i ETL, minns Pandas det och sparar 60% RAM automatiskt!
        metadata = pd.read_parquet(LOCAL_METADATA) 

        if 'id' in metadata.columns:
            metadata = metadata.set_index('id')

        return index, metadata
    except Exception as e:
        st.error(f"Fel vid inläsning av lokala datafiler: {e}")
        st.stop()

# 2. Skapa kvitto och hantera minnet (Triggar omladdning om filen ändrats på disk)
file_ts = os.path.getmtime(LOCAL_METADATA) if os.path.exists(LOCAL_METADATA) else 0

# 3. Laddar in tunga assets direkt 
model_ai = load_embedding_model()
index, metadata = load_search_assets(file_ts)


# ==========================================
# 3. LLM-INTEGRATION & HJÄLPFUNKTIONER
# ==========================================
def ask_gemini_safe(prompt, model_name="gemini-3.1-flash-lite-preview", max_retries=3, temp=0.1): # Låg temperatur för att minimera hallucinationer och bibehålla strikt format, särskilt viktigt för JSON-svar.
    wait_time = 2

    # Säker wrapper för anrop till LLM med inbyggd retry-loop och exponering av fel i UI:t.
    for attempt in range(max_retries):
        try:
            res = client.models.generate_content(
                model=model_name, 
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "temperature": temp
                }
            )
            return res.text 
        except Exception as e:
            if attempt < max_retries - 1:
                # Valfritt: En diskret toast när den försöker igen, så du vet att den kämpar på i bakgrunden
                st.toast(f"⚠️ Nätverksstrul. Försöker igen (försök {attempt + 1}/{max_retries})...", icon="⏳")
                time.sleep(wait_time)
                wait_time *= 2 
            else:
                print(f"API Error efter max försök: {e}")
                # HÄR SKICKAR VI FELET TILL UI:t
                st.error(f"🚨 Kritiskt nätverksfel: Kunde inte nå Googles AI-tjänster efter {max_retries} försök. Detaljer: {e}")
                return None

def get_nearby_locations(city):
    prompt = f"""
    Lista alla relevanta kommuner och större stadsdelar inom cirka 60 minuters pendlingsresa från {city}. 
    Svara ENDAST i detta JSON-format:
    {{
        "municipalities": ["Kommun 1", "Kommun 2"],
        "neighborhoods": ["Stadsdel 1", "Stadsdel 2"]
    }}
    """
    res = ask_gemini_safe(prompt)
    try:
        if res:
            data = json.loads(res)
            muni = [c.strip().lower() for c in data.get("municipalities", []) if c.strip()]
            # Säkerställ att startstaden alltid är med i kommunlistan
            if city.lower() not in muni:
                muni.insert(0, city.lower())
            
            neigh = [c.strip().lower() for c in data.get("neighborhoods", []) if c.strip()]
            
            return {
                "display": muni,               # Det som syns i appen
                "search": list(set(muni + neigh)) # Allt som används i sökningen
            }
    except Exception as e:
        print(f"JSON Parsing Error för orter: {e}")
    
    # Fallback om något går fel
    return {"display": [city.lower()], "search": [city.lower()]}

def extract_text_from_pdf(file):
    # Extraherar råtext från en uppladdad PDF-fil.
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return "".join([page.get_text() for page in doc])

def anonymize_and_extract(cv_text):
    # Maska lokalt innan texten kortas av och skickas till API:t
    cv_text = mask_pii(cv_text)
    prompt = f"""
    Du är en strikt rekryteringsassistent. Din uppgift är att analysera detta CV för en AI-sökmotor.
    
    1. ANONYMISERA: Ta bort namn, kontaktuppgifter och ålder. Sammanfatta erfarenheten.
    2. SEARCH IDENTITY: Skapa en komprimerad söksträng optimerad för vektorsökning. Fokusera 80% på personens NUVARANDE utbildning/mål-yrke och tekniska hårdkompetenser. Max 20% på historik.
    3. SYNONYMER: Ge 3-5 starka synonymer eller relaterade yrkestitlar till personens målyrke för att bredda sökningen (t.ex. BI-analytiker -> Data Analyst, SQL-utvecklare).
    4. PLATS: Identifiera staden där personen BOR (Titta på hemadress eller kontaktuppgifter). Ignorera orter för utbildning, skolor eller tidigare arbetsplatser. Tom sträng om uppgift saknas.
    5. ERFARENHETSNIVÅ: Bedöm som "Student/Junior", "Medior" eller "Senior".

    Svara EXAKT i detta JSON-format:
    {{
      "anonymized_profile": "Din tvättade sammanfattning här...",
      "search_query": "Söksträng med tunga nyckelord för vektormodellen...",
      "target_field": "Huvudsakligt yrkesfält",
      "synonyms": ["synonym1", "synonym2", "synonym3"],
      "target_city": "Stadens namn eller tom sträng",
      "experience_level": "Student/Junior",
      "keywords": ["viktigaste", "hårdkompetenserna"]
    }}

    CV TEXT:
    {cv_text[:8000]}
    """
    
    res = ask_gemini_safe(prompt, temp=0.1)
    
    if res is None:
        return {"anonymized_profile": "Nätverksfel", "search_query": "", "target_field": "Okänt yrke", "synonyms": [], "target_city": "", "experience_level": "Okänd", "keywords": []}
    
    try:
        return json.loads(res.replace("```json", "").replace("```", "").strip())
    except Exception as e:
        print(f"JSON Parsing Error:\n{res}")
        return {"anonymized_profile": "Kunde inte anonymisera", "search_query": "", "target_field": "Okänt yrke", "synonyms": [], "target_city": "", "experience_level": "Okänd", "keywords": []}


@st.dialog("Hur funkar det?")
def show_how_it_works():

    #Pedagogisk popup-modal som förklarar systemets arkitektur för slutanvändaren.
    #Använder @st.dialog för att skapa en ren användarupplevelse utan att störa appens huvudflöde.
    # HTML-innehåll för systembeskrivning. Notera: Ingen indentering för att undvika kodblocks-buggen.

    intro_html = """<div style="background-color: rgba(0, 0, 0, 0.2); padding: 25px; border-radius: 12px; color: #ffffff; font-size: 15px; line-height: 1.6;">
<p style="margin-top: 0;"><b>En datadriven AI-motor för smart jobbmatchning.</b></p>
<p>Denna applikation analyserar CV:n med semantisk AI för att identifiera relevanta jobb baserat på faktisk innebörd – inte enbart nyckelord.</p>
<ul style="margin-top: 15px; margin-bottom: 15px; padding-left: 20px;">
<li style="margin-bottom: 8px;"><b>Matchningsgrad (%):</b> Beräknas via avancerad vektor-likhet mellan profil och annons.</li>
<li style="margin-bottom: 8px;"><b>Varför matchar jobbet:</b> Transparent motivering genererad av LLM (Large Language Model).</li>
<li style="margin-bottom: 8px;"><b>Datapipeline:</b> Automatiserad synkronisering varje morgon mot Platsbanken för färska annonser.</li>
<li style="margin-bottom: 8px;"><b>Integritet:</b> E-post, svenska telefonnummer, personnummer och LinkedIn/GitHub-länkar maskas lokalt med mönstermatchning. Övrig CV-text, t.ex. namn och adress, skickas till Google Gemini för analys.</li>
</ul>
<p style="margin-bottom: 0;">Målet är att effektivisera jobbsökandet genom semantisk förståelse av faktisk kompetens.</p>
</div>"""
    st.markdown(intro_html, unsafe_allow_html=True)

# ==========================================
# 4. TILLSTÅNDSHANTERING (SESSION STATE)
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "step" not in st.session_state:
    st.session_state.step = "AWAITING_CV"
if "user_data" not in st.session_state:
    st.session_state.user_data = {}


# ==========================================
# 5. ANVÄNDARGRÄNSSNITT (FRONTEND)
# ==========================================
st.markdown("<h1 style='text-align: center; color: #f1cf0e;'>AI-driven jobbmatchning 🤖</h1>", unsafe_allow_html=True)

# Vi använder samma centreringslogik [1, 2, 1] som uppladdningsrutan!
spacer_left_btn, center_btn, spacer_right_btn = st.columns([1, 2, 1])
with center_btn:
    # Vi sätter PÅ use_container_width så behållaren fyller kolumnen, 
    # CSS:en kommer sedan krympa själva knappen inuti den.
    if st.button("ℹ️ Hur funkar det?", use_container_width=True):
        show_how_it_works()

# Renderar sparad chatthistorik
for msg in st.session_state.messages:
    if msg["role"] == "info":
        st.markdown(f"<div style='text-align: center; font-size: 16px; color: #ffffff; margin-bottom: 20px;'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        with st.chat_message(msg["role"]): 
            st.markdown(msg["content"], unsafe_allow_html=True)

# UPPSTART: Filuppladdning och CV-Extraktion
if st.session_state.step == "AWAITING_CV":
    
    # Hämta storlek på dataset för att visa systemets kapacitet
    try:
        job_count = f"{len(metadata):,}".replace(",", " ")
    except:
        job_count = "tusentals"

    spacer_left, center_upload, spacer_right = st.columns([1, 2, 1])
    with center_upload:
        with st.container(border=True):
            st.markdown(f"<h3 style='color: #ffffff; margin-top: 0;'> Få en skräddarsydd matchning mot {job_count}* lediga jobb på Platsbanken</h3>", unsafe_allow_html=True)
            st.markdown("<div style='color: #ffffff; font-size: 14px; margin-bottom: 15px;'>📄 Ladda upp ditt CV i PDF-format så initieras AI-matchningen.</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #ffffff; font-size: 12px; margin-bottom: 10px;'>CV-texten analyseras av Google Gemini. Vissa kontaktuppgifter maskas först, men inte namn eller adress.</div>", unsafe_allow_html=True)
            uploaded_file = st.file_uploader("", type="pdf")

            if file_ts > 0:
                # Använd Sveriges/Europas tidszon (hanterar sommar/vintertid automatiskt)
                cet_tz = ZoneInfo("Europe/Stockholm")
                
                # Läs in tidsstämpeln som UTC och konvertera till vår lokala tidszon
                dt_utc = datetime.datetime.fromtimestamp(file_ts, tz=datetime.timezone.utc)
                dt_cet = dt_utc.astimezone(cet_tz)
                
                # Formatera som ÅÅÅÅ-MM-DD HH:MM
                update_date = dt_cet.strftime('%Y-%m-%d')
                update_time = dt_cet.strftime('%H:%M')
                
                st.markdown(f"<div style='color: #ffffff; font-size: 12px; font-style: italic; text-align: left; margin-top: 5px;'>*Jobbannonser uppdaterade den {update_date}, kl. {update_time}</div>", unsafe_allow_html=True)
            
    if uploaded_file:
        with st.spinner("Analyserar din erfarenhet och kompetens..."):
            raw_text = extract_text_from_pdf(uploaded_file)
            ai_data = anonymize_and_extract(raw_text)

            # NÖDBROMS
            # Om AI-analysen kraschade helt, avbryt processen.
            if ai_data.get("anonymized_profile") == "Nätverksfel":
                st.warning("Ett fel uppstod vid tolkningen av ditt CV, troligtvis på grund av en nätverksbegränsning eller brandvägg. Vänligen ladda om sidan eller försök på ett annat nätverk.")
                st.stop() # Stoppar applikationen från att köra vidare koden nedanför!

            st.session_state.user_data.update(ai_data)
            
            target_city = ai_data.get("target_city", "").strip()
            
            # Beslutsträd: Saknas ort i CV:t bryts loopen för manuell input.
            if target_city:
                st.session_state.messages.append({"role": "info", "content": f"Profilanalys slutförd. Matchar primärt mot {ai_data['target_field']}. Utgår från {target_city.title()} 🚀"})
                st.session_state.user_data["target_cities"] = get_nearby_locations(target_city)
                st.session_state.step = "SEARCHING"
                st.rerun()
            else:
                st.session_state.messages.append({"role": "info", "content": f"Profilanalys slutförd. Matchar primärt mot **{ai_data['target_field']}**. Vilken stad söker du jobb i?"})
                st.session_state.step = "AWAITING_LOCATION"
                st.rerun()
                
# FALLBACK: Inväntar geografisk input från användaren
if st.session_state.step == "AWAITING_LOCATION":
    if prompt := st.chat_input("Vilken stad söker du jobb i?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.spinner("Beräknar pendlingsradie och närliggande orter..."):
            # 1. Hämta den nya strukturen (med display och search)
            location_info = get_nearby_locations(prompt)
            st.session_state.user_data["target_cities"] = location_info
            
            # 2. Plocka ut bara kommunerna ("display") för att visa snyggt i chatten
            display_cities = location_info.get("display", [prompt])
            
            st.session_state.messages.append({"role": "assistant", "content": f"Initierar sökning inom klustret: {', '.join(display_cities).title()}."})
            st.session_state.step = "SEARCHING"
            st.rerun()


# ==========================================
# 6. SÖKMOTOR & RAG-PIPELINE (Retrieval-Augmented Generation)
# ==========================================
if st.session_state.step == "SEARCHING":
    
    with st.spinner("Matchar din profil mot relevanta jobb..."):
        
        # Vi använder den renodlade 'search_query' för att slippa historiskt brus!
        # Fallback till 'anonymized_profile' om den saknas.
        query_text = st.session_state.user_data.get('search_query', st.session_state.user_data.get('anonymized_profile', ''))
        cv_query = f"query: {query_text}"
        
        # Tvinga normalisering
        cv_emb = model_ai.encode([cv_query], normalize_embeddings=True).astype('float32')
        
        # Utför KNN-sökning
        D, I = index.search(cv_emb, 4000)
        candidates = metadata.iloc[I[0]].copy()

        candidates['distance'] = D[0]
        
        # Uppdaterad beräkning för att nå 90%+ vid bra matchningar
        raw_sim = candidates['distance']
        candidates['match_score'] = (((raw_sim - 0.4) / (0.75 - 0.4)) * 38 + 60).clip(60, 99).round(0).astype(int)
        
        # --- Geografisk Hard-Filtering ---
        loc_data = st.session_state.user_data.get("target_cities", {"display": [], "search": []})
        st.info(f"🔍 Letar efter jobb i: {', '.join(loc_data['display']).title()}")
        
        target_search_list = [c for c in loc_data["search"] if c.strip()]
        location_pattern = '|'.join([re.escape(c) for c in target_search_list])
        
        is_missing_municipality = candidates['workplace_address_municipality'].isna() | (candidates['workplace_address_municipality'] == "")
        mentions_city = (
            candidates['headline'].str.contains(location_pattern, case=False, na=False, regex=True) |
            candidates['description_text'].str.contains(location_pattern, case=False, na=False, regex=True)
        )

        # Vi letar nu efter ortnamnen i BÅDE kommun-kolumnen och texten samtidigt.
        matches = candidates[
            candidates['workplace_address_municipality'].str.contains(location_pattern, case=False, na=False) |
            candidates['headline'].str.contains(location_pattern, case=False, na=False) |
            candidates['description_text'].str.contains(location_pattern, case=False, na=False)
]

        # EXPANDERAD YRKES-FILTRERING & KEYWORD BOOST
        target_field = st.session_state.user_data.get("target_field", "").strip()
        synonyms = st.session_state.user_data.get("synonyms", [])
        keywords = st.session_state.user_data.get("keywords", [])
        exp_level = st.session_state.user_data.get("experience_level", "Okänd")
        
        # Bygg ett brett nätverk av sökord (Fångar upp nischade jobb som XR)
        valid_terms = [t for t in (synonyms + [target_field]) if len(t) > 2]
        
        if valid_terms:
            field_pattern = '|'.join([re.escape(w) for w in valid_terms])
            
            # Testa att filtrera stenhårt
            strict_matches = matches[
                matches['occupation_field'].str.contains(field_pattern, case=False, na=False) |
                matches['occupation_group'].str.contains(field_pattern, case=False, na=False) |
                matches['headline'].str.contains(field_pattern, case=False, na=False) |
                matches['description_text'].str.contains(field_pattern, case=False, na=False) 
            ]
            
            # Skyddsnätet! 
            # Om det stenhårda filtret hittade jobb, använd det. 
            # Annars, behåll den bredare listan och låt Gemini leta bland dem istället.
            if not strict_matches.empty:
                matches = strict_matches
            else:
                st.toast("⚠️ Strikta sökord gav 0 träffar lokalt. Breddar sökningen...", icon="🔄")


        # KEYWORD BOOSTING (Putta upp de bästa träffarna till toppen)
        if keywords:
            keyword_pattern = '|'.join([re.escape(k) for k in keywords])
            # Räkna träffar av kandidatens hårdkompetenser i annonsen
            matches['keyword_hits'] = matches['headline'].str.count(keyword_pattern, flags=re.IGNORECASE) + \
                                      matches['description_text'].str.count(keyword_pattern, flags=re.IGNORECASE)
            
            # Ge en boost på match_score (+5% per nyckelordsträff)
            matches['match_score'] = (matches['match_score'] + (matches['keyword_hits'] * 5)).clip(0, 100)
            
            # Sortera om baserat på den nya, boostade poängen
            matches = matches.sort_values(by='match_score', ascending=False)

        # Nu när bruset är rensat och ordnat, plockar vi de topp 100 bästa för LLM:en att kika på
        matches = matches.head(100)
        

        # 5. LLM-as-a-Judge (Re-ranking och motivering)
        if not matches.empty:
            jobs_context = ""
            # Begränsar till topp 30 för att optimera API-tokens och svarslatens
            for i, (idx, row) in enumerate(matches.head(30).iterrows()):
                jobs_context += f"\n[ID: {idx}] {row['headline']} ({row['occupation']})\n{row['description_text'][:200]}...\n"

            exp_level = st.session_state.user_data.get('experience_level', 'Okänd')

            rank_prompt = f"""
            Du agerar som en objektiv utvärderare. Baserat på profil: {st.session_state.user_data['anonymized_profile']}, välj ut de absolut bästa jobben (max 15).
            Kandidatnivå: {exp_level}.

            Viktigt: Tilltala användaren direkt i du-form (använd "du", "dig", "din") i din motivering. Undvik att skriva "kandidaten".

            KATEGORISERA VARJE JOBB ENLIGT FÖLJANDE MATRIS:
            - "MATCH": Passar din nuvarande tekniska och professionella nivå.
            - "STRETCH": Seniora roller (5+ år) som matchar din domän men kräver mer erfarenhet.

            Returnera EXAKT ett JSON-objekt enligt formatet nedan (Använd ID från kontexten): 
            [ {{ "id": "ID_FRÅN_LISTAN", "category": "MATCH", "reason": "Din personliga motivering till varför just du passar för detta jobb." }} ]
            
            JOBB-KANDIDATER: {jobs_context}
            """
            
            #När appen ska motivera varför du passar för de specifika jobben den har hittat, behöver den vara lite "smartare" och mer kreativ för att koppla ihop synonymer. Därför höjer vi temperaturen något.
            res = ask_gemini_safe(rank_prompt, temp=0.5)
            
            try:
                if res is None:
                    raise ValueError("Timeout från LLM-tjänsten. Vänligen försök igen.")
                
                recommendations = json.loads(res.replace("```json", "").replace("```", "").strip())
                
                st.markdown("---") 
                spacer_left, center_col, spacer_right = st.columns([1, 2, 1])
                
                with center_col:
                    loc_dict = st.session_state.user_data.get("target_cities", {})
                    primary_city = loc_dict.get("display", ["ditt område"])[0].title() if loc_dict else "ditt område"

                    st.markdown(f"### {len(recommendations)} AI-validerade jobb matchar din profil i ditt område! 🎯")
                    st.caption("Filtrerade via semantisk sökning och manuellt granskade av LLM.")
                    
                    valid_jobs_rendered = 0 
                    
                    for rec in recommendations:
                        # Säkerställ att LLM inte hallucinerat ett ID som inte existerar
                        str_job_id = str(rec['id'])
                        safe_index_list = [str(x) for x in matches.index]
                        
                        if str_job_id not in safe_index_list:
                            continue
                            
                        actual_id = matches.index[safe_index_list.index(str_job_id)]
                        job = matches.loc[actual_id]
                        valid_jobs_rendered += 1
                        
                        # Extraktion och formatering av presentationsdata
                        category = rec.get('category', 'MATCH')
                        cat_icon = "🟢 KÄRN-KOMPETENS" if category == "MATCH" else "🟠 STRETCH-MÅL"
                        
                        employer_text = job.get('employer_name') if pd.notna(job.get('employer_name')) else "Okänd arbetsgivare"
                        kommun_text = job.get('workplace_address_municipality') if pd.notna(job.get('workplace_address_municipality')) and job.get('workplace_address_municipality') != "" else "Okänd ort"
                        
                        pub_raw = str(job.get('publication_date', ''))
                        pub_date = pub_raw[:10] if pub_raw != 'nan' and pub_raw else "Okänt"
                        
                        dead_raw = str(job.get('application_deadline', ''))
                        deadline = dead_raw[:10] if dead_raw != 'nan' and dead_raw else "Okänt"
                        
                        job_url = job.get('webpage_url', '#')
                        
                        # Rendera jobb-kortet
                        with st.container(border=True):
                            logo_col, text_col = st.columns([1, 6])
                            
                            with logo_col:
                                logo_url = job.get('logo_url')
                                if pd.notna(logo_url) and str(logo_url).startswith("http"):
                                    st.image(logo_url, use_container_width=True)
                                else:
                                    st.markdown("<h1 style='text-align: center;'>🏢</h1>", unsafe_allow_html=True)
                                    
                            with text_col:
                                st.markdown(f"#### [{job['headline']}]({job_url})")
                                st.markdown(f"**{employer_text}** - {kommun_text}")
                                st.write(job['occupation'])
                                st.caption(f"Publicerad: {pub_date} | Sista ansökan: {deadline} | Annons-ID: {actual_id} | Matchningsgrad: {job['match_score']}%")
                                
                                if category == "MATCH":
                                    st.success(f"**{cat_icon}:** {rec.get('reason', 'Överensstämmer med profil.')}")
                                else:
                                    st.warning(f"**{cat_icon}:** {rec.get('reason', 'Utmanande roll.')}")
                                    
                                map_query = f"{employer_text} {kommun_text}".replace(" ", "+")
                                st.markdown(f"[📍 Visa på Google Maps](https://www.google.com/maps/search/?api=1&query={map_query})")
                            
                    if valid_jobs_rendered == 0:
                        st.warning("Matchningsfel: Systemet kunde inte koppla LLM-referenserna mot FAISS-indexet.")
                        
            except Exception as e:
                st.error(f"Renderingsfel. Felkod: {e}")
        else:
            st.warning("Inga statistiskt signifikanta vektor-matchningar funna i valt kluster.")
        
        # --- MINNESSTÄDNING ---
        # Tvingar frigöring av lokala kopior i arbetsminnet efter varje avslutad sökning
        if 'candidates' in locals():
            del candidates
        if 'matches' in locals():
            del matches
        if 'strict_matches' in locals():
            del strict_matches
        
        gc.collect() # Ber operativsystemet att samla in skräp direkt!
        # --------------------------------------

        st.session_state.step = "DONE"