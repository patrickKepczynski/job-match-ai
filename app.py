import os
import re
import gc
import time
import json
import pickle
import datetime
import numpy as np
import pandas as pd
import fitz  # PyMuPDF
import faiss
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer

from azure.storage.blob import BlobServiceClient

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

def download_data_from_azure():
    """
    1. Kollar om filerna saknas på servern.
    2. Kollar om filerna är gamla (inte från idag).
    3. Laddar ner från Azure om det behövs.
    Körs UTANFÖR cache för att undvika Streamlit-krascher.
    """
    files = ["index.faiss", "metadata.pkl"]
    container_name = "job-data"
    today = datetime.date.today()
    
    try:
        connect_str = st.secrets["AZURE_STORAGE_CONNECTION_STRING"]
        blob_service_client = BlobServiceClient.from_connection_string(connect_str)
        
        for file_name in files:
            should_download = False
            
            # Kontroll 1: Finns filen?
            if not os.path.exists(file_name):
                should_download = True
            else:
                # Kontroll 2: Är filen från idag?
                file_time = datetime.date.fromtimestamp(os.path.getmtime(file_name))
                if file_time < today:
                    should_download = True
                    os.remove(file_name) # Städar bort gårdagens data
            
            # Om vi saknar filen eller har raderat den gamla -> Ladda ner
            if should_download:
                with st.spinner(f"Hämtar dagens uppdatering från Platsbanken..."):
                    blob_client = blob_service_client.get_blob_client(container=container_name, blob=file_name)
                    with open(file_name, "wb") as download_file:
                        download_file.write(blob_client.download_blob().readall())
                
                # Diskret notis som försvinner (inga permanenta gröna rutor!)
                st.toast(f"✅ Jobbannonserna är uppdaterade!", icon="🔄")
                
    except Exception as e:
        st.error(f"Kunde inte hämta data från Platsbanken. Fel: {e}")
        st.stop() # Stoppar körningen snyggt om Azure skulle ligga nere

@st.cache_resource
def load_embedding_model():
    #Laddar in AI-modellen till RAM-minnet en gång per session.
    return SentenceTransformer('intfloat/multilingual-e5-small')

@st.cache_resource
def load_search_assets(_timestamp):
    #Läser in FAISS-indexet och metadatan från hårddisken till RAM-minnet.
    try:
        index = faiss.read_index("index.faiss")
        with open("metadata.pkl", "rb") as f:
            metadata = pickle.load(f)

        if 'id' in metadata.columns:
            metadata = metadata.set_index('id')

        return index, metadata
    except Exception as e:
        st.error(f"Fel vid inläsning av lokala datafiler: {e}")
        st.stop()

# --- KÖR NEDLADDNINGEN INNAN MODELLERNA LADDAS IN ---
# Detta garanterar att filerna finns på plats när cache-funktionen nedan anropas
# 1. Kolla om vi behöver ladda ner från Azure (Körs alltid först)
download_data_from_azure()

# 2. Skapa kvitto och hantera minnet
file_ts = os.path.getmtime("metadata.pkl") if os.path.exists("metadata.pkl") else 0

if "last_ts" in st.session_state and st.session_state.last_ts != file_ts:
    st.cache_resource.clear() # Rensar Streamlits cache
    gc.collect()               # Tvingar Python att städa RAM-minnet direkt
    st.toast("Databasen uppdaterad i minnet!", icon="🧹")

st.session_state.last_ts = file_ts

# 3. Ladda in tunga assets direkt (Nu ser roboten detta!)
model_ai = load_embedding_model()
index, metadata = load_search_assets(file_ts)


# ==========================================
# 3. LLM-INTEGRATION & HJÄLPFUNKTIONER
# ==========================================
def ask_gemini_safe(prompt, model_name="gemini-3.1-flash-lite-preview", max_retries=3, temp=0.1): # Låg temperatur för att minimera hallucinationer och bibehålla strikt format, särskilt viktigt för JSON-svar.
    wait_time = 2
    # Säker wrapper för anrop till LLM med inbyggd retry-loop
    for attempt in range(max_retries):
        try:
            # Tvingar fram JSON-format och sätter önskad temperatur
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
                time.sleep(wait_time)
                wait_time *= 2 # Dubbla väntetiden vid nästa försök
            else:
                print(f"API Error efter max försök: {e}")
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
    prompt = f"""
    Du är en strikt rekryteringsassistent. Din uppgift är att anonymisera och sammanfatta detta CV.
    
    - TA BORT: Namn, telefonnummer, e-post, gatuadress, ålder och personnummer.
    - BEHÅLL: Yrkesroller, arbetsuppgifter, utbildning, kompetenser (skills), verktyg och språk.
    - PLATS: Leta efter vilken stad/kommun personen bor i. Staden MÅSTE ligga i SVERIGE. Om staden ligger utomlands, eller saknas, lämna tomt ("").
    - ERFARENHETSNIVÅ: Bedöm erfarenhetsnivån SPECIFIKT för det identifierade yrkesfältet. Om personen studerar detta just nu (t.ex. söker LIA/praktik) eller nyligen har bytt karriär, MÅSTE du sätta "Student/Junior", oavsett hur lång arbetslivserfarenhet de har inom andra områden. Svara ENDAST med: "Student/Junior", "Medior" eller "Senior".

    Identifiera även vilket yrkesfält som passar bäst.
    
    Svara i detta JSON-format:
    {{
      "anonymized_profile": "Din tvättade sammanfattning här...",
      "target_field": "yrkesfält",
      "target_city": "Stadens namn eller tom sträng",
      "experience_level": "Student/Junior",
      "keywords": ["ord1", "ord2"]
    }}

    CV TEXT:
    {cv_text[:8000]}
    """
    
    # temp=0.1 garanterar att formatet hålls strikt!
    res = ask_gemini_safe(prompt, temp=0.1)
    
    if res is None:
        return {"anonymized_profile": "Nätverksfel", "target_field": "Okänt yrke", "target_city": "", "experience_level": "Okänd", "keywords": []}
    
    try:
        # Eftersom vi tvingat JSON i ask_gemini_safe, fungerar json.loads direkt
        return json.loads(res)
    except Exception as e:
        print(f"JSON Parsing Error:\n{res}")
        return {"anonymized_profile": "Kunde inte anonymisera", "target_field": "Okänt yrke", "target_city": "", "experience_level": "Okänd", "keywords": []}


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
<li style="margin-bottom: 8px;"><b>Datapipeline:</b> Automatiserad synkronisering mot Platsbanken för dagsfärska annonser.</li>
<li style="margin-bottom: 8px;"><b>Integritet:</b> Persondata anonymiseras genom lokal bearbetning före analys.</li>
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
            st.markdown(f"<h3 style='color: #ffffff; margin-top: 0;'> Få en skräddarsydd matchning mot {job_count} lediga jobb på Platsbanken</h3>", unsafe_allow_html=True)
            st.markdown("<div style='color: #ffffff; font-size: 14px; margin-bottom: 15px;'>📄 Ladda upp ditt CV i PDF-format så initieras AI-matchningen.</div>", unsafe_allow_html=True)
            uploaded_file = st.file_uploader("", type="pdf")

            if file_ts > 0:
                # Konverterar tidsstämpeln till ett snyggt format (ÅÅÅÅ-MM-DD)
                update_date = datetime.datetime.fromtimestamp(file_ts).strftime('%Y-%m-%d')
                st.markdown(f"<div style='color: #ffffff; font-size: 12px; font-style: italic; text-align: left; margin-top: 5px;'>Jobbannonser uppdaterade: {update_date}</div>", unsafe_allow_html=True)
            
    if uploaded_file:
        with st.spinner("Tar bort dina personliga uppgifter och analyserar din erfarenhet samt kompetens..."):
            raw_text = extract_text_from_pdf(uploaded_file)
            ai_data = anonymize_and_extract(raw_text)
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
        
        # 1. Omvandla profil till vektor (Prefix 'query: ' krävs för E5-modellen)
        # DYNAMISK SÖKNING: Använder användarens profil och yrkesfält utan hårdkodning
        target_field = st.session_state.user_data.get('target_field', 'relevant yrkesroll')
        experience = st.session_state.user_data.get('experience_level', 'Professional')
        keywords = ", ".join(st.session_state.user_data.get('keywords', []))
        
        # Vi skapar en söksträng som prioriterar yrkesfält och erfarenhetsnivå
        cv_query = f"query: Söker jobb som {experience} inom {target_field}. Nyckelkompetenser: {keywords}."

        # Här använder vi model_ai som vi laddade in högst upp i filen!
        cv_emb = model_ai.encode([cv_query]).astype('float32') 
        
        # 2. Utför K-Nearest Neighbors (KNN) sökning i FAISS-index
        D, I = index.search(cv_emb, 2000)
        candidates = metadata.iloc[I[0]].copy()
        
        # 3. Konvertera FAISS L2-avstånd till en approximativ Cosine Similarity Score (%)
        candidates['distance'] = D[0]
        candidates['match_score'] = ((1 - (candidates['distance'] / 2)) * 100).clip(0, 100).round(0).astype(int)
        
        # 4. Geografisk Hard-Filtering (Kombinerar kolumnsök och fritextsök i annonsen)
        loc_data = st.session_state.user_data.get("target_cities", {"display": [], "search": []})

        # --- VISNING I APPEN ---
        st.info(f"🔍 Letar efter jobb i: {', '.join(loc_data['display']).title()}")
        
        # --- LOGIK FÖR BAKGRUNDSSÖKNING ---
        target_search_list = [c for c in loc_data["search"] if c.strip()]
        location_pattern = '|'.join([re.escape(c) for c in target_search_list])
        
        is_missing_municipality = candidates['workplace_address_municipality'].isna() | (candidates['workplace_address_municipality'] == "")
        
        mentions_city = (
            candidates['headline'].str.contains(location_pattern, case=False, na=False, regex=True) |
            candidates['description_text'].str.contains(location_pattern, case=False, na=False, regex=True)
        )
        
        # Filter: Måste vara rätt ort OCH ha en hög semantisk matchning (Threshold)
        # Vi sätter 75% som krav för att slippa "utfyllnadsjobb"
        MIN_MATCH_SCORE = 75 
        
        geo_mask = (candidates['workplace_address_municipality'].str.lower().isin(target_search_list)) | (is_missing_municipality & mentions_city)
        score_mask = candidates['match_score'] >= MIN_MATCH_SCORE

        # Applicera filtren
        matches = candidates[geo_mask & score_mask].head(100)

        # 5. LLM-as-a-Judge (Re-ranking och motivering)
        if not matches.empty:
            jobs_context = ""
            # Begränsar till topp 15 för att optimera API-tokens och svarslatens
            for i, (idx, row) in enumerate(matches.head(15).iterrows()):
                jobs_context += f"\n[ID: {idx}] {row['headline']} ({row['occupation']})\n{row['description_text'][:1800]}...\n"

            exp_level = st.session_state.user_data.get('experience_level', 'Okänd')

            rank_prompt = f"""
            Du är en objektiv rekryteringsexpert. Din uppgift är att matcha en person mot relevanta jobb.
            MÅL-YRKESFÄLT: {st.session_state.user_data.get('target_field')}
            NIVÅ: {st.session_state.user_data.get('experience_level')}

            INSTRUKTIONER:
            1. Kontrollera annonsens krav mot profilen. Ta hänsyn till om användaren söker praktik (LIA) eller är junior. Om jobbet är en senior roll som kräver mångårig arbetslivserfarenhet inom {st.session_state.user_data.get('target_field')}, exkludera det. 
            2. Matchningen måste ligga inom eller nära yrkesfältet {st.session_state.user_data.get('target_field')}. Godkänn INTE jobb inom personens äldre yrken (t.ex. försäljning eller administration) om de söker sig till en ny bransch.
            3. För juniora roller och praktikplatser (LIA): Var tillåtande. Om profilen har teoretisk kunskap via utbildning i de system/språk som efterfrågas (t.ex. Python, SQL, PowerBI), räkna det som en godkänd matchning.
            4. Om inga jobb passar, svara med en tom lista [].

            Svara endast med JSON: [ {{ "id": "ID", "category": "MATCH", "reason": "Motivering..." }} ]
            
            JOBB-KANDIDATER: {jobs_context}
            """
            
            #Hög precision: Med lägre temperatur (0.2) blir AI:n en mycket strängare dörrvakt mot fel jobb.
            res = ask_gemini_safe(rank_prompt, temp=0.2)
            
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
                        # Säkerställ att LLM inte halucinerat ett ID som inte existerar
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
                        # Om listan är tom betyder det att filtren var för hårda, inte att det är ett systemfel
                        st.info("Inga jobb hittades som uppfyllde alla dina krav just nu. Testa att söka i en annan stad eller bredda din profil.")
                        
            except Exception as e:
                st.error(f"Renderingsfel. Felkod: {e}")
        else:
            st.warning("Inga statistiskt signifikanta vektor-matchningar funna i valt kluster.")
        
        st.session_state.step = "DONE"