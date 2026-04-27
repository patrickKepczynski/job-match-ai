# 🤖 AI Karriär-Agent: Framtidens Jobbmatchning

Välkommen till AI Career-Agent, en intelligent sökmotor som överbryggar gapet mellan komplexa yrkesprofiler och arbetsmarknadens behov. Genom att använda modern **RAG-teknik** (Retrieval-Augmented Generation) går systemet bortom enkla nyckelord för att istället förstå den semantiska kontexten i en kandidats erfarenhet.

## 🚀 Snabböversikt

* **Intelligent sökning & Keyword Boosting:** Matchar CV:n mot jobbannonser via vektorsökning och ger en automatisk poäng-boost (+5 % per träff) för identifierade hårdkompetenser.
* **Re-ranking:** En **LLM-as-a-Judge** (`gemini-3.1-flash-lite-preview`) granskar de bästa träffarna och ger en personlig motivering till varför jobbet passar just dig.
* **Privacy by Default:** Automatiserad GDPR-tvätt av både annonser och CV:n med hjälp av avancerad Regex-logik och LLM-analys.
* **Geografisk relevans:** Hittar möjligheter baserat på faktiska pendlingsavstånd och närliggande orter via intelligent LLM-utvidgning.
* **Smart Pipeline:** En helt automatiserad ETL-kedja i Microsoft Fabric som håller systemet uppdaterat dygnet runt.

## ⚙️ Teknisk Arkitektur & Prestanda

Systemet bygger på en sofistikerad dataströmsarkitektur (Bronze, Silver & Gold) implementerad i Microsoft Fabric.

* **Inkrementell Vektorisering:** För att hantera över 48 500 annonser effektivt används en "Smart Sync"-logik som identifierar nya annonser och endast beräknar embeddings för dessa, samtidigt som inaktuell data rensas ut.
* **Minnesoptimering:** För att klara Streamlit Clouds RAM-begränsningar används **Parquet med Snappy-komprimering**, vilket reducerar minnesanvändningen för metadata med ca 60 %.
* **Vektormodell:** Systemet använder `multilingual-e5-small` (384 dimensioner) med tvingad normalisering för att säkerställa att sökningen fungerar som en matematiskt korrekt Cosine Similarity.
* **Optimering:** Den inkrementella processen har reducerat nattliga körningar från 3 timmar till ca 15–20 minuter.

## 📊 Utvärdering & Benchmark (LLM-as-a-Judge)

För att säkerställa systemets kvalitet används ett oberoende utvärderingsramverk där en AI-domare bedömer matchningarna i en 1:1-simulering av appens logik.

* **Baslinje (Rå vektorsökning):** 3.2 / 5.0.
* **Slutgiltig Benchmark (Med fullständig app-logik):** **4.8 / 5.0**.

**Reflektion kring resultatet:**
Resultatet på 4.8 visar att kombinationen av vektorsökning, geografisk filtrering och LLM-baserad re-ranking skapar en extremt hög precision. Systemet lyckas inte bara hitta rätt domän, utan matchar även kandidatens senioritet och specifika teknikstack (t.ex. Python/FastAPI eller PLC-programmering) mot relevanta industrier.

## 💡 Reflektion & Framtidsutsikter

I en verklig miljö kan denna modell fungera som en demokratiserande kraft på arbetsmarknaden. Arbetet har dock belyst viktiga utmaningar:

* **Senioritets-gapet:** Vektorsökning prioriterar ibland ordlikhet framför erfarenhetsnivå. Min lösning med en LLM-re-ranker på toppen av sökningen är ett direkt tekniskt svar för att motverka detta.
* **Den digitala klyftan:** Systemet premierar användare som behärskar ett tekniskt tätt branschspråk. AI bör därför ses som en förstärkning av mänskligt omdöme, inte en ersättare.
* **Etisk AI:** Genom att anonymisera data redan vid källan i ETL-pipelinen skyddas individens integritet per definition.

## 🏗️ Data Pipeline & Arkitektur (Fabric ETL)

Projektet använder en **Medallion Architecture** i Microsoft Fabric för att transformera rådata från Platsbanken till en sökbar AI-applikation.

### 📂 Pipeline-steg (se mappen /fabric_etl)

1.  **Bronze Layer (Ingestion):** Hämtar rådata i JSON-format via API och lagrar som råfiler.
2.  **Silver Layer (Transformation):** Tvättar data, hanterar saknade värden och optimerar kolumner med PySpark.
3.  **Gold Layer (AI & Indexing):** * **Embeddings:** Genererar vektorer med `multilingual-e5-small` lokalt i Fabric.
    * **Vektor-sök:** Bygger ett FAISS-index för blixtsnabb likhetssökning.
    * **Export:** Gold-lagret synkroniseras automatiskt till **Azure Blob Storage** (Sweden Central) då filerna överskrider GitHubs storleksgränser.

## ☁️ Molninfrastruktur & Säkerhet

* **Deployment:** Appen körs på Streamlit Cloud.
* **Data Recovery:** Vid uppstart och via en daglig cache-trigger (03:05 UTC) hämtar appen automatiskt de senaste filerna från Azure.
* **Secrets Management:** Nycklar för Gemini AI och Azure Storage hanteras via Streamlit Secrets.

## 🛠️ Installation & Körning

1.  Klona repot.
2.  Installera beroenden: `pip install -r requirements.txt`.
3.  Konfigurera `GEMINI_API_KEY` och `AZURE_STORAGE_CONNECTION_STRING` i Streamlit Secrets.
4.  Kör appen: `streamlit run app.py`.



---- ENGLISH VERSION -------------------------------------------------------------------------------------------



# 🤖 AI Career-Agent: The Future of Job Matching

Welcome to the AI Career-Agent, an intelligent search engine designed to bridge the gap between complex professional profiles and labor market needs. By leveraging modern **RAG** (Retrieval-Augmented Generation) techniques, the system moves beyond simple keyword matching to understand the semantic context of a candidate's experience.

## 🚀 Quick Overview

* **Intelligent Search & Keyword Boosting:** Matches CVs against job postings via vector search and applies an automatic score boost (+5% per match) for identified hard skills.
* **Re-ranking:** An **LLM-as-a-Judge** (`gemini-3.1-flash-lite-preview`) reviews the top candidates and provides a personalized justification for why the job fits you.
* **Privacy by Default:** Automated GDPR cleansing of both job ads and uploaded CVs using advanced Regex logic and LLM analysis.
* **Geographical Intelligence:** Identifies opportunities based on actual commuting distances and nearby locations via intelligent LLM expansion.
* **Smart Pipeline:** A fully automated ETL chain in Microsoft Fabric that keeps the system updated 24/7.

## ⚙️ Technical Architecture & Performance

The system is built on a sophisticated data stream architecture (Bronze, Silver & Gold) implemented within Microsoft Fabric.

* **Incremental Vectorization:** To efficiently handle over 48,500 ads, a "Smart Sync" logic identifies new ads and generates embeddings only for those, while simultaneously removing outdated data.
* **Memory Optimization:** To accommodate Streamlit Cloud's RAM constraints, the system utilizes **Parquet with Snappy compression**, reducing metadata memory usage by approximately 60%.
* **Vector Model:** The system uses `multilingual-e5-small` (384 dimensions) with forced normalization to ensure the search operates as a mathematically correct Cosine Similarity.
* **Optimization:** The incremental process has reduced nightly runs from 3 hours to approximately 15–20 minutes.

## 📊 Evaluation & Benchmark (LLM-as-a-Judge)

To ensure system quality, an independent evaluation framework assesses matches in a 1:1 simulation of the app's logic.

* **Baseline (Raw vector search):** 3.2 / 5.0.
* **Final Benchmark (With full app logic):** **4.8 / 5.0**.

**Reflection on results:**
The 4.8 score demonstrates that combining vector search, geographical filtering, and LLM-based re-ranking creates extremely high precision. The system successfully identifies the correct domain and matches the candidate’s seniority and specific tech stack (e.g., Python/FastAPI or PLC programming) against relevant industries.

## 💡 Reflection & Future Prospects

In a real-world setting, this model can serve as a democratizing force in the labor market. However, the project has highlighted key challenges:

* **The Seniority Gap:** Vector search sometimes prioritizes word similarity over experience level. The implementation of an LLM re-ranker on top of the search is a direct technical response to mitigate this.
* **The Digital Divide:** The system favors users who master technically dense professional language. AI should be seen as an enhancement of human judgment, not a replacement.
* **Ethical AI:** By anonymizing data at the source within the ETL pipeline, individual privacy is protected by design.

## 🏗️ Data Pipeline & Architecture (Fabric ETL)

This project utilizes a **Medallion Architecture** within Microsoft Fabric to transform raw data from Platsbanken into a searchable AI application.

### 📂 Pipeline Stages (refer to /fabric_etl)

1.  **Bronze Layer (Ingestion):** Fetches raw data in JSON format via API and stores them as raw files.
2.  **Silver Layer (Transformation):** Cleans data, handles missing values, and optimizes columns using PySpark.
3.  **Gold Layer (AI & Indexing):**
    * **Embeddings:** Generates vectors using `multilingual-e5-small` locally in Fabric.
    * **Vector Search:** Builds a FAISS index for lightning-fast similarity searches.
    * **Export:** The Gold layer is automatically synchronized to **Azure Blob Storage** (Sweden Central) as the files exceed GitHub's size limits.

## ☁️ Cloud Infrastructure & Security

* **Deployment:** The application is hosted on Streamlit Cloud.
* **Data Recovery:** Upon startup and via a daily cache trigger (03:05 UTC), the app automatically fetches the latest data files from Azure.
* **Secrets Management:** Keys for Gemini AI and Azure Storage are managed via Streamlit Secrets.

## 🛠️ Installation & Usage

1.  Clone the repository.
2.  Install dependencies: `pip install -r requirements.txt`.
3.  Configure `GEMINI_API_KEY` and `AZURE_STORAGE_CONNECTION_STRING` in Streamlit Secrets.
4.  Run the app: `streamlit run app.py`.


