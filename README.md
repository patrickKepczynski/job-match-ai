🤖 AI Karriär-Agent: Framtidens Jobbmatchning

Välkommen till AI Career-Agent, en intelligent sökmotor som överbryggar gapet mellan komplexa yrkesprofiler och arbetsmarknadens behov. Genom att använda modern RAG-teknik (Retrieval-Augmented Generation) går systemet bortom enkla nyckelord för att istället förstå den semantiska kontexten i en kandidats erfarenhet.



🚀 Snabböversikt

Intelligent sökning: Matchar CV:n mot jobbannonser via vektorsökning och AI-baserad re-ranking.

Privacy by Default: Automatiserad GDPR-tvätt av både annonser och CV:n med hjälp av avancerad Regex-logik och LLM-analys.

Geografisk relevans: Hittar möjligheter baserat på faktiska pendlingsavstånd och närliggande orter via LLM-utvidgning.

Smart Pipeline: En helt automatiserad ETL-kedja i Microsoft Fabric som håller systemet uppdaterat dygnet runt.



⚙️ Teknisk Arkitektur & Prestanda

Systemet bygger på en sofistikerad dataströmsarkitektur (Bronze, Silver & Gold) implementerad i Microsoft Fabric.

Inkrementell Vektorisering: För att hantera över 48 500 annonser effektivt används en "Smart Sync"-logik som identifierar nya annonser och endast beräknar embeddings för dessa, samtidigt som inaktuell data rensas ut.

Optimering: Den initiala körningen för att bygga upp systemets vektorminne tog ca 3 timmar. Tack vare den inkrementella processen körs nu hela nattens ETL-kedja på ca 15–20 minuter.

Vektormodell: Systemet använder multilingual-e5-small (384 dimensioner) för att skapa kompakta och snabba embeddings som är optimerade för prestanda i resursbegränsade miljöer.



📊 Utvärdering & Benchmark (LLM-as-a-Judge)

För att säkerställa systemets kvalitet har ett oberoende utvärderingsramverk byggts där en AI-domare bedömer matchningarna i en 1:1-simulering av appens logik.

Baslinje (Rå vektorsökning): 3.2 / 5.0.

Slutgiltig Benchmark (Med fullständig app-logik): 4.2 / 5.0.

Reflektion kring resultatet:
Efter att ha kört ett par tester kan jag konstatera att resultatet pendlar mellan 4.0 till 4.5, vilket är ett mycket starkt resultat för en prototyp. Underlaget vid utvärdering bestod av fiktiva men detaljerade profiler, och appen genererar i regel tillräckligt många resultat för en lyckad matchning förutsatt att CV-texten är utförlig.



💡 Reflektion & Framtidsutsikter

I en verklig miljö kan denna modell fungera som en demokratiserande kraft på arbetsmarknaden. Arbetet har dock belyst viktiga utmaningar som kräver ett kritiskt förhållningssätt:

Senioritets-gapet: Vektorsökning prioriterar ibland ordlikhet framför erfarenhetsnivå (t.ex. sommarjobb för seniorer). Min lösning med en LLM-re-ranker på toppen av sökningen är ett direkt tekniskt svar för att motverka detta.

Den digitala klyftan: Systemet premierar användare som behärskar ett tekniskt tätt branschspråk. Detta riskerar att förstärka klyftor för de som har svårare att formulera sin kompetens skriftligt.

Etisk AI: Genom att anonymisera data redan vid källan i ETL-pipelinen skyddas individens integritet per definition, vilket är en förutsättning för professionell användning.



🏗️ Data Pipeline & Arkitektur (Fabric ETL)

Projektet använder en Medallion Architecture i Microsoft Fabric för att transformera rådata från Platsbanken till en sökbar AI-applikation.

Eftersom projektet hanterar stora datamängder (ca 48 000 annonser) har en hybridlösning implementerats där kod bor på GitHub och tung data lagras i Azure.



📂 Pipeline-steg (se mappen /fabric_etl)

Bronze Layer (Ingestion): Hämtar rådata i JSON-format via API och lagrar som råfiler i Lakehouse.

Silver Layer (Transformation): Tvättar data, hanterar saknade värden och optimerar kolumner med PySpark för att förbereda för AI-analys.

Gold Layer (AI & Indexing): * Embeddings: Genererar vektorer med multilingual-e5-small (lokal modell i Fabric) för att hantera svensk text effektivt.

Vektor-sök: Bygger ett FAISS-index för blixtsnabb likhetssökning.

Export: Då metadata-filen (ca 145 MB) överskrider GitHubs gränser på 25 MB, synkroniseras Gold-lagret automatiskt till Azure Blob Storage (Sweden Central) istället för GitHub.



☁️ Molninfrastruktur & Säkerhet

Deployment: Appen körs på Streamlit Cloud och är kopplad till detta privata repository.

Secrets Management: Känsliga nycklar för Gemini AI och Azure Storage hanteras via Streamlit Secrets och lagras aldrig i klartext i koden.

Säkerhet: Miljöspecifika filer som .venv och lokala konfigurationer exkluderas via en strikt .gitignore.



🛠️ Installation & Körning

Klona repot.

Installera beroenden: pip install -r requirements.txt.

Konfigurera GEMINI_API_KEY i Streamlit Secrets.

Kör appen: streamlit run app.py.



---- ENGLISH VERSION -------------------------------------------------------------------------------------------



🤖 AI Career-Agent: The Future of Job Matching

Welcome to the AI Career-Agent, an intelligent search engine designed to bridge the gap between complex professional profiles and labor market needs. By leveraging modern RAG (Retrieval-Augmented Generation) techniques, the system moves beyond simple keyword matching to understand the semantic context of a candidate's experience.


🚀 Quick Overview

Intelligent Search: Matches CVs against job postings via vector search and AI-driven re-ranking.

Privacy by Default: Automated GDPR cleansing of both job ads and uploaded CVs using advanced Regex logic and LLM analysis.

Geographical Intelligence: Identifies opportunities based on actual commuting distances and nearby locations via LLM expansion.

Smart Pipeline: A fully automated ETL chain in Microsoft Fabric that keeps the system updated 24/7.


⚙️ Technical Architecture & Performance

The system is built on a sophisticated data stream architecture (Bronze, Silver & Gold) implemented within Microsoft Fabric.

Incremental Vectorization: To efficiently handle over 48,500 ads, a "Smart Sync" logic was implemented to identify new ads and generate embeddings only for those, while simultaneously removing outdated data.

Optimization: The initial run to build the system's vector memory took approximately 3 hours. Thanks to the incremental process, the nightly ETL chain now completes in about 15–20 minutes.

Vector Model: The system utilizes multilingual-e5-small (384 dimensions) to create compact and fast embeddings optimized for performance in resource-constrained environments.



📊 Evaluation & Benchmark (LLM-as-a-Judge)

To ensure system quality, an independent evaluation framework was developed where an AI judge assesses matches in a 1:1 simulation of the app's logic.

Baseline (Raw vector search): 3.2 / 5.0.

Final Benchmark (With full app logic): 4.2 / 5.0.

Reflection on results:
After conducting several tests, the results consistently range between 4.0 and 4.5, which is a very strong outcome for a prototype. The evaluation utilized fictional but detailed profiles, and the app generally generates enough results for a successful match, provided the CV text is comprehensive.



💡 Reflection & Future Prospects

In a real-world setting, this model can serve as a democratizing force in the labor market. However, the project has highlighted key challenges that require a critical approach:

The Seniority Gap: Vector search sometimes prioritizes word similarity over experience level (e.g., suggesting summer jobs to senior experts). The implementation of an LLM re-ranker on top of the search is a direct technical response to mitigate this.

The Digital Divide: The system favors users who master a technically dense professional language. This risks widening the gap for those who find it harder to articulate their skills in writing.

Ethical AI: By anonymizing data at the source within the ETL pipeline, individual privacy is protected by design, which is a prerequisite for professional use.



🏗️ Data Pipeline & Architecture (Fabric ETL)

This project utilizes a Medallion Architecture within Microsoft Fabric to transform raw data from the Swedish Public Employment Service (Platsbanken) into a searchable AI-driven application.

To handle the large dataset (approx. 48,000 job ads), a hybrid infrastructure was implemented: the code resides on GitHub, while heavy data assets are stored in Azure.



📂 Pipeline Stages (refer to /fabric_etl directory)

Bronze Layer (Ingestion): Raw data is fetched in JSON format via API and stored as raw files in the Lakehouse.

Silver Layer (Transformation): Data is cleaned, missing values are handled, and columns are optimized using PySpark to prepare for AI analysis.

Gold Layer (AI & Indexing): * Embeddings: Vector generation is performed using multilingual-e5-small (a local open-source model in Fabric) to process Swedish text efficiently.

Vector Search: A FAISS index is built for lightning-fast similarity searches.

Export: Since the metadata file (approx. 145 MB) exceeds GitHub's 25 MB limit, the Gold layer is automatically synchronized to Azure Blob Storage (Sweden Central) rather than GitHub.



☁️ Cloud Infrastructure & Security

Deployment: The application is hosted on Streamlit Cloud and connected to this private repository.

Secrets Management: Sensitive keys for Gemini AI and Azure Storage are managed via Streamlit Secrets and are never stored in plaintext within the code.

Security: Environment-specific files such as .venv and local configurations are excluded via a strict .gitignore.


🛠️ Installation & Usage

Clone the repository.

Install dependencies: pip install -r requirements.txt.

Configure GEMINI_API_KEY in Streamlit Secrets.

Run the app: streamlit run app.py.
