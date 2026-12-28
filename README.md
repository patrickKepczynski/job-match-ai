# AI Career-Agent

**End-to-end semantic job matching with Microsoft Fabric, multilingual embeddings, FAISS and Gemini.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-Data%20%26%20AI-3776AB)](https://www.python.org/)
[![Microsoft Fabric](https://img.shields.io/badge/Microsoft%20Fabric-Medallion%20Architecture-117865)](https://learn.microsoft.com/fabric/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B)](https://streamlit.io/)

> [!IMPORTANT]
> **Deployment status — privacy-first demo build prepared; original cloud pipeline offline.** The original Microsoft Fabric trial and Azure Storage account have expired, so the original scheduled pipeline is no longer active. This repository now contains a self-contained, privacy-transformed demonstration dataset and local FAISS assets configured for free deployment on Streamlit Community Cloud. The intended public URL is [hitta-jobb.streamlit.app](https://hitta-jobb.streamlit.app); the owner must deploy and verify that URL before describing it as live. The demo does not require Fabric or Azure at runtime.

**English** · [Svenska](#svenska)

## Overview

AI Career-Agent helps job seekers discover relevant vacancies based on the meaning of their professional experience, not only exact keyword matches. The original project combines a cloud-based data engineering pipeline with semantic retrieval, geographical filtering, skill-based scoring and LLM-generated recommendations.

The repository now contains two clearly separated things:

| | Original implementation (historical, not currently running) | Current portfolio demonstration |
| --- | --- | --- |
| Data pipeline | Microsoft Fabric Medallion architecture (Bronze → Silver → Gold) ingesting Platsbanken / JobStream | Local `scripts/build_demo_data.py` transformation of the archived historical snapshot |
| Dataset scale | **48,500+** advertisements in documented runs (48,533 in Bronze; a separate Gold run recorded 50,011) | **2,400** privacy-transformed demonstration records derived from the 47,873-row snapshot dated 2026-04-27 |
| Data content | Full advertisement text after partial regex scrubbing | Only validated occupation taxonomy, municipality, historical date context and controlled-vocabulary skills; descriptions reconstructed from templates; fictional employers and demo IDs |
| Embeddings | `intfloat/multilingual-e5-small`, 384 dimensions, generated in Fabric | Same model and E5 conventions, generated locally with CPU inference for the demo dataset |
| Retrieval | FAISS `IndexFlatIP` stored in Azure Blob Storage | Bundled local FAISS `IndexFlatIP` in `demo_data/` |
| Application | Streamlit Cloud + Azure download | Streamlit Cloud demo mode with local assets; prominent fictional PDF CVs plus public PDF upload |
| Gemini | Required for profile extraction, commute estimate and re-ranking; archived notebook uses `gemini-3.1-flash-lite-preview` | **Disabled by default in the public demo** (`ENABLE_GEMINI=false`), even if an older API key remains in host secrets; integration preserved for a future explicitly enabled deployment with model `gemini-3.1-flash-lite` and user consent |
| Evaluation | **4.8 / 5.0** LLM-judge mean across five fictional profiles; earlier baseline reported as 3.2 / 5.0 | Original benchmark preserved as historical evidence; **not** re-run or claimed for the transformed demo dataset or replacement model |

## Features

- **Semantic CV matching:** extract professional experience, target roles, technical skills and related job titles from a PDF CV, or test immediately with one of three fictional PDFs.
- **Hybrid retrieval:** retrieve up to 4,000 nearest advertisements, apply geographical and occupational filters, and boost the match score by five percentage points per detected keyword occurrence, capped at 100.
- **Geographical expansion:** in the initial public demo, a small curated local commuter list supports major cities. If a future deployment explicitly enables Gemini (`ENABLE_GEMINI=true`) and the user approves external processing, Gemini can instead propose municipalities and neighbourhoods within an estimated 60-minute commuting area. Neither is a measured travel-time calculation.
- **LLM-assisted ranking:** when Gemini is explicitly enabled, configured and approved, it reviews up to 30 candidates and returns up to 15 recommended demonstrations, distinguishing core matches from stretch opportunities and explaining the reasons for selection. The initial public demo keeps external AI disabled and shows local results without fabricated judge scores or explanations.
- **Privacy-conscious CV processing:** PDF text is extracted locally in memory on the hosting server (not in the visitor's browser), masked with regex patterns, and reduced to a bounded controlled-vocabulary digest. Uploaded CVs are not written to disk, logged by the app, or placed in shared caches. In the initial public demo no CV content is sent to Gemini. The integration remains available for a future explicitly enabled deployment, where only the structured digest – not raw CV text – can be sent after explicit consent.
- **Data minimisation:** the original Fabric pipeline dropped selected contact fields and masked selected patterns in advertisement text; the audit found that this was incomplete. The publishable demo avoids reusing unrestricted original advertisement text at all.
- **Incremental embedding generation (original pipeline):** the historical Gold notebook reused stored vectors for existing advertisement IDs, embedded new IDs, removed expired IDs, and built the FAISS index and aligned Parquet metadata.
- **Cloud delivery (historical):** the original pipeline published the FAISS index and compressed Parquet metadata to Azure Blob Storage. The current demo includes small local assets instead.

## Architecture

### Original Microsoft Fabric implementation — historical

The production-style data pipeline was developed in Microsoft Fabric; the frontend was hosted on Streamlit Cloud with Azure-hosted search assets. It is preserved here as engineering documentation and is not operational in the current demo.

```mermaid
flowchart TD
    J["Platsbanken / JobStream API<br/>Active advertisements"] --> B

    subgraph F["Microsoft Fabric · batch ETL (historical)"]
        B["Bronze · snapshot ingestion<br/>Regex masking and Delta table"]
        B --> S["Silver · PySpark transformations<br/>Flatten JSON, clean fields, Delta table"]
        S --> G["Gold · incremental embedding generation<br/>multilingual-e5-small"]
        M["Embedding master · Parquet"] -->|Reuse existing vectors| G
        G -->|Update master by ad ID| M
        G --> I["FAISS IndexFlatIP<br/>index.faiss"]
        G --> P["Row-aligned metadata<br/>metadata.parquet · Snappy"]
    end

    I --> A["Azure Blob Storage · job-data"]
    P --> A

    subgraph APP["Streamlit · interactive retrieval"]
        L["Local FAISS index + metadata"]
        U["PDF CV upload"] --> X["Extract text · PyMuPDF"]
        X --> Q["Local regex masking → Gemini · profile extraction"]
        Q --> E["E5 query embedding"]
        E --> R["FAISS retrieval"]
        L --> R
        Q --> C["Gemini · estimated commuting area"]
        C --> T["Geographical / occupational filters<br/>Keyword boosting"]
        R --> T
        T --> K["Top 30 candidate ads"]
        K --> N["Gemini · re-ranking and explanations"]
        Q --> N
        N --> O["Up to 15 recommended jobs<br/>Core match / stretch"]
    end

    A --> L
```

| Layer | Original implementation |
| --- | --- |
| [Bronze](fabric_etl/1_Bronze_layer.ipynb) | Fetches the JobStream snapshot; drops selected fields including `application_contacts`; masks selected patterns in advertisement description text; serializes nested JSON and overwrites `bronze_ads` in Delta Lake. |
| [Silver](fabric_etl/2_Silver_layer.ipynb) | Uses PySpark to infer nested schemas, flatten structures, clean skill arrays, drop employer contact fields and precise workplace address fields, and standardize fields before writing `silver_ads`. |
| [Gold](fabric_etl/3_Gold_layer.ipynb) | Deduplicates by advertisement ID, reuses existing vectors, generates new normalized embeddings in batches, removes expired IDs, builds the FAISS index and exports aligned Parquet metadata to Azure. |

![Microsoft Fabric ETL pipeline showing Bronze, Silver and Gold notebook orchestration and historical runs](docs/screenshots/Pipeline.png)

*Original Microsoft Fabric pipeline and run history, captured before the trial expired. The screenshot documents the implemented notebook orchestration rather than a currently running deployment.*

### Current portfolio demonstration architecture

```mermaid
flowchart TD
    O["Local historical metadata.parquet<br/>never published or committed"] -->|"taxonomy + controlled skills only"| D["demo_data/metadata.parquet<br/>2,400 reconstructed records"]
    D --> E["multilingual-e5-small · local CPU"] --> I["demo_data/index.faiss"]
    U["Uploaded PDF CV or fictional PDF"] --> X["Local PDF validation + extraction"]
    X --> P["Local regex masking + controlled digest"]
    P -->|"future opt-in: ENABLE_GEMINI + explicit consent"| G["Gemini · profile / commute / re-ranking"]
    P -->|"public demo default: disabled, no consent, no key or API failure"| L["Local profile + local commuter list"]
    I --> S["FAISS retrieval · geography · occupation filter · keyword boost"]
    G --> S
    L --> S
    S --> R["Streamlit results: Gemini-ranked or clearly labelled local results"]
    R --> W["demo_data/fictional_cvs/<br/>3 fictional PDF profiles"]
    W --> X
```

Public deployment uses `DEMO_MODE=true` by default and loads `demo_data/metadata.parquet` and `demo_data/index.faiss`. **Gemini is disabled by default** (`ENABLE_GEMINI=false`) in the initial public deployment, even if an older `GEMINI_API_KEY` remains in Streamlit Cloud secrets. The original Azure download path remains available for separately configured deployments by setting `DEMO_MODE=false` and providing Azure credentials and compatible files; it is not required for the portfolio demo.

### Privacy-transformed demonstration dataset

The original local files `metadata.parquet` (72,541,053 bytes) and `index.faiss` (73,532,973 bytes) contain 47,873 advertisements. A local audit found that original PII scrubbing reduced exposure but left residual personal names and some telephone numbers, so the original data files are not published or used in the public demo.

`scripts/build_demo_data.py` builds the demo dataset deterministically from the local original snapshot:

- **Excludes** private-household and otherwise unsuitable records (for example personal-assistant and private-employer wording) and rows missing required taxonomy fields.
- **Retains only** validated non-personal taxonomy fields (`occupation`, `occupation_group`, `occupation_field`, `workplace_address_municipality`) and the historical snapshot date.
- **Samples** 2,400 records covering all 21 occupation fields, all 290 municipalities and 1,523 distinct occupation titles.
- **Extracts skills locally** using a controlled vocabulary of 109 canonical skills and bounds the result; no unrestricted original text is retained.
- **Reconstructs descriptions** from field-specific Swedish occupational templates plus validated skills and municipality. Original headlines, descriptions, employer names, advertisement IDs, URLs and logos are not copied. Employers become fictional identifiers such as `Demoarbetsgivare 0001`, IDs become `demo-000001`, URLs/logo fields are empty, and deadlines are blank.
- **Regenerates embeddings locally** with `intfloat/multilingual-e5-small` using the same `passage:` / `query:` conventions, normalized vectors and FAISS `IndexFlatIP`, producing row-aligned `demo_data/index.faiss` and `demo_data/metadata.parquet`.
- **Creates three fictional PDF CVs** under `demo_data/fictional_cvs/` for immediate testing (Data / BI / IT, Logistics / Technical Operations, Sales / Administration). They are fictional and clearly marked as such.

The resulting dataset is a **transformed demonstration dataset**, not an unchanged historical dataset, not a current job market snapshot, and not the original full-scale dataset. It contains no original free-text descriptions and is documented as derived from the historical Platsbanken snapshot. The build and verification scripts are included for reproducibility. Rebuilding requires the original local `metadata.parquet`, which is not part of the repository and must never be uploaded or committed.

### Retrieval and engineering decisions preserved

- **Embedding model:** normalized, 384-dimensional E5 vectors with the recommended `passage:` and `query:` prefixes. Inner product on unit vectors is equivalent to cosine similarity.
- **Storage:** compact FAISS index plus Snappy-compressed Parquet metadata.
- **Scoring:** the displayed match percentage is a heuristic derived from cosine similarity and keyword occurrences, capped at 100. It is not a calibrated probability of being hired.
- **Geography:** Gemini provides an estimated commuting list only when consented; otherwise a small curated local commuter list supports common cities. Neither is a routing calculation.
- **Memory and sessions:** Streamlit resource caching is used only for the shared embedding model and shared non-personal search assets. CV content remains in per-session state and is not cached across users.
- **Graceful degradation:** missing Gemini credentials, API failures and quota exhaustion do not prevent startup or local semantic search. Local results never show invented explanations or judge scores.

## Application screenshots

These original screenshots document the earlier deployed application and development state. They are historical evidence; the restored demo keeps the visual identity and Swedish interface while clearly labelling demonstration data.

### Previously deployed application — CV upload

![AI Career-Agent Streamlit CV upload page showing 49,005 job advertisements](docs/screenshots/cv-upload.webp)

*23 April 2026 — previously hosted Streamlit application, showing 49,005 active job advertisements in its original data snapshot. The restored demo shows 2,400 transformed demonstration records and a clear demo notice instead.*

### Early prototype — semantic job matching

![AI Career-Agent recommendations showing job titles, heuristic match scores and Gemini-generated explanations](docs/screenshots/job-matches.webp)

*20 April 2026 — local development version, showing semantic job retrieval, match-score percentages, AI-generated explanations and links to job advertisements. The interface and result count are from an earlier version of the application; the final source uses the ranking limits described above.*

## Evaluation — LLM-as-a-Judge

The [evaluation notebook](evaluation.ipynb) contains the validation profiles, judging rubric, experiment loop and recorded results. The experiment uses five fictional candidate profiles in different occupations and Swedish cities. For each profile, a simulated retrieval pipeline produces a shortlist; Gemini selects three recommendations and then rates the list on a 1–5 relevance scale.

| Test profile | City | Recorded rating |
| --- | --- | ---: |
| Python / junior data engineering | Stockholm | 5 / 5 |
| Experienced nurse / leadership | Gothenburg | 5 / 5 |
| Senior B2B SaaS sales | Malmö | 4 / 5 |
| Industrial electrician / automation | Västerås | 5 / 5 |
| Digital marketing / e-commerce | Uppsala | 5 / 5 |
| **Mean** | **5 profiles** | **4.8 / 5.0** |

The earlier project documentation reported **3.2 / 5.0** for raw vector search. The recorded later experiment achieved **4.8 / 5.0** (+1.6 rating points relative to that reported baseline).

**Attribution and limitations:** These results belong to the **original evaluation configuration, original full-scale dataset and archived `gemini-3.1-flash-lite-preview` model**. They have **not** been reproduced on the transformed demonstration dataset or on the replacement Gemini model. The original baseline run is not preserved in the current repository, and the same Gemini model was used for recommendation generation and judgement. The benchmark uses five fictional profiles, not human-labelled ground truth, and does not reproduce every production-app step (such as occupational filtering and keyword boosting). No claim of measured precision, statistical significance or production-level accuracy is made. The original notebook is preserved unchanged.

## Technical stack

| Area | Technologies |
| --- | --- |
| Data engineering (historical) | Microsoft Fabric, PySpark, Spark SQL, Delta Lake, pandas |
| Data engineering (current demo) | Python, pandas, PyArrow, deterministic controlled-vocabulary templates |
| ML / retrieval | SentenceTransformers, `multilingual-e5-small`, FAISS, NumPy, CPU PyTorch |
| Generative AI | Google Gemini via `google-genai`; configurable model, default `gemini-3.1-flash-lite`; optional and consent-based in demo |
| Storage (historical) | Fabric Lakehouse, Azure Blob Storage, Parquet / PyArrow / Snappy |
| Storage (current demo) | Bundled `demo_data/` Parquet and FAISS assets |
| Application | Python, Streamlit, PyMuPDF |
| Evaluation | Jupyter notebooks, fictional validation profiles, LLM-as-a-Judge (historical) |
| Scheduling | Original Fabric notebook orchestration and GitHub Actions wake-up workflow (not an ETL scheduler) |

## Project structure

```text
job-match-ai/
├── .github/
│   └── workflows/
│       └── wake_up_app.yaml
├── .streamlit/
│   └── config.toml
├── demo_data/
│   ├── metadata.parquet          # 2,400 transformed demo records
│   ├── index.faiss               # local multilingual-e5-small index
│   └── fictional_cvs/
│       ├── data_bi_it.pdf
│       ├── logistics_technical.pdf
│       └── sales_administration.pdf
├── docs/
│   └── screenshots/
│       ├── cv-upload.webp
│       ├── job-matches.webp
│       └── Pipeline.png
├── fabric_etl/
│   ├── 1_Bronze_layer.ipynb
│   ├── 2_Silver_layer.ipynb
│   └── 3_Gold_layer.ipynb
├── scripts/
│   ├── build_demo_data.py
│   └── verify_demo_data.py
├── Bot prototype w. SQL-RAG.ipynb
├── evaluation.ipynb
├── app.py
├── cv_utils.py
├── gemini_service.py
├── search_utils.py
├── pii.py
├── test_pii.py
├── test_demo_utils.py
├── requirements.txt             # application runtime
├── requirements-notebooks.txt   # original full notebook/evaluation environment
├── .gitignore
├── LICENSE
└── README.md
```

The original root-level `metadata.parquet` and `index.faiss` are **not** part of the repository. They remain local, ignored by Git, and must never be committed, uploaded or used directly in the public deployment. `.gitignore` contains narrow exceptions only for the reviewed files under `demo_data/`.

The SQL-RAG prototype is an earlier exploration using Spark SQL filtering and Gemini. The final application uses FAISS-based semantic retrieval. Notebook comments and the application interface are intentionally in Swedish. Cached advertisement table previews and personal-profile-derived prototype outputs have been removed from the publication copies.

## Running the project

### 1. Set up Python

```bash
git clone https://github.com/patrickKepczynski/job-match-ai.git
cd job-match-ai
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`).

```bash
python -m pip install -r requirements.txt
```

The application requirements target Python 3.13 and CPU inference. For reproducing the original notebooks and evaluation, install the fuller archived environment instead:

```bash
python -m pip install -r requirements-notebooks.txt
```

### 2. Run the demo locally

No Azure, Fabric or Gemini credentials are required for the local-only demonstration. Demo mode is enabled by default and loads `demo_data/`.

```bash
streamlit run app.py
```

The three fictional PDF CVs are presented first for immediate testing without providing personal information; public PDF upload is available below them. Uploaded PDFs are processed in memory on the hosting server (not in the visitor's browser). In the initial public demo, external AI is disabled and the app runs local semantic search, occupation filtering, keyword boosting and geographic filtering. If the owner later enables Gemini (`ENABLE_GEMINI=true`) and configures a key, external processing occurs only after the visitor ticks the explicit consent checkbox. The local digest sent to Gemini contains controlled professional information such as canonical skills, target field, municipality and experience level – not raw CV text.

Optional `.streamlit/secrets.toml` configuration (never commit real secrets):

```toml
# The demo works without any of these values.
# External AI is disabled by default, even if an old key exists in host secrets.
# ENABLE_GEMINI = "false"
# Optional for a future explicitly enabled deployment:
# ENABLE_GEMINI = "true"
# GEMINI_API_KEY = "your-gemini-api-key"
# GEMINI_MODEL = "gemini-3.1-flash-lite"
# MAX_GEMINI_CALLS_PER_SESSION = 6
# DEMO_MODE defaults to true. Set to "false" only for an Azure/local production configuration.
# DEMO_MODE = "false"
# AZURE_STORAGE_CONNECTION_STRING = "your-storage-connection-string"
```

The previous preview model `gemini-3.1-flash-lite-preview` was shut down on 25 May 2026 according to Google's deprecation documentation. The default model is now the GA replacement `gemini-3.1-flash-lite`; keep the model identifier configurable in secrets if it changes again. Gemini API usage may be subject to quotas or paid-tier charges depending on the owner's Google account; do not attach billing to a public unauthenticated demo unless consumption is deliberately monitored.

### 3. Rebuild and verify the demo assets (optional, local only)

The original local `metadata.parquet` is required for rebuilding, and must remain untracked and local:

```bash
python scripts/build_demo_data.py
python scripts/verify_demo_data.py
```

The build script never copies original free-text descriptions, employer names, IDs or URLs into `demo_data/`. The verification script checks provenance, privacy scans, FAISS normalization/alignment and retrieval for the three fictional CVs.

### 4. Deploy on Streamlit Community Cloud

1. Deploy the repository with `app.py` as the main file.
2. Use a Python version compatible with `requirements.txt` (local verification used Python 3.13; Linux CUDA-free CPU wheels are pinned through the PyTorch CPU index). Streamlit Community Cloud locks the Python version at deployment; confirm compatibility in the build log.
3. Leave Azure/Fabric unset; demo mode is the default. Keep Gemini disabled for the initial public deployment (`ENABLE_GEMINI` unset or `false`); an existing `GEMINI_API_KEY` secret is ignored while disabled.
4. Deploy, open the app, run each fictional CV, and verify local results without external AI. Upload a PDF and test invalid/oversized files.
5. Only after verifying the deployment, describe the live URL as operational. To enable Gemini later, add `ENABLE_GEMINI = "true"` and `GEMINI_API_KEY` in app secrets after confirming Google's current data-use terms.

### 5. Original Fabric/notebook reproduction

For an Azure/Fabric deployment, attach the three notebooks to your own Lakehouse and configure the Fabric environment with their dependencies. Run Bronze → Silver → Gold. Gold creates and uploads `index.faiss` and `metadata.parquet`, using your own Azure Blob Storage container named `job-data`.

The archived notebooks use `/lakehouse/default/Files/config/keys.json` for service credentials. Configure these privately or adapt the notebooks to a secure secret store. Never commit credentials. Fabric-specific notebook bindings must be reconfigured for your environment.

Alternatively, provide compatible, row-aligned `index.faiss` and `metadata.parquet` files in the application root and set `DEMO_MODE=false`; the app retains the original Azure-backed path for appropriately configured deployments. The public demo does not use this mode.

## Privacy, reliability and limitations

This is a portfolio prototype, not a production recruitment system.

- **Demonstration data is transformed, not original text.** The demo dataset uses only validated taxonomy fields, municipality and controlled-vocabulary skills, with reconstructed descriptions, fictional employers/IDs, blank deadlines and no original URLs or logos. It is derived from a historical Platsbanken snapshot and is not a real current job market. No automated scan or transformation proves legal compliance; the dataset description should be read as a transparency measure, not GDPR certification.
- **Public CV uploads are supported, with limits.** PDFs are processed in memory on the hosting server (not in the visitor's browser), limited to 5 MB and 10 pages in the application and 10 MB at the Streamlit upload boundary. Invalid or scanned image-only PDFs are rejected gracefully. Uploaded files are not persisted, logged by the application, or shared across users through caches.
- **PII masking is pattern-based and incomplete.** Email addresses, Swedish phone formats, personal identity numbers and LinkedIn/GitHub links are masked locally, and common labelled name/address lines are masked. Names, addresses, age and unusual formats can still remain in local text. No claim of guaranteed anonymisation is made.
- **External AI is disabled in the initial public demo.** `ENABLE_GEMINI` defaults to `false`, so no CV content is sent to Gemini even if an older API key remains in host secrets. The integration is preserved for a future explicitly enabled deployment; when enabled, external AI processing requires explicit consent and sends Gemini only a locally built, bounded structured digest of controlled professional information – not raw CV text. Without enablement, consent, a key, or after API/quota errors, local semantic matching continues with clearly labelled results and no invented explanations. Session-level Gemini calls are capped (default 6). On Google's free tier, prompts may be used to improve Google products and may be reviewed according to Google's terms; paid-tier content is not used for product improvement, while limited abuse-monitoring retention still applies. Verify current Google terms before handling real personal data.
- **The original masking was incomplete.** The audit of the archived data found residual personal names and some phone numbers, which is why the original free-text advertisements are not published in the demo and why the original FAISS index is not reused.
- **Commuting estimates are not routing calculations.** Gemini estimates are used only with consent; the local fallback uses a small curated list for major cities and is illustrative.
- **Further work:** content-hash-based embedding invalidation in the historical Gold notebook, shared retrieval logic for notebooks and app, structured response validation, human-labelled ranking metrics, and a stronger privacy review for any future real-CV production use.

## Data source and licence

Source code and original documentation are released under the [MIT License](LICENSE), copyright © 2026 Patrick Kepczynski.

The original job advertisement data was sourced from [Arbetsförmedlingen's JobStream API](https://data.arbetsformedlingen.se/dataservice/jobstream/), which is identified as CC0 in its official data catalogue. The demonstration dataset is a transformed derivative containing no original free-text descriptions, employer names, advertisement IDs or URLs. Third-party dependencies and models retain their respective licences. The MIT licence does not extend to separately licensed third-party material, personal data or cloud service terms.

---

## Svenska

**AI Karriär-Agent**

**En komplett AI-baserad sökmotor för jobbmatchning, byggd med Microsoft Fabric, flerspråkiga embeddings, FAISS och Gemini – nu med ett integritetsmedvetet demoläge.**

> [!IMPORTANT]
> **Driftstatus – demoläge förberett; ursprunglig molninfrastruktur offline.** Microsoft Fabric-testperioden och Azure Storage-kontot har löpt ut, så den ursprungliga schemalagda datapipelinen är inte aktiv. Repositoryt innehåller nu ett fristående, privattransformerat demonstrationsdataset och lokala FAISS-tillgångar för gratis drift på Streamlit Community Cloud. Den avsedda publika adressen är [hitta-jobb.streamlit.app](https://hitta-jobb.streamlit.app); ägaren måste distribuera och verifiera adressen innan den beskrivs som live. Demot kräver varken Fabric eller Azure vid körning.

[English](#ai-career-agent) · **Svenska**

### Projektöversikt

AI Karriär-Agent hjälper arbetssökande att hitta relevanta tjänster utifrån erfarenhet, kompetenser och yrkesmål, inte enbart exakt träff på sökord. Originalprojektet kombinerar en molnbaserad datapipeline med semantisk sökning, geografisk filtrering, kompetensbaserad poängsättning och AI-genererade rekommendationer.

Repositoryt skiljer nu tydligt på:

- **Originalimplementationen (historisk, inte aktiv):** Microsoft Fabric Medallion-arkitektur, cirka 48 500+ annonser i dokumenterade körningar (48 533 i Bronze; 50 011 i en separat Gold-körning), Azure Blob Storage och utvärderingen 4,8/5,0 (tidigare baseline 3,2/5,0).
- **Det aktuella portfoliodemot:** 2 400 privattransformerade demoposter byggda från den historiska 47 873-raderssnapshoten från 2026-04-27. Endast validerad yrkestaxonomi, kommun, historiskt datum och kompetenser från en kontrollerad vokabulär (109 kanoniska kompetenser) behålls. Beskrivningarna återskapas från svenska yrkesmallar; arbetsgivare och annons-ID:n är fiktiva och ursprungliga länkar, logotyper och fritexter används inte. Embeddings genereras lokalt med `intfloat/multilingual-e5-small`, och lokala FAISS-tillgångar ingår i `demo_data/`.

Se den engelska dokumentationen för fullständig originalarkitektur, datatransformering, projektstruktur och körinstruktioner. Originalets Fabric-notebooks, arkitekturbild och utvärderingsnotebook är oförändrade historiska artefakter.

### Utvärdering

Den sparade utvärderingen i [evaluation.ipynb](evaluation.ipynb) gav ett genomsnittligt LLM-betyg på **4,8 / 5,0** för fem fiktiva kandidatprofiler. Fyra fick 5/5 och en fick 4/5. Tidigare dokumentation angav 3,2/5,0 för rå vektorsökning, men den körningens råresultat finns inte bevarade.

Resultaten tillhör **den ursprungliga utvärderingskonfigurationen, originaldatasetet och den arkiverade modellen `gemini-3.1-flash-lite-preview`**. De har **inte** återskapats med det transformerade demot eller ersättningsmodellen. Samma Gemini-modell användes för urval och bedömning, och notebooken simulerar inte alla steg i appen. Resultatet ska därför tolkas som en historisk utvecklingsutvärdering, inte som en oberoende mätning av faktisk precision. Den ursprungliga notebooken är oförändrad.

### Installation och demokörning

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Demoläget är standard och kräver inga Azure-, Fabric- eller Gemini-uppgifter. Tre fiktiva PDF-CV:n visas först i gränssnittet för snabb testning utan personuppgifter; publika PDF-uppladdningar finns också och bearbetas i minnet på den server som är värd för appen – inte i besökarens webbläsare. Extern AI-bearbetning (Gemini) är avstängd som standard i den offentliga demon (`ENABLE_GEMINI=false`), även om en äldre API-nyckel skulle finnas kvar i den driftande miljöns secrets. Integrationen finns kvar för en framtida uttryckligen aktiverad driftsättning; först då sker extern bearbetning efter uttryckligt godkännande och endast en lokal, PII-maskad och strukturerad sammanfattning skickas – inte rå CV-text. Utan aktivering, godkännande, API-nyckel eller vid API-fel fortsätter appen med lokala sökresultat utan påhittade motiveringar.

Aktuell standardmodell vid framtida aktivering är `gemini-3.1-flash-lite` (den tidigare förhandsversionen `gemini-3.1-flash-lite-preview` stängdes 25 maj 2026 enligt Googles dokumentation). Modellnamnet kan konfigureras i secrets. Originalnotebooksen kan återskapas med `requirements-notebooks.txt`. Se den engelska delen för Streamlit Cloud-distribution, lokal ombyggnad och Azure-läge.

### Integritet och begränsningar

Demodatasetet är ett **transformerat demonstrationsdataset**, inte en oförändrad historisk datamängd och inte en bild av nuvarande arbetsmarknad. Det innehåller inga ursprungliga fritextannonser, arbetsgivarnamn, annons-ID:n eller länkar. Transformeringen är en transparensåtgärd och utgör ingen garanti för eller certifiering av GDPR-efterlevnad.

Regexmaskning kan missa personuppgifter. E-post, svenska telefonformat, personnummer och LinkedIn/GitHub-länkar maskas lokalt, och vanliga namnmärkta rader maskas, men namn, adress och ovanliga format kan finnas kvar i den lokala texten. I den offentliga demon är extern AI-bearbetning avstängd och ingen CV-text skickas till Gemini. Om ägaren senare aktiverar Gemini skickas endast en kontrollerad strukturerad sammanfattning efter godkännande. På Googles kostnadsfria nivå kan innehållet användas för att förbättra Googles produkter och granskas enligt Googles villkor; betalnivån använder inte innehållet för produktförbättring men har begränsad loggning för missbrukskontroll. Kontrollera aktuella villkor före hantering av verkliga personuppgifter. Uppladdade CV:n bearbetas i minnet på den server som är värd för appen och sparas eller loggas inte av appen och delas inte mellan användare. Appen är ett portfolioarbete och inte ett färdigt system för automatiserade anställningsbeslut.

### Licens

Källkoden omfattas av [MIT License](LICENSE). Platsannonserna hämtades från [Arbetsförmedlingens JobStream API](https://data.arbetsformedlingen.se/dataservice/jobstream/), som anges ha licensen CC0. Demodatasetet är ett transformerat derivat utan ursprungliga fritextbeskrivningar, arbetsgivarnamn, annons-ID:n eller länkar. Tredjepartskomponenter omfattas av sina respektive licenser.
