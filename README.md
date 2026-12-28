# AI Career-Agent

**End-to-end semantic job matching with Microsoft Fabric, multilingual embeddings, FAISS and Gemini.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-Data%20%26%20AI-3776AB)](https://www.python.org/)
[![Microsoft Fabric](https://img.shields.io/badge/Microsoft%20Fabric-Medallion%20Architecture-117865)](https://learn.microsoft.com/fabric/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B)](https://streamlit.io/)

> [!IMPORTANT]
> **Deployment status — live demo offline.** The Microsoft Fabric trial has expired, so the scheduled data pipeline and hosted Streamlit application are currently offline. This repository preserves the implementation, architecture and recorded evaluation results. Running the application again requires a rebuilt data pipeline or compatible local search assets and a valid Gemini API key.

**English** · [Svenska](#svenska)

## Overview

AI Career-Agent helps job seekers discover relevant vacancies based on the meaning of their professional experience, not only exact keyword matches. The project combines a cloud-based data engineering pipeline with semantic retrieval, geographical filtering, skill-based scoring and LLM-generated recommendations.

| Metric | Recorded project evidence |
| --- | --- |
| Job advertisements | **48,500+** in a documented snapshot (48,533 in the Bronze notebook; a separate Gold run recorded 50,011 rows) |
| Embedding model | `intfloat/multilingual-e5-small`, 384 dimensions |
| Retrieval | FAISS exact inner-product search over normalized embeddings |
| Evaluation | **4.8 / 5.0** mean LLM-judge rating across five fictional candidate profiles |
| Earlier baseline | 3.2 / 5.0, reported in the original project documentation; the corresponding raw baseline run is not included |

## Features

- **Semantic CV matching:** extract professional experience, target roles, technical skills and related job titles from a PDF CV.
- **Hybrid retrieval:** retrieve up to 4,000 nearest advertisements, apply geographical and occupational filters, and boost the match score by five percentage points per detected keyword occurrence, capped at 100.
- **Geographical expansion:** Gemini proposes municipalities and neighbourhoods within an estimated 60-minute commuting area. This is a language-model estimate, not a measured travel-time calculation.
- **LLM-assisted ranking:** Gemini reviews up to 30 candidates and returns up to 15 recommended jobs, distinguishing core matches from stretch opportunities and explaining the reasons for selection.
- **Data minimisation:** regex-based masking of selected contact information in advertisements and removal of selected contact fields during ETL. Email addresses, Swedish phone numbers, personal identity numbers and LinkedIn/GitHub links in CVs are masked locally before profile extraction by Gemini.
- **Incremental embedding generation:** reuse stored vectors for existing advertisement IDs, embed new IDs, and remove advertisements no longer present in the refreshed Silver dataset.
- **Cloud delivery:** publish the FAISS index and compressed Parquet metadata to Azure Blob Storage; the Streamlit app can also use compatible local copies.

## Architecture

The project separates batch data processing from interactive search. The production-style data pipeline was developed in Microsoft Fabric; the frontend was hosted on Streamlit Cloud.

```mermaid
flowchart TD
    J["Platsbanken / JobStream API<br/>Active advertisements"] --> B

    subgraph F["Microsoft Fabric · batch ETL"]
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

### Data pipeline

| Layer | Implementation |
| --- | --- |
| [Bronze](fabric_etl/1_Bronze_layer.ipynb) | Fetches the JobStream snapshot; drops selected fields, masks ad description text, serializes nested JSON and overwrites `bronze_ads` in Delta Lake. |
| [Silver](fabric_etl/2_Silver_layer.ipynb) | Uses PySpark to infer nested schemas, flatten structures, clean skill arrays, remove unnecessary columns and standardize fields before writing `silver_ads`. |
| [Gold](fabric_etl/3_Gold_layer.ipynb) | Deduplicates by advertisement ID, reuses existing vectors, generates new normalized embeddings in batches, removes expired IDs, builds the FAISS index and exports aligned Parquet metadata to Azure. |

### Microsoft Fabric pipeline implementation

![Microsoft Fabric ETL pipeline showing Bronze, Silver and Gold notebook orchestration and historical runs](docs/screenshots/Pipeline.png)

*Original Microsoft Fabric pipeline and run history, captured before the trial expired. The screenshot documents the implemented notebook orchestration rather than a currently running deployment.*

### Retrieval and engineering decisions

- **Embedding model:** normalized, 384-dimensional E5 vectors with the recommended `passage:` and `query:` prefixes. Inner product on unit vectors is equivalent to cosine similarity.
- **Storage:** compact index plus selected metadata columns. Snappy-compressed Parquet replaced the earlier Pickle-based metadata representation.
- **Data refresh:** the repository includes a scheduled GitHub Actions wake-up workflow. The app uses a date-based cache key (03:15 UTC rollover) and checks Azure blob modification times on refresh. This is not a standalone ETL scheduler.
- **Memory management:** Streamlit resource caching reuses the loaded model and index; the app clears temporary search data after a completed search.
- **Scoring:** the displayed match percentage is a heuristic derived from cosine similarity and keyword occurrences. It is not a calibrated probability of being hired.

## Application screenshots

These original screenshots document the development and formerly deployed application. They are historical evidence rather than a live demo.

### Deployed application — CV upload

![AI Career-Agent Streamlit CV upload page showing 49,005 job advertisements](docs/screenshots/cv-upload.webp)

*23 April 2026 — hosted Streamlit application, showing 49,005 active job advertisements in its displayed data snapshot and the PDF CV upload entry point.*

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

The earlier project documentation reported **3.2 / 5.0** for raw vector search. The recorded later experiment achieved **4.8 / 5.0** (+1.6 rating points relative to that reported baseline). The original baseline run is not preserved in the current repository, so the comparison should be treated as a historical development result rather than a fully reproducible controlled experiment.

<details>
<summary>Example LLM judge output — Test 3 (B2B SaaS sales)</summary>

English paraphrase of the recorded judge output in the evaluation notebook:

```json
{
  "test_id": 3,
  "score": 4,
  "reasoning": "The recommendations align well with the candidate's B2B SaaS background and avoid entry-level roles. However, two of the three results are Account Executive roles rather than Senior Account Executive or Sales Director positions, so they fall slightly short of the desired seniority."
}
```

This example illustrates a remaining limitation: semantic domain relevance does not necessarily mean the correct seniority level.

</details>

**Evaluation limitations:** The same Gemini model is used for recommendation generation and judgement. The benchmark simulates key retrieval and geographical filtering steps but does not reproduce every production-app step (for example, occupational filtering and keyword boosting are not reproduced). It uses five fictional profiles, not human-labelled ground truth or a representative population. No claim of measured precision, statistical significance or production-level accuracy is made.

## Technical stack

| Area | Technologies |
| --- | --- |
| Data engineering | Microsoft Fabric, PySpark, Spark SQL, Delta Lake, pandas |
| ML / retrieval | SentenceTransformers, multilingual E5, FAISS, NumPy |
| Generative AI | Google Gemini via `google-genai` (`gemini-3.1-flash-lite-preview` in the archived implementation) |
| Storage | Fabric Lakehouse, Azure Blob Storage, Parquet / PyArrow / Snappy |
| Application | Python, Streamlit, PyMuPDF |
| Evaluation | Jupyter notebooks, fictional validation profiles, LLM-as-a-Judge |
| Scheduling | Fabric notebook orchestration and GitHub Actions |

## Project structure

```text
job-match-ai/
├── .github/
│   └── workflows/
│       └── wake_up_app.yaml
├── .streamlit/
│   └── config.toml
├── docs/
│   └── screenshots/
│       ├── cv-upload.webp
│       ├── job-matches.webp
│       └── Pipeline.png
├── fabric_etl/
│   ├── 1_Bronze_layer.ipynb
│   ├── 2_Silver_layer.ipynb
│   └── 3_Gold_layer.ipynb
├── Bot prototype w. SQL-RAG.ipynb
├── evaluation.ipynb
├── app.py
├── pii.py
├── test_pii.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

The SQL-RAG prototype is an earlier exploration using Spark SQL filtering and Gemini. The final application uses FAISS-based semantic retrieval. Notebook comments and the application interface are intentionally in Swedish. Cached advertisement table previews and personal-profile-derived prototype outputs have been removed from the publication copies; useful operational logs and the recorded fictional-profile evaluation remain.

## Running the project

The source can be reviewed without cloud credentials. The live services and generated search assets are not included in the repository. The following steps describe how to restore the archived application, provided the required services, model and data assets are available.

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

### 2. Prepare the search assets

For an Azure/Fabric deployment, attach the three notebooks to your own Lakehouse and configure the Fabric environment with their dependencies. Run Bronze → Silver → Gold. Gold creates and uploads `index.faiss` and `metadata.parquet`, using your own Azure Blob Storage container named `job-data`.

The archived notebooks use `/lakehouse/default/Files/config/keys.json` for service credentials. Configure these privately or adapt the notebooks to a secure secret store. Never commit the credentials file. Fabric-specific notebook bindings must be reconfigured for your environment.

Alternatively, provide compatible, row-aligned `index.faiss` and `metadata.parquet` files in the application root. The app supports this local-asset mode without an Azure connection.

### 3. Configure app secrets

Create `.streamlit/secrets.toml` locally. Never commit the real values.

```toml
GEMINI_API_KEY = "your-gemini-api-key"
# Required for Azure-backed data; omit if using both local search assets.
# AZURE_STORAGE_CONNECTION_STRING = "your-storage-connection-string"
```

The model identifier is historical; if the preview endpoint is no longer available, update it to a compatible Gemini model and re-run the evaluation.

### 4. Launch Streamlit

```bash
streamlit run app.py
```

Use a fictional CV for demonstration until the privacy and security limitations below have been addressed.

## Privacy, reliability and future work

This is a portfolio prototype rather than a production recruitment system.

- Ad masking reduces the exposure of selected contact fields, but regex rules do not guarantee that all personal information is removed.
- Before the CV text is sent to Gemini (up to 8,000 characters), email addresses, Swedish phone numbers, personal identity numbers and LinkedIn/GitHub links are masked locally. Masking is pattern-based: names, addresses, age and other identifying details can still reach Gemini. A stronger privacy posture would need name detection, explicit consent and appropriate provider configuration.
- The commuting area is estimated by an LLM; a routing service would be needed for measured travel times and transport-mode constraints.
- Further work includes content-hash-based embedding invalidation for updated advertisements, shared retrieval logic for app and evaluation, a versioned synthetic demo dataset, structured response validation, and human-labelled ranking metrics.
- Recommendations are intended to assist individual job seekers, not make automated employment decisions.

## Data source and licence

Source code and original documentation are released under the [MIT License](LICENSE), copyright © 2026 Patrick Kepczynski.

The job advertisement data is sourced from [Arbetsförmedlingen's JobStream API](https://data.arbetsformedlingen.se/dataservice/jobstream/), which is identified as CC0 in its official data catalogue. Third-party dependencies and models retain their respective licences. The MIT licence does not extend to separately licensed third-party material, personal data or cloud service terms.

---

## Svenska

**AI Karriär-Agent**

**En komplett AI-baserad sökmotor för jobbmatchning, byggd med Microsoft Fabric, flerspråkiga embeddings, FAISS och Gemini.**

> [!IMPORTANT]
> **Driftstatus — liveversionen är offline.** Microsoft Fabric-testperioden har löpt ut och därför är den schemalagda datapipelinen och den tidigare publicerade Streamlit-appen för närvarande offline. Källkod, arkitektur och sparade utvärderingsresultat finns kvar i detta repository.

[English](#ai-career-agent) · **Svenska**

### Projektöversikt

AI Karriär-Agent hjälper arbetssökande att hitta relevanta lediga tjänster utifrån erfarenhet, kompetenser och yrkesmål, inte enbart exakt träff på sökord. Projektet kombinerar data engineering, semantisk vektorsökning och generativ AI i en sammanhängande lösning.

- **48 500+ annonser:** 48 533 dokumenterades vid en Bronze-körning; en separat Gold-körning hade 50 011 rader.
- **Semantisk sökning:** normaliserade 384-dimensionella embeddings med `multilingual-e5-small` och FAISS.
- **Hybridsökning:** geografiska filter, yrkesfilter och fem procentenheters poängökning per förekomst av relevant nyckelord (max 100).
- **Geografisk breddning:** Gemini föreslår kommuner och stadsdelar inom ett uppskattat pendlingsområde. Det är inte en beräkning av faktiska restider.
- **AI-baserad omrankning:** granskar upp till 30 annonser, väljer ut upp till 15 jobb och motiverar kärnmatchningar respektive utvecklingsmöjligheter.
- **Dataminimering:** regexbaserad maskning av utvalda kontaktuppgifter i annonser samt borttagning av vissa kontaktfält i ETL-processen.

### Arkitektur

Se [arkitekturdiagrammet](#architecture) för hela flödet. Se även [skärmbilden från den implementerade Microsoft Fabric-pipelinen](#microsoft-fabric-pipeline-implementation) med orkestrering och historiska körningar.

| Lager | Bearbetning |
| --- | --- |
| Bronze | Hämtning av aktuella annonser via JobStream, maskning av annonstext och lagring som Delta-tabell. |
| Silver | PySpark-transformationer, utplattning av JSON, typ- och kolumnbearbetning. |
| Gold | Inkrementell vektorisering, återanvändning av embeddings, rensning av borttagna annons-ID:n, FAISS-index och Parquet-export. |
| Azure | Lagring av index och metadata i Blob Storage. |
| Streamlit + Gemini | PDF-extraktion, profilbearbetning, vektorsökning, filtrering, omrankning och motiverade rekommendationer. |

### Utvärdering

Den sparade utvärderingen i [evaluation.ipynb](evaluation.ipynb) gav ett genomsnittligt LLM-betyg på **4,8 / 5,0** för fem fiktiva kandidatprofiler. Fyra fick 5/5 och en fick 4/5. Tidigare dokumentation angav 3,2/5,0 för rå vektorsökning, men den körningens råresultat finns inte bevarade i nuvarande repository.

Samma Gemini-modell används för urval och bedömning, och notebooken simulerar inte alla steg i appen. Resultatet ska därför tolkas som en utvecklingsutvärdering, inte som en oberoende mätning av faktisk precision. Se [resultattabellen och exempelutdata](#evaluation--llm-as-a-judge).

### Installation och skärmbilder

Se den engelska dokumentationen för [projektstruktur](#project-structure), [installation och konfiguration](#running-the-project) samt [skärmbilder](#application-screenshots). Programkommentarer och det ursprungliga användargränssnittet är på svenska. Skärmbilderna visar den tidigare publicerade [CV-uppladdningen med 49 005 annonser](docs/screenshots/cv-upload.webp) den 23 april 2026 och ett [tidigare utvecklingsskede med jobbmatchningar](docs/screenshots/job-matches.webp) den 20 april 2026.

### Integritet och vidareutveckling

Regexmaskning kan missa personuppgifter. E-post, svenska telefonnummer, personnummer och LinkedIn/GitHub-länkar i CV:t maskas lokalt, men namn, adress och annan CV-text skickas till Gemini för profilbearbetning. CV:t är alltså inte anonymiserat före API-anropet. Namnigenkänning, samtycke, validering av LLM-svar, mätning av verkliga restider och en mer omfattande utvärdering är naturliga nästa steg.

Projektet är ett tekniskt portfolioarbete och inte ett färdigt system för automatiserade anställningsbeslut.

### Licens

Källkoden omfattas av [MIT License](LICENSE). Platsannonserna hämtas från [Arbetsförmedlingens JobStream API](https://data.arbetsformedlingen.se/dataservice/jobstream/), som anges ha licensen CC0. Tredjepartskomponenter omfattas av sina respektive licenser.
