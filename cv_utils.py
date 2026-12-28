"""Local, privacy-preserving helpers for PDF CVs and the demonstration app.

The module deliberately works with controlled vocabularies and locally derived
fields. It is not a general-purpose anonymiser and does not claim to remove
every personal detail from unrestricted text.
"""

from __future__ import annotations

import re
from typing import Iterable

from pii import mask_pii

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 10

# Canonical skill -> recognised spellings/synonyms. Only canonical names are
# ever copied into generated demonstration text or sent as structured facts.
SKILL_VOCAB = {
    "Python": ["python", "python3"],
    "SQL": ["sql", "postgresql", "mysql", "sql server", "tsql"],
    "Power BI": ["power bi", "powerbi"],
    "Excel": ["excel", "kalkylprogram", "kalkylblad"],
    "Data analysis": ["dataanalys", "data analysis", "analysera data", "analytisk förmåga"],
    "Data visualization": ["datavisualisering", "dashboard", "dashboards", "rapportering"],
    "Statistics": ["statistik", "statistisk analys"],
    "ETL": ["etl", "datapipeline", "data pipeline", "dataintegration"],
    "Databases": ["databas", "databaser", "database"],
    "Machine learning": ["maskininlärning", "machine learning", "ml-modeller"],
    "Azure": ["azure", "microsoft azure"],
    "AWS": ["aws", "amazon web services"],
    "Google Cloud": ["google cloud", "gcp"],
    "Cloud": ["molntjänster", "cloud", "molnarkitektur"],
    "DevOps": ["devops", "ci/cd"],
    "Docker": ["docker", "containerisering"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git", "github", "gitlab"],
    "Linux": ["linux", "unix"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "C#": ["c#", "csharp"],
    "React": ["react", "reactjs"],
    "APIs": ["api", "rest api", "restful", "integrationer"],
    "Testing": ["testning", "automatiserad testning", "testautomatisering", "qa"],
    "IT support": ["it-support", "helpdesk", "teknisk support", "supporttekniker"],
    "Networking": ["nätverk", "tcp/ip", "routing", "switching", "nätverksteknik"],
    "Cybersecurity": ["cybersäkerhet", "informationssäkerhet", "säkerhetsarbete"],
    "Microsoft 365": ["microsoft 365", "office 365", "sharepoint"],
    "Project management": ["projektledning", "projektledare", "project management"],
    "Agile": ["agile", "agilt", "scrum", "kanban"],
    "Customer service": ["kundtjänst", "kundservice", "customer service", "kundbemötande"],
    "Sales": ["försäljning", "säljare", "sälj", "sales", "affärsutveckling"],
    "Negotiation": ["förhandling", "förhandla", "negotiation"],
    "CRM": ["crm", "salesforce", "hubspot", "microsoft dynamics"],
    "Marketing": ["marknadsföring", "marknadsanalys", "kampanjer"],
    "Social media": ["sociala medier", "instagram", "linkedin", "tiktok"],
    "Content creation": ["innehållsproduktion", "copywriting", "textproduktion"],
    "SEO": ["seo", "sökmotoroptimering"],
    "Event planning": ["event", "evenemang", "mässor"],
    "Administration": ["administration", "administrativt arbete", "kontorsarbete"],
    "Accounting": ["redovisning", "bokföring", "accounting"],
    "Invoicing": ["fakturering", "fakturor", "invoicing"],
    "Payroll": ["lönehantering", "lönearbete", "payroll"],
    "Procurement": ["inköp", "upphandling", "procurement"],
    "Leadership": ["ledarskap", "personalansvar", "leda team", "chefsarbete"],
    "Budget": ["budget", "budgetuppföljning", "kostnadsuppföljning"],
    "Recruitment": ["rekrytering", "bemanning", "recruitment"],
    "Scheduling": ["schemaläggning", "schema", "bemanning"],
    "Communication": ["kommunikation", "bemötande", "samarbetsförmåga", "serviceinriktad"],
    "Problem solving": ["problemlösning", "felsökning", "analytiskt tänkande"],
    "Documentation": ["dokumentation", "rapportering", "dokumenthantering"],
    "Quality control": ["kvalitetskontroll", "kvalitetssäkring", "egenkontroll"],
    "Lean": ["lean", "5s", "kaizen", "ständiga förbättringar"],
    "Health and safety": ["arbetsmiljö", "säkerhetsarbete", "riskbedömning", "skyddsrond"],
    "Logistics": ["logistik", "logistics", "varuflöde", "distributionsplanering"],
    "Warehouse": ["lager", "lagerarbete", "warehouse"],
    "Forklift": ["truckkort", "motviktstruck", "gaffeltruck", "truckförare", "forklift"],
    "Order picking": ["orderplock", "plockning", "plocka order", "order picking"],
    "Inventory": ["inventering", "lagerinventering", "inventory"],
    "Driving": ["yrkeschaufför", "lastbil", "distribution", "chaufför", "CE-kort"],
    "Driving licence": ["körkort", "b-körkort", "c-körkort", "ce-körkort"],
    "WMS": ["wms", "lagerhanteringssystem"],
    "Maintenance": ["underhåll", "reparation", "service", "förebyggande underhåll"],
    "Electrical": ["elinstallation", "elsystem", "elektriker", "elarbete"],
    "PLC": ["plc", "styrsystem"],
    "Automation": ["automation", "automatisering", "robotcell"],
    "CNC": ["cnc", "cnc-operatör"],
    "Welding": ["svets", "svetsning"],
    "Machinery": ["maskin", "maskinoperatör", "produktionsutrustning"],
    "Construction": ["bygg", "anläggning", "betong", "vägarbete"],
    "Carpentry": ["snickeri", "träarbete", "snickare"],
    "Painting": ["måleri", "målning", "målare"],
    "Vehicles": ["fordon", "fordonsteknik", "bilmekaniker", "servicetekniker"],
    "HVAC": ["ventilation", "vvs", "värme", "kylteknik"],
    "Healthcare": ["hälso- och sjukvård", "omvårdnad", "sjuksköterska", "undersköterska", "vårdbiträde"],
    "Patient care": ["patientbemötande", "personcentrerad vård", "patientomhändertagande"],
    "Medication": ["läkemedelshantering", "läkemedel", "läkemedelsdelning"],
    "First aid": ["första hjälpen", "hjärt-lungräddning", "hlr"],
    "Rehabilitation": ["rehabilitering", "habilitet", "funktionsstöd"],
    "Social work": ["socialt arbete", "socialtjänst", "myndighetsutövning", "utredningsarbete"],
    "Care": ["omsorg", "stödinsatser", "behandling", "boendestöd"],
    "Teaching": ["undervisning", "pedagogik", "lärare", "elevarbete"],
    "Lesson planning": ["lektionsplanering", "planering av undervisning", "bedömning"],
    "Special education": ["specialpedagogik", "anpassad undervisning", "extra anpassningar"],
    "Childcare": ["förskola", "fritidshem", "barnomsorg", "barn"],
    "Cooking": ["matlagning", "kock", "köksarbete", "livsmedel"],
    "Food safety": ["livsmedelshygien", "haccp", "egenkontroll livsmedel"],
    "Restaurant service": ["servering", "servitör", "servitris", "gästbemötande", "restaurang"],
    "Barista": ["barista", "kaffe", "espresso"],
    "Baking": ["bageri", "konditori", "bakning"],
    "Housekeeping": ["städning", "lokalvård", "hotellstäd", "städare"],
    "Security": ["väktare", "bevakning", "ordningsvakt", "säkerhetskontroll"],
    "Surveillance": ["kameraövervakning", "larm", "passersystem"],
    "Gardening": ["trädgård", "parkarbete", "utemiljö", "plantering", "grönytor"],
    "Forestry": ["skogsbruk", "skogsarbete", "röjning", "avverkning"],
    "Animal care": ["djurvård", "djur", "djurhållning", "veterinär"],
    "Laboratory": ["laboratorium", "laboratoriearbete", "provtagning", "laboratorieanalys"],
    "Environment": ["miljöarbete", "miljö och hälsa", "hållbarhet", "avfallshantering"],
    "Research": ["forskningsarbete", "utredning", "vetenskaplig metod"],
    "Photography": ["fotografi", "fotograf", "bildproduktion"],
    "Translation": ["tolkning", "översättning", "tolk"],
    "Library": ["bibliotek", "biblioteksarbete", "arkiv"],
    "Hair styling": ["frisör", "klippning", "hårvård", "färgning"],
    "Beauty": ["hudvård", "nagelvård", "massage", "skönhetsbehandling"],
    "Craft": ["hantverk", "sömnad", "skrädderi", "reparation"],
    "Military service": ["militär", "soldat", "officer", "försvarsmakten"],
    "Time management": ["tidshantering", "prioritering", "planering"],
}

SKILL_PATTERNS = {
    skill: re.compile(
        r'(?<!\w)(?:' + "|".join(re.escape(term) for term in terms) + r')(?!\w)',
        re.IGNORECASE,
    )
    for skill, terms in SKILL_VOCAB.items()
}

FIELD_DEFAULT_SKILLS = {
    "Hälso- och sjukvård": ["Healthcare", "Patient care", "Documentation", "Medication", "Communication", "Health and safety"],
    "Försäljning, inköp, marknadsföring": ["Sales", "Customer service", "Negotiation", "CRM", "Excel", "Communication"],
    "Pedagogik": ["Teaching", "Lesson planning", "Special education", "Documentation", "Communication", "Leadership"],
    "Yrken med social inriktning": ["Social work", "Care", "Rehabilitation", "Documentation", "Communication", "Problem solving"],
    "Administration, ekonomi, juridik": ["Administration", "Excel", "Customer service", "Documentation", "Budget", "Communication"],
    "Hotell, restaurang, storhushåll": ["Cooking", "Food safety", "Restaurant service", "Customer service", "Housekeeping", "Communication"],
    "Transport, distribution, lager": ["Logistics", "Warehouse", "Order picking", "Inventory", "Forklift", "Driving licence"],
    "Data/IT": ["Python", "SQL", "Data analysis", "APIs", "Git", "Problem solving"],
    "Yrken med teknisk inriktning": ["Project management", "Problem solving", "Quality control", "Documentation", "Maintenance", "Communication"],
    "Bygg och anläggning": ["Construction", "Carpentry", "Painting", "Health and safety", "Machinery", "Quality control"],
    "Installation, drift, underhåll": ["Maintenance", "Electrical", "Vehicles", "PLC", "Health and safety", "Problem solving"],
    "Industriell tillverkning": ["Machinery", "Quality control", "Lean", "Health and safety", "Welding", "CNC"],
    "Chefer och verksamhetsledare": ["Leadership", "Budget", "Scheduling", "Communication", "Project management", "Recruitment"],
    "Sanering och renhållning": ["Housekeeping", "Environment", "Health and safety", "Machinery", "Documentation", "Quality control"],
    "Säkerhet och bevakning": ["Security", "Surveillance", "Customer service", "Communication", "Health and safety", "Documentation"],
    "Naturbruk": ["Gardening", "Forestry", "Animal care", "Machinery", "Health and safety", "Environment"],
    "Kultur, media, design": ["Content creation", "Photography", "Translation", "Library", "Communication", "Project management"],
    "Naturvetenskap": ["Laboratory", "Research", "Environment", "Documentation", "Data analysis", "Quality control"],
    "Kropps- och skönhetsvård": ["Hair styling", "Beauty", "Customer service", "Communication", "Scheduling", "Health and safety"],
    "Hantverk": ["Craft", "Carpentry", "Machinery", "Quality control", "Problem solving", "Health and safety"],
    "Militära yrken": ["Military service", "Leadership", "Health and safety", "Communication", "Problem solving", "Documentation"],
}

FIELD_SYNONYMS = {
    "Hälso- och sjukvård": ["Sjuksköterska", "Undersköterska", "Vårdbiträde", "Specialistläkare", "Vårdpersonal"],
    "Försäljning, inköp, marknadsföring": ["Säljare", "Butikssäljare", "Innesäljare", "Kundtjänstmedarbetare", "Marknadsförare"],
    "Pedagogik": ["Lärare", "Fritidspedagog", "Förskollärare", "Utbildningsansvarig", "Pedagog"],
    "Yrken med social inriktning": ["Socialsekreterare", "Behandlingsassistent", "Stödassistent", "Boendestödjare", "Socialpedagog"],
    "Administration, ekonomi, juridik": ["Administrativ assistent", "Redovisningsekonom", "Kundtjänstmedarbetare", "Handläggare", "Ekonomiassistent"],
    "Hotell, restaurang, storhushåll": ["Kock", "Servitör", "Restaurangbiträde", "Köksbiträde", "Hotellpersonal"],
    "Transport, distribution, lager": ["Lagerarbetare", "Truckförare", "Distributionsförare", "Logistikmedarbetare", "Lagerchef"],
    "Data/IT": ["Data Engineer", "Data Analyst", "BI-analytiker", "Systemutvecklare", "Mjukvaruutvecklare", "IT-tekniker"],
    "Yrken med teknisk inriktning": ["Projektledare", "Produktionstekniker", "Dataingenjör", "Civilingenjör", "Teknisk specialist"],
    "Bygg och anläggning": ["Snickare", "Väg- och anläggningsarbetare", "Målare", "Betongarbetare", "Projektledare bygg"],
    "Installation, drift, underhåll": ["Servicetekniker", "Fastighetstekniker", "Fordonstekniker", "Serviceelektriker", "Drifttekniker"],
    "Industriell tillverkning": ["CNC-operatör", "Svetsare", "Montör", "Maskinoperatör", "Produktionsmedarbetare"],
    "Chefer och verksamhetsledare": ["Enhetschef", "Försäljningschef", "Restaurangchef", "Platschef", "Verksamhetsledare"],
    "Sanering och renhållning": ["Städare", "Lokalvårdare", "Hotellstädare", "Miljöarbetare", "Saneringsarbetare"],
    "Säkerhet och bevakning": ["Väktare", "Ordningsvakt", "Säkerhetsrådgivare", "Säkerhetsingenjör", "Besiktningstekniker"],
    "Naturbruk": ["Trädgårdsarbetare", "Parkarbetare", "Trädgårdsmästare", "Skogsarbetare", "Utemiljöarbetare"],
    "Kultur, media, design": ["Fotograf", "Bibliotekarie", "Arkivarie", "Tolk", "Innehållsproducent"],
    "Naturvetenskap": ["Biomedicinsk analytiker", "Laboratorieassistent", "Miljöinspektör", "Miljösamordnare", "Forskare"],
    "Kropps- och skönhetsvård": ["Frisör", "Massör", "Hudterapeut", "Nagelterapeut", "Skönhetsterapeut"],
    "Hantverk": ["Bagare", "Konditor", "Reparatör", "Låssmed", "Skräddare"],
    "Militära yrken": ["Soldat", "Sjöman", "Officer", "Specialistofficer", "Militär personal"],
}

FIELD_KEYWORDS = {
    "Hälso- och sjukvård": ["hälso- och sjukvård", "sjuksköterska", "undersköterska", "vårdbiträde", "patient", "omvårdnad", "läkare", "vård"],
    "Försäljning, inköp, marknadsföring": ["försäljning", "säljare", "butik", "kundtjänst", "kundservice", "marknadsföring", "inköp", "crm", "affärsutveckling"],
    "Pedagogik": ["pedagogik", "lärare", "förskola", "fritidshem", "undervisning", "elev", "utbildning"],
    "Yrken med social inriktning": ["socialtjänst", "socialsekreterare", "behandlingsassistent", "stödassistent", "boendestödjare", "omsorg", "socialt arbete"],
    "Administration, ekonomi, juridik": ["administration", "ekonomi", "redovisning", "bokföring", "kundtjänst", "handläggare", "juridik", "lön", "fakturering"],
    "Hotell, restaurang, storhushåll": ["restaurang", "hotell", "kock", "servitör", "kök", "storhushåll", "livsmedel", "barista", "bageri"],
    "Transport, distribution, lager": ["lager", "logistik", "transport", "distribution", "truck", "chaufför", "förare", "orderplock", "lagerarbete"],
    "Data/IT": ["data/it", "data", "it", "systemutvecklare", "mjukvaruutvecklare", "data engineer", "data analyst", "bi", "power bi", "python", "sql", "azure", "helpdesk", "it-tekniker", "programmerare", "devops"],
    "Yrken med teknisk inriktning": ["teknik", "ingenjör", "projektledare", "produktionstekniker", "konstruktion", "teknisk inriktning", "plc", "automation"],
    "Bygg och anläggning": ["bygg", "anläggning", "snickare", "målare", "betong", "väg", "träarbete", "byggprojekt"],
    "Installation, drift, underhåll": ["underhåll", "drift", "installation", "service", "fordonstekniker", "fastighet", "elektriker", "tekniker", "reparation"],
    "Industriell tillverkning": ["tillverkning", "industri", "cnc", "svets", "montör", "maskinoperatör", "produktion", "verkstad"],
    "Chefer och verksamhetsledare": ["chef", "ledare", "verksamhetsledare", "platschef", "enhetschef", "försäljningschef", "restaurangchef", "personalansvar"],
    "Sanering och renhållning": ["städ", "lokalvård", "renhållning", "sanering", "miljöarbetare", "hotellstäd", "städare"],
    "Säkerhet och bevakning": ["säkerhet", "bevakning", "väktare", "ordningsvakt", "besiktning", "säkerhetsrådgivare"],
    "Naturbruk": ["trädgård", "park", "skog", "naturbruk", "djur", "lantbruk", "utemiljö", "trädgårdsmästare"],
    "Kultur, media, design": ["kultur", "media", "design", "fotograf", "bibliotek", "arkiv", "tolk", "kommunikation", "innehåll"],
    "Naturvetenskap": ["naturvetenskap", "laboratorium", "miljö", "forskning", "biomedicinsk", "fysik", "kemi", "analys"],
    "Kropps- och skönhetsvård": ["frisör", "massage", "hudvård", "nagel", "skönhet", "kropps- och skönhetsvård", "salong"],
    "Hantverk": ["hantverk", "bagare", "konditor", "skräddare", "låssmed", "reparation", "snickeri"],
    "Militära yrken": ["militär", "soldat", "officer", "försvarsmakten", "sjöman", "specialistofficer"],
}

TITLE_TERMS = [
    "Data Engineer", "Data Analyst", "BI-analytiker", "Systemutvecklare", "Mjukvaruutvecklare",
    "IT-tekniker", "Helpdesktekniker", "Projektledare", "Produktionstekniker", "Dataingenjör",
    "Säljare", "Butikssäljare", "Innesäljare", "Kundtjänstmedarbetare", "Administrativ assistent",
    "Redovisningsekonom", "Lagerarbetare", "Truckförare", "Distributionsförare", "Logistikmedarbetare",
    "Servicetekniker", "Fastighetstekniker", "Fordonstekniker", "Serviceelektriker", "CNC-operatör",
    "Svetsare", "Montör", "Maskinoperatör", "Sjuksköterska", "Undersköterska", "Lärare",
    "Socialsekreterare", "Behandlingsassistent", "Kock", "Servitör", "Städare", "Väktare",
    "Trädgårdsarbetare", "Fotograf", "Bibliotekarie", "Laboratorieassistent", "Frisör", "Bagare",
]

VALID_FIELDS = list(FIELD_DEFAULT_SKILLS.keys())

_EDUCATION = {
    "doktor": "Doktorsexamen",
    "masterexamen": "Masterexamen",
    "master": "Masterexamen",
    "civilingenjör": "Civilingenjörsexamen",
    "högskoleingenjör": "Högskoleingenjörsexamen",
    "kandidatexamen": "Kandidatexamen",
    "kandidat": "Kandidatexamen",
    "yrkeshögskola": "Yrkeshögskoleutbildning",
    "yrkesutbildning": "Yrkesutbildning",
    "gymnasieutbildning": "Gymnasieutbildning",
    "gymnasium": "Gymnasieutbildning",
}

_LANGUAGES = {
    "svenska": "Svenska", "engelska": "Engelska", "tyska": "Tyska", "franska": "Franska",
    "spanska": "Spanska", "arabiska": "Arabiska", "finska": "Finska", "norska": "Norska",
    "danska": "Danska", "ryska": "Ryska", "polska": "Polska", "somaliska": "Somaliska",
    "persiska": "Persiska", "kurdiska": "Kurdiska", "turkiska": "Turkiska",
}

# Curated approximate commuter lists used only when Gemini is unavailable or
# the user has not consented to external processing. These are illustrative,
# not measured travel times.
LOCAL_NEARBY = {
    "stockholm": ["stockholm", "solna", "sundbyberg", "nacka", "huddinge", "järfälla", "sollentuna", "täby", "danderyd", "lidingö", "botkyrka", "haninge", "tyresö", "upplands väsby", "sigtuna", "ekerö", "vallentuna", "österåker", "upplands-bro"],
    "göteborg": ["göteborg", "mölndal", "kungälv", "partille", "lerum", "härryda", "ale", "alingsås", "kungsbacka", "tjörn", "öckerö", "stenungsund", "borås"],
    "malmö": ["malmö", "lund", "lomma", "burlöv", "svedala", "vellinge", "staffanstorp", "trelleborg", "kävlinge", "eslöv", "höör", "hörby", "skurup", "landskrona", "helsingborg"],
    "uppsala": ["uppsala", "knivsta", "håbo", "enköping", "älvkarleby", "tierp", "östhammar", "heby"],
    "västerås": ["västerås", "hallstahammar", "köping", "arboga", "surahammar", "sala", "norberg", "fagersta", "enköping"],
    "örebro": ["örebro", "kumla", "hallsberg", "lekeberg", "nora", "lindesberg", "karlskoga", "degerfors", "askersund", "laxå"],
    "linköping": ["linköping", "norrköping", "finspång", "mjölby", "boxholm", "åtvidaberg", "kinda", "söderköping", "valdemarsvik"],
    "jönköping": ["jönköping", "mullsjö", "habo", "aneby", "nässjö", "vaggeryd", "värnamo", "gnosjö", "tranås", "eksjö", "sävsjö", "vetlanda"],
    "umeå": ["umeå", "vännäs", "bjurholm", "vindeln", "robertsfors", "nordmaling"],
}

FICTIONAL_CVS = [
    ("Data / BI / IT", "data_bi_it.pdf"),
    ("Logistik / Teknisk drift", "logistics_technical.pdf"),
    ("Försäljning / Administration", "sales_administration.pdf"),
]


def extract_skills(text: str, limit: int | None = None) -> list[str]:
    """Return canonical controlled-vocabulary skills found in text."""
    if not isinstance(text, str) or not text:
        return []
    found: list[tuple[int, int, str]] = []
    for skill, pattern in SKILL_PATTERNS.items():
        matches = list(pattern.finditer(text))
        if matches:
            found.append((-len(matches), matches[0].start(), skill))
    found.sort()
    skills = [skill for _, _, skill in found]
    return skills[:limit] if limit else skills


def detect_field(text: str, skills: Iterable[str] | None = None) -> str:
    """Choose the best matching occupation field using controlled keywords."""
    low = (text or "").lower()
    scores: dict[str, int] = {}
    for field, keywords in FIELD_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword.lower() in low:
                score += 3 if " " in keyword or "/" in keyword else 1
        scores[field] = score
    if skills:
        skill_set = set(skills)
        for field, defaults in FIELD_DEFAULT_SKILLS.items():
            scores[field] += 2 * len(skill_set.intersection(defaults))
    best = max(scores, key=lambda k: (scores[k], k))
    if scores[best] == 0:
        return "Administration, ekonomi, juridik"
    return best


def detect_municipality(text: str, municipalities: Iterable[str]) -> str:
    """Find the most likely municipality mentioned in CV text."""
    if not isinstance(text, str) or not text or not municipalities:
        return ""
    source = text.lower()
    candidates: list[tuple[int, int, str]] = []
    for muni in sorted({str(m) for m in municipalities if str(m).strip()}, key=len, reverse=True):
        pattern = re.compile(r'(?<!\w)' + re.escape(muni.lower()) + r'(?!\w)')
        for match in pattern.finditer(source):
            window = source[max(0, match.start() - 90):match.end() + 90]
            priority = 0
            if re.search(r'(ort|stad|bor|hemort|adress|postadress|location|based)', window):
                priority = 1
            candidates.append((-priority, match.start(), muni))
            break
    if not candidates:
        return ""
    candidates.sort()
    return candidates[0][2]


def detect_experience_level(text: str) -> tuple[str, int | None]:
    low = (text or "").lower()
    years = None
    matches = re.findall(r'(\d{1,2})\s*\+?\s*(?:års?|år|years?)', low)
    if matches:
        values = [int(v) for v in matches if 0 <= int(v) <= 50]
        if values:
            years = max(values)
    if re.search(r'\bstudent\b|nyexaminerad|nyutexaminerad|\bjunior\b', low):
        level = "Student/Junior"
    elif re.search(r'\bsenior\b|senior erfarenhet', low):
        level = "Senior"
    elif years is not None:
        level = "Student/Junior" if years < 2 else ("Medior" if years < 6 else "Senior")
    elif re.search(r'\bmedior\b|erfaren\b', low):
        level = "Medior"
    else:
        level = "Okänd"
    return level, years


def extract_education(text: str) -> list[str]:
    low = (text or "").lower()
    return sorted({label for term, label in _EDUCATION.items() if term in low})


def extract_languages(text: str) -> list[str]:
    low = (text or "").lower()
    return sorted({label for term, label in _LANGUAGES.items() if re.search(r'(?<!\w)' + term + r'(?!\w)', low)})


def extract_titles(text: str, limit: int = 5) -> list[str]:
    low = (text or "").lower()
    found = []
    for title in TITLE_TERMS:
        if title.lower() in low:
            found.append(title)
        if len(found) >= limit:
            break
    return found


def build_cv_digest(cv_text: str, municipalities: Iterable[str]) -> dict:
    """Create a small structured, PII-masked professional digest from CV text."""
    masked = mask_pii(cv_text or "")
    skills = extract_skills(masked, limit=30)
    field = detect_field(masked, skills)
    city = detect_municipality(masked, municipalities)
    level, years = detect_experience_level(masked)
    digest = {
        "skills": skills,
        "target_field": field,
        "target_city": city,
        "experience_level": level,
        "years_experience": years,
        "education": extract_education(masked),
        "languages": extract_languages(masked),
        "target_titles": extract_titles(masked),
    }
    return digest


def local_nearby_locations(city: str) -> dict:
    city_clean = (city or "").strip().lower()
    if not city_clean:
        return {"display": [], "search": []}
    places = LOCAL_NEARBY.get(city_clean, [city_clean])
    if city_clean not in places:
        places = [city_clean] + places
    return {"display": list(places), "search": list(places)}


def build_local_profile(digest: dict) -> dict:
    """Build a search profile locally without any external AI processing."""
    field = digest.get("target_field") or "Administration, ekonomi, juridik"
    if field not in VALID_FIELDS:
        field = "Administration, ekonomi, juridik"
    skills = [s for s in digest.get("skills", []) if isinstance(s, str)]
    if not skills:
        skills = list(FIELD_DEFAULT_SKILLS.get(field, ["Communication"]))
    titles = [t for t in digest.get("target_titles", []) if isinstance(t, str)]
    city = digest.get("target_city") or ""
    level = digest.get("experience_level") or "Okänd"
    keywords = skills[:12]
    profile_summary = (
        f"Kandidat med yrkesinriktning mot {field} och kompetens inom {', '.join(skills[:10])}. "
        f"Erfarenhetsnivå: {level}."
        + (f" Ort: {city}." if city else "")
    )
    query_parts = [field] + titles[:3] + keywords[:8] + ([city] if city else [])
    return {
        "anonymized_profile": profile_summary[:1200],
        "search_query": " ".join(query_parts)[:800],
        "target_field": field,
        "synonyms": list(FIELD_SYNONYMS.get(field, []))[:6],
        "target_city": city,
        "experience_level": level,
        "keywords": keywords,
        "source": "local",
    }


def validate_profile_response(candidate: object, fallback: dict, municipalities: Iterable[str]) -> dict:
    """Validate and bound a profile returned by Gemini; fall back field-wise."""
    data = candidate if isinstance(candidate, dict) else {}
    local = dict(fallback)
    valid_fields = set(VALID_FIELDS)
    valid_levels = {"Student/Junior", "Medior", "Senior", "Okänd"}
    muni_lookup = {str(m).lower(): str(m) for m in municipalities if str(m).strip()}

    def text_value(key: str, max_len: int) -> str:
        value = data.get(key)
        return value.strip()[:max_len] if isinstance(value, str) and value.strip() else local.get(key, "")

    def list_value(key: str, max_items: int) -> list[str]:
        value = data.get(key)
        if isinstance(value, list):
            cleaned = [str(v).strip()[:100] for v in value if isinstance(v, (str, int, float)) and str(v).strip()]
            if cleaned:
                return cleaned[:max_items]
        return list(local.get(key, []))

    result = {
        "anonymized_profile": text_value("anonymized_profile", 1200),
        "search_query": text_value("search_query", 800),
        "target_field": local.get("target_field", ""),
        "synonyms": list_value("synonyms", 6),
        "target_city": local.get("target_city", ""),
        "experience_level": local.get("experience_level", "Okänd"),
        "keywords": list_value("keywords", 15),
        "source": "gemini",
    }
    raw_field = data.get("target_field")
    if isinstance(raw_field, str) and raw_field.strip() in valid_fields:
        result["target_field"] = raw_field.strip()
    raw_city = data.get("target_city")
    if isinstance(raw_city, str) and raw_city.strip():
        mapped = muni_lookup.get(raw_city.strip().lower())
        if mapped:
            result["target_city"] = mapped
    raw_level = data.get("experience_level")
    if isinstance(raw_level, str) and raw_level.strip() in valid_levels:
        result["experience_level"] = raw_level.strip()
    if not result["search_query"]:
        result["search_query"] = local.get("search_query", "")
    if not result["keywords"]:
        result["keywords"] = list(local.get("keywords", []))
    if not result["synonyms"]:
        result["synonyms"] = list(local.get("synonyms", []))
    return result


def extract_pdf_text(file_bytes: bytes, max_bytes: int = MAX_PDF_BYTES, max_pages: int = MAX_PDF_PAGES) -> str:
    """Extract text from a PDF with explicit size/page limits and safe errors."""
    if not isinstance(file_bytes, (bytes, bytearray)) or len(file_bytes) == 0:
        raise ValueError("PDF-filen är tom eller kunde inte läsas.")
    if len(file_bytes) > max_bytes:
        raise ValueError(f"PDF-filen är för stor (max {max_bytes // (1024 * 1024)} MB).")
    import fitz  # imported lazily so the module remains testable without PDF work

    try:
        doc = fitz.open(stream=bytes(file_bytes), filetype="pdf")
    except Exception as exc:
        raise ValueError("Filen kunde inte tolkas som en giltig PDF.") from exc
    try:
        if doc.page_count < 1:
            raise ValueError("PDF-filen innehåller inga sidor.")
        if doc.page_count > max_pages:
            raise ValueError(f"PDF-filen har för många sidor (max {max_pages}).")
        try:
            text = "\n".join(page.get_text() for page in doc)
        except Exception as exc:
            raise ValueError("Texten i PDF-filen kunde inte extraheras.") from exc
        if not text.strip():
            raise ValueError("Ingen text kunde extraheras från PDF-filen. Skannade bilder stöds inte.")
        return text
    finally:
        doc.close()
