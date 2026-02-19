"""
Researcher Finder – find top-cited researchers via OpenAlex.

    streamlit run researcher_finder.py
"""

import os
import re
from typing import Optional
from urllib.parse import urljoin

from dotenv import load_dotenv
load_dotenv()

import anthropic
import requests
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions

OPENALEX_BASE = "https://api.openalex.org"

# Domains that appear in page source but are never real contact emails
_JUNK_DOMAINS = {
    "example.com", "sentry.io", "w3.org", "wixpress.com", "schema.org",
    "googleapis.com", "yoursite.com", "yourdomain.com", "domain.com",
    "purl.org", "jsdelivr.net", "jquery.com", "cloudflare.com",
    "wordpress.org", "gravatar.com", "creativecommons.org", "doi.org",
    "xml.org", "mozilla.org", "apache.org", "google.com", "facebook.com",
}
_FREE_PROVIDERS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "icloud.com", "mail.com", "protonmail.com", "zoho.com",
}


# ---------------------------------------------------------------------------
# OpenAlex search — paper-first approach
# ---------------------------------------------------------------------------

def _is_relevant_keyword(paper: dict, search_query: str) -> bool:
    """Pass 1: keyword check for search terms in title/abstract."""
    title = paper.get("title") or ""
    abstract_inv = paper.get("abstract_inverted_index") or {}
    abstract = " ".join(abstract_inv.keys()) if abstract_inv else ""
    text = (title + " " + abstract).lower()
    terms = search_query.lower().split()
    # Use 4-char prefix matching to handle stemming (model/modeling/modelling)
    matched = 0
    for t in terms:
        prefix = t[:4] if len(t) >= 4 else t
        if prefix in text:
            matched += 1
    return matched >= max(1, len(terms) // 2)


def _get_paper_abstract(paper: dict) -> str:
    """Reconstruct abstract text from OpenAlex inverted index format."""
    inv = paper.get("abstract_inverted_index") or {}
    if not inv:
        return ""
    # Inverted index maps word -> list of positions; reconstruct in order
    pairs = []
    for word, positions in inv.items():
        for pos in positions:
            pairs.append((pos, word))
    pairs.sort()
    return " ".join(w for _, w in pairs)


def _claude_review_papers(papers: list[dict], search_query: str) -> list[dict]:
    """Pass 2: ask Claude to review papers that failed keyword matching.

    Returns list of dicts with keys: title, relevant (bool), reason (str).
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or not papers:
        return [{"title": p.get("title", "?"), "relevant": False,
                 "reason": "No API key"} for p in papers]

    client = anthropic.Anthropic(api_key=api_key)

    # Build a single batch prompt for efficiency
    paper_descriptions = []
    for i, p in enumerate(papers):
        title = p.get("title") or "Untitled"
        abstract = _get_paper_abstract(p)[:300]
        paper_descriptions.append(
            "Paper {}: \"{}\"\nAbstract: {}".format(i + 1, title, abstract or "N/A")
        )

    prompt = (
        "I'm searching for academic papers about \"{search}\". "
        "The following papers were returned by the search API but failed a simple keyword filter. "
        "For each paper, determine if it is actually relevant to \"{search}\" "
        "(it could be relevant through synonyms, subfields, or related methodology).\n\n"
        "{papers}\n\n"
        "For each paper, reply with EXACTLY this format on one line:\n"
        "Paper N: YES/NO | one-sentence reason\n\n"
        "Be generous — if the paper is plausibly related to \"{search}\", say YES."
    ).format(search=search_query, papers="\n\n".join(paper_descriptions))

    try:
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        reply = resp.content[0].text
    except Exception:
        return [{"title": p.get("title", "?"), "relevant": False,
                 "reason": "API error"} for p in papers]

    # Parse Claude's responses
    results = []
    for i, p in enumerate(papers):
        title = p.get("title") or "?"
        pattern = r"Paper {}\s*:\s*(YES|NO)\s*\|\s*(.+)".format(i + 1)
        match = re.search(pattern, reply, re.IGNORECASE)
        if match:
            relevant = match.group(1).upper() == "YES"
            reason = match.group(2).strip()
        else:
            relevant = False
            reason = "Could not parse response"
        results.append({"title": title, "relevant": relevant, "reason": reason})

    return results


def _fetch_top_papers(query: str, n: int = 50) -> tuple:
    """Fetch the *n* most-cited papers matching *query* with two-pass filtering.

    Pass 1: Keyword matching (fast, local)
    Pass 2: Claude review of rejected papers (smart, API call)

    Returns (papers, debug_info).
    """
    phrase_query = '"{}"'.format(query)
    params = {
        "search": phrase_query,
        "sort": "cited_by_count:desc",
        "per_page": min(n, 200),
    }
    resp = requests.get(
        OPENALEX_BASE + "/works",
        params=params,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    all_papers = data.get("results", [])

    # Pass 1: keyword filter
    kept_pass1 = []
    rejected_pass1 = []
    for p in all_papers:
        if _is_relevant_keyword(p, query):
            kept_pass1.append(p)
        else:
            rejected_pass1.append(p)

    # Pass 2: Claude reviews the rejected papers
    rescued = []
    discarded = []
    if rejected_pass1:
        reviews = _claude_review_papers(rejected_pass1, query)
        for p, review in zip(rejected_pass1, reviews):
            if review["relevant"]:
                rescued.append((p, review["reason"]))
            else:
                discarded.append((p.get("title", "?"), review["reason"]))

    # Combine: Pass 1 kept + Pass 2 rescued
    final_papers = kept_pass1 + [p for p, _ in rescued]

    debug = {
        "url": resp.url,
        "total_results": data.get("meta", {}).get("count", "?"),
        "returned": len(all_papers),
        "kept_pass1": len(kept_pass1),
        "rescued_pass2": len(rescued),
        "discarded": len(discarded),
        "first_3": [
            "{} (cited: {})".format(
                p.get("title", "?")[:90], p.get("cited_by_count", 0)
            )
            for p in final_papers[:3]
        ],
        "kept_titles": [p.get("title", "?") for p in kept_pass1[:5]],
        "rescued_titles": [
            "{} — {}".format(p.get("title", "?")[:70], reason)
            for p, reason in rescued[:5]
        ],
        "discarded_titles": [
            "{} — {}".format(title[:70], reason)
            for title, reason in discarded[:5]
        ],
    }
    return final_papers, debug


def _extract_author_ids(papers: list[dict]) -> list[str]:
    """Collect unique OpenAlex author IDs from a list of papers.

    Returns short IDs (e.g. "A5062003303") ordered by the number of
    top-cited papers each author appears on (most appearances first).
    """
    from collections import Counter
    counts = Counter()  # type: Counter[str]
    for paper in papers:
        for authorship in paper.get("authorships", []):
            author = authorship.get("author") or {}
            full_id = author.get("id") or ""
            if full_id:
                short = full_id.rsplit("/", 1)[-1]  # "A5062003303"
                counts[short] += 1
    return [aid for aid, _ in counts.most_common()]


def _fetch_author_details(author_ids: list[str]) -> list[dict]:
    """Batch-fetch author profiles from OpenAlex (up to 50 per request)."""
    results = []
    # OpenAlex supports pipe-separated IDs in a filter, max ~50 per call
    for start in range(0, len(author_ids), 50):
        batch = author_ids[start : start + 50]
        id_filter = "|".join(batch)
        resp = requests.get(
            OPENALEX_BASE + "/authors",
            params={
                "filter": "ids.openalex:" + id_filter,
                "select": "id,display_name,orcid,cited_by_count,summary_stats,last_known_institutions",
                "per_page": 50,
            },
            timeout=30,
        )
        resp.raise_for_status()
        results.extend(resp.json().get("results", []))
    return results


def search_researchers(query: str, top_n: int = 15) -> tuple:
    """Paper-first search: find the most-cited papers, then rank their authors.

    Returns (rows, debug_info).
    """
    papers, debug = _fetch_top_papers(query, n=50)
    if not papers:
        return [], debug

    author_ids = _extract_author_ids(papers)
    if not author_ids:
        return [], debug

    authors_raw = _fetch_author_details(author_ids)

    # Build result rows, sorted by h-index then citation count
    rows = []
    for author in authors_raw:
        institutions = author.get("last_known_institutions") or []
        affiliation = institutions[0]["display_name"] if institutions else ""
        orcid_url = author.get("orcid") or ""
        orcid_id = orcid_url.replace("https://orcid.org/", "") if orcid_url else ""
        h_index = author.get("summary_stats", {}).get("h_index") or 0
        rows.append({
            "Name": author.get("display_name", ""),
            "Affiliation": affiliation,
            "Citations": author.get("cited_by_count", 0),
            "h-index": h_index,
            "OpenAlex": author.get("id", ""),
            "_orcid": orcid_id,
        })

    rows.sort(key=lambda r: (r["h-index"], r["Citations"]), reverse=True)
    return rows[:top_n], debug


# ---------------------------------------------------------------------------
# Email finder — three sources tried in order
# ---------------------------------------------------------------------------

_session = requests.Session()
_session.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
})
_ORCID_HEADERS = {"Accept": "application/json"}

# Lazy-initialized headless Chrome for JS-rendered pages
_browser = None  # type: Optional[webdriver.Chrome]


def _get_browser() -> webdriver.Chrome:
    """Return a shared headless Chrome instance, creating it on first use."""
    global _browser
    if _browser is None:
        opts = ChromeOptions()
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--disable-blink-features=AutomationControlled")
        opts.add_experimental_option("excludeSwitches", ["enable-automation"])
        opts.add_experimental_option("useAutomationExtension", False)
        _browser = webdriver.Chrome(options=opts)
        _browser.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": 'Object.defineProperty(navigator, "webdriver", {get: () => undefined})'},
        )
        _browser.set_page_load_timeout(15)
    return _browser


def _browser_get(url: str, wait: float = 3.0) -> str:
    """Load a URL in headless Chrome and return the rendered page source."""
    try:
        driver = _get_browser()
        driver.get(url)
        import time
        time.sleep(wait)
        return driver.page_source
    except Exception:
        return ""


# Cache institution domains so we only look them up once per affiliation
_institution_domain_cache = {}  # type: dict[str, str]


def _score_email(email: str, name: str) -> int:
    """Higher = more likely to be the researcher's real address."""
    local, _, domain = email.lower().partition("@")
    if domain in _FREE_PROVIDERS:
        return -10
    score = 0
    if domain.endswith(".edu") or domain.endswith(".gov"):
        score += 10
    for part in name.lower().split():
        if len(part) > 2 and part in local:
            score += 5
    return score


def _extract_emails(html: str) -> set:
    """Pull email-shaped strings from raw HTML, minus obvious junk."""
    raw = set(re.findall(r"[\w.+-]+@[\w.-]+\.\w{2,}", html))
    return {
        e for e in raw
        if e.split("@")[1].lower() not in _JUNK_DOMAINS
        and not e.startswith("_")
    }


def _best_candidate(candidates: list, name: str) -> Optional[str]:
    """Given (email, score) pairs, return the best one with score > 0."""
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    best, score = candidates[0]
    return best if score > 0 else None


# --- Source 1: ORCID ---

def _find_email_orcid(orcid_id: str, name: str) -> Optional[str]:
    """Get researcher email from ORCID profile or linked pages."""
    try:
        r = requests.get(
            "https://pub.orcid.org/v3.0/{}/person".format(orcid_id),
            headers=_ORCID_HEADERS,
            timeout=15,
        )
        if r.status_code != 200:
            return None
    except requests.RequestException:
        return None

    data = r.json()

    # Check if ORCID itself has an email (rare but possible)
    for e in data.get("emails", {}).get("email", []):
        addr = e.get("email", "")
        if addr:
            return addr

    # Check biography for embedded email
    bio = data.get("biography") or {}
    bio_text = bio.get("content") or ""
    if bio_text:
        bio_emails = re.findall(r"[\w.+-]+@[\w.-]+\.\w{2,}", bio_text)
        if bio_emails:
            return bio_emails[0]

    # Scrape researcher URLs listed in the ORCID profile
    urls = []
    for u in data.get("researcher-urls", {}).get("researcher-url", []):
        url = u.get("url", {}).get("value", "")
        if url:
            urls.append(url)

    candidates = []
    for url in urls[:3]:
        try:
            r2 = _session.get(url, timeout=10, allow_redirects=True)
            for email in _extract_emails(r2.text):
                candidates.append((email, _score_email(email, name)))
        except requests.RequestException:
            continue

    return _best_candidate(candidates, name)


# --- Source 2: Institution faculty page ---

def _get_institution_domain(affiliation: str) -> str:
    """Look up an institution's email domain via OpenAlex + ROR."""
    if not affiliation:
        return ""
    if affiliation in _institution_domain_cache:
        return _institution_domain_cache[affiliation]

    domain = ""
    try:
        r = requests.get(
            OPENALEX_BASE + "/institutions",
            params={
                "search": affiliation,
                "per_page": 1,
                "select": "id,display_name,ror",
            },
            timeout=10,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
        if results:
            ror_url = results[0].get("ror") or ""
            if ror_url:
                ror_id = ror_url.rsplit("/", 1)[-1]
                r2 = requests.get(
                    "https://api.ror.org/organizations/{}".format(ror_id),
                    timeout=10,
                )
                if r2.status_code == 200:
                    domains = r2.json().get("domains", [])
                    if domains:
                        domain = domains[0]
    except requests.RequestException:
        pass

    _institution_domain_cache[affiliation] = domain
    return domain


def _find_email_institution(name: str, affiliation: str) -> Optional[str]:
    """Search the researcher's institution website for their email.

    Uses Selenium (headless Chrome) to render JavaScript-heavy pages.
    """
    domain = _get_institution_domain(affiliation)
    if not domain:
        return None

    # Try the institution's website search for this person
    homepage = "https://www.{}".format(domain)
    name_parts = [p.lower() for p in name.split() if len(p) > 2]
    last_name = name_parts[-1] if name_parts else ""
    if not last_name:
        return None

    # Strategy: search the institution website, find profile links, scrape for email
    search_urls = [
        "{}/search?q={}".format(homepage, requests.utils.quote(name)),
        "{}/?s={}".format(homepage, requests.utils.quote(name)),
    ]

    for search_url in search_urls:
        try:
            # Use Selenium to render the search page (handles JS-rendered results)
            html = _browser_get(search_url, wait=3.0)
            if not html:
                continue

            soup = BeautifulSoup(html, "lxml")

            # Find links that mention the person's last name
            profile_urls = []
            for a in soup.select("a[href]"):
                href = a.get("href", "")
                text = a.get_text(strip=True).lower()
                if last_name in text or last_name in href.lower():
                    full_url = urljoin(search_url, href)
                    if domain in full_url and full_url not in profile_urls:
                        profile_urls.append(full_url)

            # Scrape profile pages with Selenium (renders JS-hidden emails)
            candidates = []
            for purl in profile_urls[:3]:
                page_html = _browser_get(purl, wait=3.0)
                if not page_html:
                    continue
                for email in _extract_emails(page_html):
                    if domain in email.lower():
                        candidates.append((email, _score_email(email, name)))

            result = _best_candidate(candidates, name)
            if result:
                return result

        except Exception:
            continue

    return None


# --- Source 3: Email pattern construction ---

def _suggest_email_patterns(name: str, affiliation: str) -> list:
    """Construct likely email patterns from the researcher's name and institution domain.

    Returns a list of suggested email addresses (unverified), or empty list
    if the domain can't be determined.
    """
    domain = _get_institution_domain(affiliation)
    if not domain:
        return []

    parts = name.strip().split()
    if len(parts) < 2:
        return []

    first = parts[0].lower()
    last = parts[-1].lower()
    first_initial = first[0] if first else ""

    # Remove non-alpha characters (hyphens, apostrophes, etc.)
    first_clean = re.sub(r"[^a-z]", "", first)
    last_clean = re.sub(r"[^a-z]", "", last)
    initial_clean = first_clean[0] if first_clean else ""

    if not first_clean or not last_clean:
        return []

    patterns = [
        "{}.{}@{}".format(first_clean, last_clean, domain),
        "{}{}@{}".format(initial_clean, last_clean, domain),
        "{}_{}@{}".format(first_clean, last_clean, domain),
    ]
    return patterns


# --- Main dispatcher ---

def find_email(name: str, affiliation: str, orcid_id: str = "") -> tuple:
    """Find a researcher's email, trying three sources in order.

    Returns (email_or_empty, source_label, debug_dict).
    """
    debug = {"orcid": "skipped", "institution": "skipped", "pattern": "skipped"}

    # Source 1: ORCID
    if orcid_id:
        result = _find_email_orcid(orcid_id, name)
        debug["orcid"] = "found" if result else "no email"
        if result:
            return result, "ORCID", debug
    else:
        debug["orcid"] = "no ID"

    # Source 2: Institution faculty page
    result = _find_email_institution(name, affiliation)
    debug["institution"] = "found" if result else "no email"
    if result:
        return result, "Institution", debug

    # Source 3: Email pattern construction (unverified suggestions)
    suggestions = _suggest_email_patterns(name, affiliation)
    if suggestions:
        debug["pattern"] = "{} suggestions".format(len(suggestions))
        # Return comma-separated suggestions
        return ", ".join(suggestions), "Suggested (unverified)", debug
    else:
        debug["pattern"] = "no domain"

    return "", "Not found", debug


# ---------------------------------------------------------------------------
# Email generation
# ---------------------------------------------------------------------------

def _fetch_recent_papers(openalex_id: str, n: int = 3) -> list:
    """Fetch a researcher's most recent papers from OpenAlex."""
    short_id = openalex_id.rsplit("/", 1)[-1] if "/" in openalex_id else openalex_id
    try:
        r = requests.get(
            OPENALEX_BASE + "/works",
            params={
                "filter": "author.id:{}".format(short_id),
                "sort": "publication_date:desc",
                "per_page": n,
                "select": "title,publication_date,cited_by_count",
            },
            timeout=15,
        )
        r.raise_for_status()
        return [
            {"title": w.get("title", ""), "year": (w.get("publication_date") or "")[:4]}
            for w in r.json().get("results", [])
            if w.get("title")
        ]
    except requests.RequestException:
        return []


def _generate_outreach_email(
    name: str, affiliation: str, field: str, recent_papers: list
) -> str:
    """Use Claude to draft a personalized outreach email for a researcher."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return "(No API key — cannot generate email)"

    papers_text = ""
    if recent_papers:
        papers_text = "Their recent papers include:\n"
        for p in recent_papers:
            papers_text += '- "{}" ({})\n'.format(p["title"], p["year"])

    prompt = (
        "Write a short, personalized outreach email to {name}, a researcher at "
        "{affiliation} who works in {field}.\n\n"
        "{papers}"
        "\n"
        "The email is from the Tuva team. Tuva is an AI research copilot designed "
        "for scientists — it helps with literature review, experiment design, data "
        "analysis, and writing. Explain how Tuva could specifically help their work "
        "based on their research area.\n\n"
        "Requirements:\n"
        "- 150-200 words\n"
        "- Reference their specific research area and at least one of their papers\n"
        "- Mention a concrete use case relevant to their field\n"
        "- Professional but friendly tone\n"
        "- Include a subject line (first line, prefixed with 'Subject: ')\n"
        "- Start with 'Dear Professor {last_name},' as the greeting\n"
        "- Sign off as 'The Tuva Team'\n"
        "- Do NOT make up facts about Tuva beyond what's stated above\n"
    ).format(
        name=name, affiliation=affiliation, field=field, papers=papers_text,
        last_name=name.strip().split()[-1] if name.strip() else name,
    )

    client = anthropic.Anthropic(api_key=api_key)
    try:
        resp = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text
    except Exception as exc:
        return "(Error generating email: {})".format(exc)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Tuva Outreach Assistant",
    page_icon=":mag:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom styling ---
st.markdown("""
<style>
/* Force light theme colors */
.stApp { background-color: #e8f5e9; }
.stApp, .stApp * { color-scheme: light !important; }
.stApp p, .stApp span, .stApp label, .stApp div, .stApp li {
    color: #1a1a1a !important;
}
.stApp .stMarkdown, .stApp .stCaption, .stApp .stInfo p {
    color: #1a1a1a !important;
}
.stTabs [data-baseweb="tab"] {
    color: #1a1a1a !important;
}
/* Top header bar - white */
header[data-testid="stHeader"] {
    background-color: #ffffff !important;
}
/* Dark green buttons */
.stButton > button, .stButton > button span, .stButton > button p {
    background-color: #2e7d32 !important;
    color: #ffffff !important;
    border: none !important;
}
.stButton > button:hover {
    background-color: #1b5e20 !important;
}
.stFormSubmitButton > button, .stFormSubmitButton > button span, .stFormSubmitButton > button p {
    background-color: #2e7d32 !important;
    color: #ffffff !important;
    border: none !important;
}
.stFormSubmitButton > button:hover {
    background-color: #1b5e20 !important;
}
/* Input fields - white with dark green text */
.stTextInput input {
    background-color: #ffffff !important;
    color: #2e7d32 !important;
}
.stNumberInput input {
    background-color: #ffffff !important;
    color: #2e7d32 !important;
}
/* Checkboxes - dark green accent */
.stCheckbox span[data-testid="stCheckboxLabel"]::before {
    border-color: #2e7d32 !important;
}
.stCheckbox input:checked + span[data-testid="stCheckboxLabel"]::before {
    background-color: #2e7d32 !important;
    border-color: #2e7d32 !important;
}
/* Generated email text areas - white with dark green text */
.stTextArea textarea, .stTextArea textarea * {
    background-color: #ffffff !important;
    color: #2e7d32 !important;
}
/* Table grid lines */
div[data-testid="stHorizontalBlock"] {
    border-bottom: 1px solid #a5d6a7;
}
div[data-testid="column"] {
    border-right: 1px solid #c8e6c9;
    padding: 6px 4px;
}
div[data-testid="column"]:last-child {
    border-right: none;
}
/* Title - dark green and centered */
h1 {
    color: #2e7d32 !important;
    text-align: center !important;
}
/* Metric cards */
.metric-card {
    background-color: #ffffff;
    border-radius: 12px;
    padding: 24px 16px;
    text-align: center;
    border: 1px solid #c8e6c9;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}
.metric-card .metric-number {
    font-size: 2.5rem;
    font-weight: 700;
    color: #1a1a1a;
    line-height: 1.2;
}
.metric-card .metric-label {
    font-size: 0.9rem;
    color: #555 !important;
    margin-top: 4px;
}
.metric-card .metric-subtitle {
    font-size: 0.7rem;
    color: #999 !important;
    margin-top: 4px;
    font-style: italic;
}
.metric-card.metric-disabled {
    opacity: 0.45;
    background-color: #f5f5f5;
}
</style>
""", unsafe_allow_html=True)

st.title("Tuva Outreach Assistant")

with st.sidebar:
    show_debug = st.checkbox("Show technical details", value=False)

tab_search, tab_emails, tab_metrics = st.tabs(["Find Researchers", "Generated Messages", "Metrics"])

# ======================================================================
# Tab 1 — Find Researchers
# ======================================================================
with tab_search:
    with st.form("search_form", clear_on_submit=False):
        query = st.text_input(
            "Research field",
            placeholder='e.g. "computational biology", "quantum computing"',
        )
        num_researchers = st.number_input(
            "Number of researchers to return",
            min_value=1,
            max_value=50,
            value=15,
            step=5,
        )
        submitted = st.form_submit_button("Search", type="primary")

    if submitted and query:
        # Clear previous results
        for key in ["results_rows", "results_df", "debug_info", "email_debug",
                     "generated_emails", "recent_papers_cache"]:
            st.session_state.pop(key, None)
        # Clear old selection keys
        st.session_state["selected_set"] = set()
        for key in list(st.session_state.keys()):
            if key.startswith("sel_"):
                del st.session_state[key]

        st.session_state["search_count"] = st.session_state.get("search_count", 0) + 1

        with st.spinner('Searching for "{}" \u2026'.format(query)):
            try:
                rows, debug = search_researchers(query, top_n=num_researchers)
            except requests.RequestException as exc:
                st.error("API error: {}".format(exc))
                st.stop()

        st.session_state["debug_info"] = debug
        st.session_state["debug_query"] = query

        if not rows:
            st.warning("No results found.")
            st.stop()

        # --- Look up emails + recent papers with progress bar ---
        progress = st.progress(0, text="Finding emails \u2026")
        email_debug_rows = []
        papers_cache = {}
        for i, row in enumerate(rows):
            progress.progress(
                (i + 1) / len(rows),
                text="Finding email for {} ({}/{}) \u2026".format(row["Name"], i + 1, len(rows)),
            )
            email, source, edebug = find_email(row["Name"], row["Affiliation"], row.get("_orcid", ""))
            row["Email"] = email
            row["Source"] = source
            # Fetch one recent paper for the summary line
            papers = _fetch_recent_papers(row.get("OpenAlex", ""), n=3)
            papers_cache[row["Name"]] = papers
            email_debug_rows.append({
                "Name": row["Name"],
                "ORCID": edebug.get("orcid", "?"),
                "Institution": edebug.get("institution", "?"),
                "Pattern": edebug.get("pattern", "?"),
                "Result": source,
            })
        progress.empty()

        st.session_state["results_rows"] = rows
        st.session_state["recent_papers_cache"] = papers_cache
        df = pd.DataFrame(rows)
        df = df[["Name", "Affiliation", "Citations", "h-index", "Email", "Source", "OpenAlex"]]
        st.session_state["results_df"] = df
        st.session_state["email_debug"] = email_debug_rows

    # --- Debug panels (only shown when sidebar toggle is on) ---
    if show_debug:
        if "debug_info" in st.session_state:
            debug = st.session_state["debug_info"]
            with st.expander(
                "Search #{} for \"{}\" \u2014 debug".format(
                    st.session_state.get("search_count", "?"),
                    st.session_state.get("debug_query", "?"),
                ),
                expanded=False,
            ):
                st.code(debug.get("url", "N/A"), language=None)
                cols = st.columns(4)
                cols[0].metric("OpenAlex total", debug.get("total_results", "?"))
                cols[1].metric("Pass 1 kept", debug.get("kept_pass1", "?"))
                cols[2].metric("Pass 2 rescued", debug.get("rescued_pass2", "?"))
                cols[3].metric("Discarded", debug.get("discarded", "?"))

                kept = debug.get("kept_titles", [])
                if kept:
                    st.write("**Kept by keyword filter:**")
                    for title in kept:
                        st.write("- {}".format((title or "?")[:90]))

                rescued = debug.get("rescued_titles", [])
                if rescued:
                    st.write("**Rescued by Claude:**")
                    for entry in rescued:
                        st.write("- {}".format(entry[:120]))

                discarded_list = debug.get("discarded_titles", [])
                if discarded_list:
                    st.write("**Discarded:**")
                    for entry in discarded_list:
                        st.write("- ~~{}~~".format(entry[:120]))

        if "email_debug" in st.session_state:
            with st.expander("Email source details", expanded=False):
                st.dataframe(
                    pd.DataFrame(st.session_state["email_debug"]),
                    use_container_width=True,
                    hide_index=True,
                )

    # --- Results as table with selection ---
    if "results_rows" in st.session_state:
        rows = st.session_state["results_rows"]
        papers_cache = st.session_state.get("recent_papers_cache", {})
        search_field = st.session_state.get("debug_query", "research")

        # Initialise selection tracking set (indices of selected rows)
        if "selected_set" not in st.session_state:
            st.session_state["selected_set"] = set()

        def _on_checkbox_change(idx):
            """Sync a manual checkbox toggle into the tracking set."""
            if st.session_state.get("sel_{}".format(idx)):
                st.session_state["selected_set"].add(idx)
            else:
                st.session_state["selected_set"].discard(idx)

        def _select_all():
            for j, r in enumerate(st.session_state.get("results_rows", [])):
                if r.get("Email"):
                    st.session_state["selected_set"].add(j)
                    st.session_state["sel_{}".format(j)] = True

        def _deselect_all():
            st.session_state["selected_set"] = set()
            for j in range(len(st.session_state.get("results_rows", []))):
                st.session_state["sel_{}".format(j)] = False

        sel = st.session_state["selected_set"]
        selected_indices = [i for i in range(len(rows)) if i in sel and rows[i].get("Email")]
        n_selected = len(selected_indices)

        # Spacing between search bar and table
        st.markdown("")
        st.markdown("")

        # Placeholder for progress bar (above table)
        progress_slot = st.empty()

        # --- Table header ---
        hdr = st.columns([0.3, 2.5, 2.5, 0.8, 1, 3])
        hdr[0].markdown("**\u2610**")
        hdr[1].markdown("**Name**")
        hdr[2].markdown("**Institution**")
        hdr[3].markdown("**h-index**")
        hdr[4].markdown("**Citations**")
        hdr[5].markdown("**Email**")

        # --- Table rows ---
        for i, row in enumerate(rows):
            email_val = row.get("Email", "")
            has_email = bool(email_val)
            c_sel, c_name, c_inst, c_h, c_cit, c_email = st.columns([0.3, 2.5, 2.5, 0.8, 1, 3])
            c_sel.checkbox(
                "sel", value=i in sel and has_email, key="sel_{}".format(i),
                disabled=not has_email, label_visibility="collapsed",
                on_change=_on_checkbox_change, args=(i,),
            )
            c_name.write(row["Name"])
            affiliation = row.get("Affiliation", "")
            c_inst.write(affiliation if affiliation else "Not found")
            c_h.write(str(row.get("h-index", 0)))
            c_cit.write("{:,}".format(row.get("Citations", 0)))
            if has_email:
                c_email.write(email_val)
            else:
                c_email.write("Not found")

        # --- Toolbar below table ---
        st.markdown("")
        toolbar = st.container()
        toolbar.markdown(
            '<style>div[data-testid="stVerticalBlock"]:has(> div.toolbar-marker) '
            'div[data-testid="stHorizontalBlock"] { border-bottom: none !important; }</style>'
            '<div class="toolbar-marker"></div>',
            unsafe_allow_html=True,
        )
        tool_cols = toolbar.columns([2, 3, 1, 1])
        generate_clicked = tool_cols[0].button(
            "Generate emails ({})".format(n_selected),
            type="primary",
            disabled=n_selected == 0,
            use_container_width=True,
        )
        tool_cols[1].caption("{} of {} selected".format(n_selected, len(rows)))
        tool_cols[2].button("Select all", key="sa_t1", on_click=_select_all)
        tool_cols[3].button("Deselect all", key="da_t1", on_click=_deselect_all)

        # --- Bulk generate for selected (progress bar at top of table) ---
        if generate_clicked:
            selected_rows = [rows[i] for i in selected_indices]
            new_generated = {}
            progress = progress_slot.progress(0, text="Generating emails \u2026")
            for j, row in enumerate(selected_rows):
                progress.progress(
                    (j + 1) / len(selected_rows),
                    text="Drafting email for {} ({}/{}) \u2026".format(
                        row["Name"], j + 1, len(selected_rows)
                    ),
                )
                papers = papers_cache.get(row["Name"], [])
                draft = _generate_outreach_email(
                    row["Name"], row["Affiliation"], search_field, papers
                )
                new_generated[row["Name"]] = {
                    "email": row.get("Email", ""),
                    "draft": draft,
                    "field": search_field,
                }
            progress_slot.empty()
            gen = st.session_state.get("generated_emails", {})
            gen.update(new_generated)
            st.session_state["generated_emails"] = gen
            st.rerun()


# ======================================================================
# Tab 2 — Generated Messages
# ======================================================================
with tab_emails:
    generated = st.session_state.get("generated_emails", {})
    if not generated:
        st.info("No messages generated yet. Use the Find Researchers tab to search and generate outreach emails.")
    else:
        # --- Toolbar ---
        tool_cols = st.columns([4, 2])
        tool_cols[0].subheader("{} message{} generated".format(
            len(generated), "" if len(generated) == 1 else "s"
        ))

        # Export to CSV
        csv_rows = []
        for name, item in generated.items():
            csv_rows.append({
                "Name": name,
                "Email": item["email"],
                "Message": item["draft"],
            })
        csv_df = pd.DataFrame(csv_rows)
        tool_cols[1].download_button(
            "Export all to CSV",
            data=csv_df.to_csv(index=False),
            file_name="outreach_emails.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.divider()

        # --- Expandable message cards ---
        rows = st.session_state.get("results_rows", [])
        rows_by_name = {r["Name"]: r for r in rows}

        for name, item in generated.items():
            row = rows_by_name.get(name, {})
            with st.expander(name):
                info_cols = st.columns(2)
                info_cols[0].markdown("**Affiliation:** {}".format(
                    row.get("Affiliation", "N/A")
                ))
                info_cols[1].markdown("**Email:** {}".format(item["email"]))

                st.text_area(
                    "Message",
                    value=item["draft"],
                    height=220,
                    key="msg_{}".format(name),
                    label_visibility="collapsed",
                )


# ======================================================================
# Tab 3 — Metrics
# ======================================================================
with tab_metrics:
    generated = st.session_state.get("generated_emails", {})

    # Build field breakdown from generated emails
    field_counts = {}  # type: dict[str, int]
    for name, item in generated.items():
        field = item.get("field", "Unknown")
        field_counts[field] = field_counts.get(field, 0) + 1

    total_generated = len(generated)

    st.subheader("Campaign Metrics")
    st.caption("Track your outreach campaign performance")

    # --- Four metric cards in a row ---
    m1, m2, m3, m4 = st.columns(4)

    # Card 1: Emails Generated (real data)
    with m1:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-number">{}</div>'
            '<div class="metric-label">Emails Generated</div>'
            '<div class="metric-subtitle">Will not be tracked in live version</div>'
            '</div>'.format(total_generated),
            unsafe_allow_html=True,
        )
        with st.expander("Breakdown by field"):
            if field_counts:
                for field, count in sorted(field_counts.items(), key=lambda x: x[1], reverse=True):
                    st.write("{}: **{}**".format(field, count))
            else:
                st.caption("No emails generated yet")

    # Card 2: Emails Sent (placeholder)
    with m2:
        st.markdown(
            '<div class="metric-card metric-disabled">'
            '<div class="metric-number">0</div>'
            '<div class="metric-label">Emails Sent</div>'
            '<div class="metric-subtitle">Requires email sending integration</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Breakdown by field"):
            st.caption("No data yet")

    # Card 3: Emails Opened (placeholder)
    with m3:
        st.markdown(
            '<div class="metric-card metric-disabled">'
            '<div class="metric-number">0</div>'
            '<div class="metric-label">Emails Opened</div>'
            '<div class="metric-subtitle">Requires email sending integration</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Breakdown by field"):
            st.caption("No data yet")

    # Card 4: Emails Replied To (placeholder)
    with m4:
        st.markdown(
            '<div class="metric-card metric-disabled">'
            '<div class="metric-number">0</div>'
            '<div class="metric-label">Emails Replied To</div>'
            '<div class="metric-subtitle">Requires email sending integration</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Breakdown by field"):
            st.caption("No data yet")

    st.markdown("")
    st.info(
        "Email tracking (sent, opened, replied) will be available "
        "when the sending feature is enabled.",
        icon="\u2139\ufe0f",
    )
