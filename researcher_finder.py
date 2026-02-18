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
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Researcher Finder", page_icon=":mag:", layout="wide")
st.title("Researcher Finder")
st.caption("Powered by OpenAlex")

with st.form("search_form", clear_on_submit=False):
    query = st.text_input(
        "Research field",
        placeholder='e.g. "computational biology", "quantum computing"',
    )
    submitted = st.form_submit_button("Search", type="primary")

if submitted and query:
    # Clear any previous results so nothing leaks between searches
    st.session_state.pop("results_df", None)
    st.session_state.pop("debug_info", None)
    st.session_state.pop("email_debug", None)

    # Increment search counter
    st.session_state["search_count"] = st.session_state.get("search_count", 0) + 1

    with st.spinner('Searching for "{}" \u2026'.format(query)):
        try:
            rows, debug = search_researchers(query)
        except requests.RequestException as exc:
            st.error("API error: {}".format(exc))
            st.stop()

    # Store debug info for display
    st.session_state["debug_info"] = debug
    st.session_state["debug_query"] = query

    if not rows:
        st.warning("No results found.")
        st.stop()

    # --- Look up emails one-by-one with a progress bar ---
    progress = st.progress(0, text="Finding emails \u2026")
    email_debug_rows = []
    for i, row in enumerate(rows):
        progress.progress(
            (i + 1) / len(rows),
            text="Finding email for {} ({}/{}) \u2026".format(row["Name"], i + 1, len(rows)),
        )
        email, source, edebug = find_email(row["Name"], row["Affiliation"], row.get("_orcid", ""))
        row["Email"] = email
        row["Source"] = source
        email_debug_rows.append({
            "Name": row["Name"],
            "ORCID": edebug.get("orcid", "?"),
            "Institution": edebug.get("institution", "?"),
            "Pattern": edebug.get("pattern", "?"),
            "Result": source,
        })
    progress.empty()

    df = pd.DataFrame(rows)
    # Drop internal column, reorder
    df = df[["Name", "Affiliation", "Citations", "h-index", "Email", "Source", "OpenAlex"]]
    st.session_state["results_df"] = df
    st.session_state["email_debug"] = email_debug_rows

# --- Debug panel ---
if "debug_info" in st.session_state:
    debug = st.session_state["debug_info"]
    with st.expander(
        "DEBUG: Search #{} for \"{}\"".format(
            st.session_state.get("search_count", "?"),
            st.session_state.get("debug_query", "?"),
        ),
        expanded=True,
    ):
        st.code(debug.get("url", "N/A"), language=None)
        cols = st.columns(4)
        cols[0].metric("OpenAlex total", debug.get("total_results", "?"))
        cols[1].metric("Pass 1 kept", debug.get("kept_pass1", "?"))
        cols[2].metric("Pass 2 rescued", debug.get("rescued_pass2", "?"))
        cols[3].metric("Discarded", debug.get("discarded", "?"))

        st.write("**First 3 papers used:**")
        for i, title in enumerate(debug.get("first_3", []), 1):
            st.write("{}. {}".format(i, title))

        kept = debug.get("kept_titles", [])
        if kept:
            st.write("**Kept by keyword filter:**")
            for title in kept:
                st.write("- {} {}".format(chr(10003), (title or "?")[:90]))

        rescued = debug.get("rescued_titles", [])
        if rescued:
            st.write("**Rescued by Claude:**")
            for entry in rescued:
                st.write("- {} {}".format(chr(8617), entry[:120]))

        discarded_list = debug.get("discarded_titles", [])
        if discarded_list:
            st.write("**Discarded:**")
            for entry in discarded_list:
                st.write("- {} ~~{}~~".format(chr(10007), entry[:120]))

# --- Email source debug table ---
if "email_debug" in st.session_state:
    with st.expander("Email source details", expanded=False):
        st.dataframe(
            pd.DataFrame(st.session_state["email_debug"]),
            use_container_width=True,
            hide_index=True,
        )

# Display results (persists across reruns until next search clears them)
if "results_df" in st.session_state:
    st.dataframe(
        st.session_state["results_df"],
        use_container_width=True,
        hide_index=True,
        column_config={
            "OpenAlex": st.column_config.LinkColumn("OpenAlex", display_text="Profile"),
        },
    )
