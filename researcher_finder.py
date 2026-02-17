"""
Researcher Finder – find top-cited researchers via OpenAlex.

    streamlit run researcher_finder.py
"""

import re
import time
from typing import Optional
from urllib.parse import parse_qs, urlparse

import requests
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup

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

def _fetch_top_papers(query: str, n: int = 50) -> list[dict]:
    """Fetch the *n* most-cited papers matching *query*."""
    resp = requests.get(
        OPENALEX_BASE + "/works",
        params={
            "search": query,
            "sort": "cited_by_count:desc",
            "per_page": min(n, 200),
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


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


def search_researchers(query: str, top_n: int = 15) -> list[dict]:
    """Paper-first search: find the most-cited papers, then rank their authors.

    1. Fetch top 50 most-cited papers matching *query*.
    2. Extract unique author IDs from those papers.
    3. Batch-fetch full author profiles from OpenAlex.
    4. Sort by h-index (descending) and return the top *top_n*.
    """
    papers = _fetch_top_papers(query, n=50)
    if not papers:
        return []

    author_ids = _extract_author_ids(papers)
    if not author_ids:
        return []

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
    return rows[:top_n]


# ---------------------------------------------------------------------------
# Email finder — ORCID (primary) + DuckDuckGo (fallback)
# ---------------------------------------------------------------------------

_session = requests.Session()
_session.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
})
_ORCID_HEADERS = {"Accept": "application/json"}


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


def _find_email_orcid(orcid_id: str, name: str) -> Optional[str]:
    """Get researcher URLs from ORCID profile, scrape those pages for email."""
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


def _find_email_ddg(name: str, affiliation: str) -> Optional[str]:
    """Fallback: search DuckDuckGo, scrape top results for an email."""
    query = "{} {} email".format(name, affiliation)
    try:
        r = _session.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=15,
        )
        # DDG returns 202 when rate-limiting
        if r.status_code != 200:
            return None
    except requests.RequestException:
        return None

    soup = BeautifulSoup(r.text, "lxml")

    urls = []
    for a in soup.select("a.result__a"):
        href = a.get("href", "")
        if "uddg=" in href:
            real = parse_qs(urlparse(href).query).get("uddg", [""])[0]
            if real and "duckduckgo" not in real:
                urls.append(real)

    candidates = []
    for url in urls[:3]:
        try:
            r2 = _session.get(url, timeout=10)
            for email in _extract_emails(r2.text):
                candidates.append((email, _score_email(email, name)))
        except requests.RequestException:
            continue

    return _best_candidate(candidates, name)


def find_email(name: str, affiliation: str, orcid_id: str = "") -> Optional[str]:
    """Find a researcher's email. Try ORCID first, fall back to DuckDuckGo."""
    # 1. Try ORCID (reliable, no rate limits)
    if orcid_id:
        result = _find_email_orcid(orcid_id, name)
        if result:
            return result

    # 2. Fall back to DuckDuckGo (may be rate-limited)
    return _find_email_ddg(name, affiliation)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Researcher Finder", page_icon=":mag:", layout="wide")
st.title("Researcher Finder")
st.caption("Powered by OpenAlex")

query = st.text_input(
    "Research field",
    placeholder='e.g. "computational biology", "quantum computing"',
)

if st.button("Search", type="primary") and query:
    with st.spinner('Searching for "{}" \u2026'.format(query)):
        try:
            rows = search_researchers(query)
        except requests.RequestException as exc:
            st.error("API error: {}".format(exc))
            st.stop()

    if not rows:
        st.warning("No results found.")
        st.stop()

    # --- Look up emails one-by-one with a progress bar ---
    progress = st.progress(0, text="Finding emails \u2026")
    for i, row in enumerate(rows):
        progress.progress(
            (i + 1) / len(rows),
            text="Finding email for {} ({}/{}) \u2026".format(row["Name"], i + 1, len(rows)),
        )
        email = find_email(row["Name"], row["Affiliation"], row.get("_orcid", ""))
        row["Email"] = email or ""
        if i < len(rows) - 1:
            time.sleep(1)
    progress.empty()

    df = pd.DataFrame(rows)
    # Drop internal column, reorder
    df = df[["Name", "Affiliation", "Citations", "h-index", "Email", "OpenAlex"]]
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "OpenAlex": st.column_config.LinkColumn("OpenAlex", display_text="Profile"),
        },
    )
