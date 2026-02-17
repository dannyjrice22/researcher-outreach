"""
Researcher Finder – find top-cited researchers via OpenAlex.

    streamlit run researcher_finder.py
"""

import os
import re
import time
from typing import Optional
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
load_dotenv()

import anthropic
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
    st.session_state["results_df"] = df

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
