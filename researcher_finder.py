import time
from typing import Dict, Optional

import requests
import streamlit as st

API_BASE = "https://api.semanticscholar.org/graph/v1"
REQUEST_DELAY = 3  # seconds between API calls


class RateLimitError(Exception):
    pass


def api_get(url: str, params: Optional[dict] = None) -> dict:
    """Make a GET request to Semantic Scholar with rate-limit detection."""
    resp = requests.get(url, params=params, timeout=30)
    if resp.status_code == 429:
        raise RateLimitError()
    resp.raise_for_status()
    return resp.json()


def search_top_researchers(field: str, progress_callback=None):
    """Find the top 5 most-cited researchers in a field.

    Strategy:
      1. Pull highly-cited papers in the field.
      2. Tally total citations per unique author across those papers.
      3. Fetch full author profiles for the top 5.
    """
    # Step 1 — fetch top papers sorted by citation count
    if progress_callback:
        progress_callback("Searching for highly-cited papers...")

    papers = api_get(
        f"{API_BASE}/paper/search",
        params={
            "query": field,
            "fields": "title,authors,citationCount,year",
            "limit": 100,
            "sort": "citationCount:desc",
        },
    )

    if not papers.get("data"):
        return []

    # Step 2 — aggregate citations per author
    author_citations: Dict[str, int] = {}
    for paper in papers["data"]:
        count = paper.get("citationCount", 0) or 0
        for author in paper.get("authors") or []:
            aid = author.get("authorId")
            if aid:
                author_citations[aid] = author_citations.get(aid, 0) + count

    top_author_ids = sorted(author_citations, key=author_citations.get, reverse=True)[
        :5
    ]

    # Step 3 — fetch full profiles with delays between requests
    researchers = []
    for i, author_id in enumerate(top_author_ids):
        if progress_callback:
            progress_callback(
                f"Fetching author {i + 1}/5 (waiting {REQUEST_DELAY}s between requests)..."
            )
        if i > 0:
            time.sleep(REQUEST_DELAY)

        author = api_get(
            f"{API_BASE}/author/{author_id}",
            params={
                "fields": "name,affiliations,hIndex,citationCount,paperCount,url,papers,papers.title,papers.year,papers.citationCount"
            },
        )

        recent_papers = sorted(
            (p for p in (author.get("papers") or []) if p.get("year")),
            key=lambda p: p["year"],
            reverse=True,
        )[:5]

        researchers.append(
            {
                "name": author.get("name", "Unknown"),
                "affiliations": author.get("affiliations") or [],
                "hIndex": author.get("hIndex"),
                "citationCount": author.get("citationCount"),
                "paperCount": author.get("paperCount"),
                "url": author.get("url", ""),
                "recentPapers": recent_papers,
            }
        )

    return researchers


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="Researcher Finder", page_icon=":mag:", layout="wide")
st.title("Researcher Finder")
st.caption("Powered by the Semantic Scholar Academic Graph API")

field = st.text_input(
    "Enter a research field",
    placeholder='e.g. "large language models", "CRISPR gene editing"',
)

if st.button("Search", type="primary") and field:
    status = st.status(f'Searching for top researchers in "{field}"...', expanded=True)

    try:
        researchers = search_top_researchers(
            field, progress_callback=lambda msg: status.update(label=msg)
        )
    except RateLimitError:
        status.update(label="Rate limited", state="error")
        st.error(
            "**Rate limited — try again in 5 minutes.**\n\n"
            "The Semantic Scholar API limits unauthenticated requests. "
            "Wait a bit and retry, or add an API key for higher limits."
        )
        st.stop()
    except requests.HTTPError as exc:
        status.update(label="API error", state="error")
        st.error(f"Semantic Scholar API error: {exc}")
        st.stop()

    if not researchers:
        status.update(label="No results", state="error")
        st.warning("No researchers found. Try a different search term.")
        st.stop()

    status.update(label="Done!", state="complete")

    for rank, r in enumerate(researchers, 1):
        affiliation = ", ".join(r["affiliations"]) if r["affiliations"] else "N/A"

        with st.container(border=True):
            col_rank, col_info = st.columns([0.08, 0.92])
            with col_rank:
                st.markdown(f"### #{rank}")
            with col_info:
                name_link = f"[{r['name']}]({r['url']})" if r["url"] else r["name"]
                st.markdown(f"### {name_link}")
                st.markdown(f"**{affiliation}**")

            m1, m2, m3 = st.columns(3)
            m1.metric("h-index", r["hIndex"] if r["hIndex"] is not None else "N/A")
            m2.metric(
                "Citations",
                f"{r['citationCount']:,}" if r["citationCount"] is not None else "N/A",
            )
            m3.metric(
                "Papers",
                f"{r['paperCount']:,}" if r["paperCount"] is not None else "N/A",
            )

            if r["recentPapers"]:
                with st.expander("Recent papers"):
                    for p in r["recentPapers"]:
                        cites = p.get("citationCount")
                        cite_str = f" — {cites:,} citations" if cites else ""
                        st.markdown(
                            f"- **{p.get('title', 'Untitled')}** ({p.get('year', '?')}){cite_str}"
                        )
