# Researcher Finder

Find top-cited researchers in any field using OpenAlex, with email discovery via ORCID.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Add your Anthropic API key to the `.env` file in this folder:

```
ANTHROPIC_API_KEY=sk-ant-...
```

The app uses Claude to improve search relevance. Without a key, it still works but skips the AI-powered relevance filter.

## Run

```bash
python3 -m streamlit run researcher_finder.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).
