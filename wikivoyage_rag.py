"""
wikivoyage_rag.py — Retrieval-Augmented Generation using Wikivoyage
 
Pipeline:
  1. Fetch travel guide article from Wikivoyage API
  2. Clean HTML → plain text
  3. Chunk text into 800-1000 character segments
  4. Build TF-IDF vectors with scikit-learn
  5. Semantic search: find top-k chunks relevant to a user query
 
This module is used by the AI agent to ground itinerary suggestions
in real travel guide content.
"""
 
import re
import html
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
 
# ── Config ────────────────────────────────────────────────────────────────────
 
WIKIVOYAGE_API = "https://en.wikivoyage.org/w/api.php"
USER_AGENT = "TripPlannerAI/1.0 (Infosys Springboard Capstone; contact: student@example.com)"
HEADERS = {"User-Agent": USER_AGENT}
 
CHUNK_SIZE = 900       # target characters per chunk
CHUNK_OVERLAP = 100    # characters of overlap between chunks
 
 
# ── Step 1: Fetch Wikivoyage article ─────────────────────────────────────────
 
@st.cache_data(ttl=86400, show_spinner=False)   # cache for 24 hours
def fetch_wikivoyage_article(city: str) -> dict | None:
    """
    Fetch a Wikivoyage travel guide for the given city.
 
    Returns dict with keys: title, url, raw_html
    Returns None if article not found.
    """
    # First, search for the article title
    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": city,
        "srnamespace": 0,
        "srlimit": 1,
        "format": "json",
    }
 
    try:
        resp = requests.get(WIKIVOYAGE_API, params=search_params, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        search_results = resp.json().get("query", {}).get("search", [])
 
        if not search_results:
            return None
 
        title = search_results[0]["title"]
 
        # Now fetch the full article HTML
        content_params = {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
        }
 
        resp2 = requests.get(WIKIVOYAGE_API, params=content_params, headers=HEADERS, timeout=15)
        resp2.raise_for_status()
        parse_data = resp2.json().get("parse", {})
 
        raw_html = parse_data.get("text", {}).get("*", "")
        if not raw_html:
            return None
 
        return {
            "title": title,
            "url": f"https://en.wikivoyage.org/wiki/{title.replace(' ', '_')}",
            "raw_html": raw_html,
        }
 
    except requests.RequestException as e:
        print(f"[Wikivoyage] Fetch error: {e}")
        return None
 
 
# ── Step 2: Clean HTML → plain text ──────────────────────────────────────────
 
def clean_html(raw_html: str) -> str:
    """
    Strip HTML tags and decode HTML entities to get clean plain text.
 
    Steps:
      - Remove <script> and <style> blocks entirely
      - Strip all remaining HTML tags
      - Decode HTML entities (e.g. &amp; → &)
      - Collapse multiple whitespace/newlines
    """
    # Remove script and style blocks
    text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", "", raw_html, flags=re.DOTALL | re.IGNORECASE)
 
    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
 
    # Replace block-level tags with newlines so paragraphs stay separated
    block_tags = r"<(p|div|h[1-6]|li|br|tr|blockquote)[^>]*>"
    text = re.sub(block_tags, "\n", text, flags=re.IGNORECASE)
 
    # Strip all remaining tags
    text = re.sub(r"<[^>]+>", "", text)
 
    # Decode HTML entities (e.g. &amp; &nbsp; &lt;)
    text = html.unescape(text)
 
    # Collapse multiple blank lines and strip leading/trailing whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = text.strip()
 
    return text
 
 
# ── Step 3: Chunk text ────────────────────────────────────────────────────────
 
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split plain text into overlapping chunks of ~chunk_size characters.
 
    Overlap ensures that sentences cut at a boundary appear in both
    neighbouring chunks, so context is not lost.
 
    Returns a list of text strings.
    """
    if not text:
        return []
 
    chunks = []
    start = 0
    text_len = len(text)
 
    while start < text_len:
        end = start + chunk_size
 
        # If we're not at the end, try to break at a sentence boundary
        if end < text_len:
            # Look for ". " or "\n" near the end of the chunk
            boundary = text.rfind(". ", start, end)
            if boundary == -1:
                boundary = text.rfind("\n", start, end)
            if boundary != -1 and boundary > start:
                end = boundary + 1   # include the period
 
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
 
        # Move forward by chunk_size minus overlap
        start += chunk_size - overlap
 
    return chunks
 
 
# ── Step 4: Build TF-IDF index ───────────────────────────────────────────────
 
def build_tfidf_index(chunks: list[str]) -> tuple:
    """
    Build a TF-IDF matrix from the list of text chunks.
 
    TF-IDF (Term Frequency-Inverse Document Frequency) turns each chunk
    into a numeric vector. Chunks with similar words will have similar vectors.
 
    Returns:
        vectorizer  : fitted TfidfVectorizer
        tfidf_matrix: sparse matrix, shape (num_chunks, num_features)
    """
    if not chunks:
        return None, None
 
    vectorizer = TfidfVectorizer(
        max_features=5000,       # keep top 5000 words
        stop_words="english",    # ignore common words like "the", "is", etc.
        ngram_range=(1, 2),      # consider single words AND two-word phrases
        min_df=1,
    )
 
    tfidf_matrix = vectorizer.fit_transform(chunks)
    return vectorizer, tfidf_matrix
 
 
# ── Step 5: Semantic search ───────────────────────────────────────────────────
 
def semantic_search(
    query: str,
    chunks: list[str],
    vectorizer,
    tfidf_matrix,
    top_k: int = 3,
) -> list[dict]:
    """
    Find the top-k chunks most relevant to the query using cosine similarity.
 
    How it works:
      - The query is vectorised using the same TF-IDF vectorizer
      - Cosine similarity is computed between the query vector and every chunk vector
      - Top-k chunks with the highest similarity scores are returned
 
    Returns list of dicts: { chunk_index, text, score }
    """
    if vectorizer is None or tfidf_matrix is None or not chunks:
        return []
 
    # Vectorise the query
    query_vector = vectorizer.transform([query])
 
    # Compute cosine similarity between query and all chunks
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
 
    # Get indices of top-k highest scores
    top_indices = np.argsort(similarities)[::-1][:top_k]
 
    results = []
    for idx in top_indices:
        score = float(similarities[idx])
        if score > 0:   # only include chunks with some relevance
            results.append({
                "chunk_index": int(idx),
                "text": chunks[idx],
                "score": round(score, 4),
            })
 
    return results
 
 
# ── Main entry point: get travel context ─────────────────────────────────────
 
@st.cache_data(ttl=3600, show_spinner=False)
def get_travel_context(city: str, query: str, top_k: int = 3) -> dict:
    """
    Full RAG pipeline: fetch → clean → chunk → index → search.
 
    Given a city and a user query (e.g. "best museums to visit"),
    returns the most relevant passages from the Wikivoyage travel guide.
 
    Returns dict with:
        found      : bool
        title      : article title
        url        : Wikivoyage URL
        num_chunks : total chunks in the article
        results    : list of top-k relevant chunks with scores
        error      : error message if something went wrong
    """
    # 1. Fetch article
    article = fetch_wikivoyage_article(city)
    if not article:
        return {
            "found": False,
            "error": f"No Wikivoyage article found for '{city}'.",
        }
 
    # 2. Clean HTML
    plain_text = clean_html(article["raw_html"])
    if not plain_text:
        return {
            "found": False,
            "error": "Article found but could not extract text.",
        }
 
    # 3. Chunk
    chunks = chunk_text(plain_text)
    if not chunks:
        return {
            "found": False,
            "error": "Could not split article into chunks.",
        }
 
    # 4. Build TF-IDF index
    vectorizer, tfidf_matrix = build_tfidf_index(chunks)
 
    # 5. Search
    results = semantic_search(query, chunks, vectorizer, tfidf_matrix, top_k=top_k)
 
    return {
        "found": True,
        "title": article["title"],
        "url": article["url"],
        "num_chunks": len(chunks),
        "results": results,
        "error": None,
    }
 

