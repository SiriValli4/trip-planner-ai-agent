
"""
feedback.py — Feedback Loop System for Trip Planner AI
 
Demonstrates how AI systems learn from user interactions over time.
 
Pipeline:
  1. User clicks 👍 or 👎 on a POI in the itinerary
  2. A feedback event is appended to feedback.jsonl (one JSON object per line)
  3. Boost scores are calculated: +0.25 per upvote, -0.35 per downvote
  4. When search_pois runs next time, results are re-ranked using boost scores
     so well-liked places surface first and disliked places drop down
 
The JSONL format is ideal here: it's append-only, human-readable,
and each line is an independent event — easy to audit or replay.
"""
 
import json
import os
import datetime
from collections import defaultdict
 
# ── Constants ─────────────────────────────────────────────────────────────────
 
FEEDBACK_FILE = "feedback.jsonl"    # one JSON record per line
UPVOTE_BOOST  = +0.25               # score added per thumbs-up
DOWNVOTE_BOOST = -0.35              # score added per thumbs-down
 
 
# ── Write: record a feedback event ───────────────────────────────────────────
 
def record_feedback(
    poi_name: str,
    city: str,
    category: str,
    vote: str,              # "up" or "down"
    session_id: str = "",   # optional session identifier
) -> dict:
    """
    Append one feedback event to feedback.jsonl.
 
    Each line in the file looks like:
    {"timestamp": "2024-01-15T10:30:00", "poi_name": "Eiffel Tower",
     "city": "Paris", "category": "attraction", "vote": "up", "session_id": "abc"}
 
    Returns the event dict that was written.
    """
    event = {
        "timestamp":  datetime.datetime.now().isoformat(),
        "poi_name":   poi_name,
        "city":       city.lower().strip(),
        "category":   category,
        "vote":       vote,        # "up" or "down"
        "session_id": session_id,
    }
 
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
 
    return event
 
 
# ── Read: load all feedback events ───────────────────────────────────────────
 
def load_all_feedback() -> list[dict]:
    """
    Read every feedback event from feedback.jsonl.
    Returns an empty list if the file doesn't exist yet.
    Silently skips any malformed lines.
    """
    if not os.path.exists(FEEDBACK_FILE):
        return []
 
    events = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue   # skip corrupted lines
 
    return events
 
 
# ── Calculate: boost scores per POI ─────────────────────────────────────────
 
def calculate_boost_scores(city: str = "") -> dict[str, float]:
    """
    Aggregate all feedback events into a boost score per POI name.
 
    Formula:
        boost = (num_upvotes × UPVOTE_BOOST) + (num_downvotes × DOWNVOTE_BOOST)
 
    If city is provided, only feedback for that city is used.
    If city is empty, all feedback is used (global ranking).
 
    Returns dict: { poi_name_lower: boost_score }
    Example: { "eiffel tower": 0.75, "louvre museum": -0.35 }
    """
    events = load_all_feedback()
 
    upvotes   = defaultdict(int)
    downvotes = defaultdict(int)
 
    for event in events:
        # Filter by city if specified
        if city and event.get("city", "").lower() != city.lower().strip():
            continue
 
        name = event.get("poi_name", "").lower().strip()
        if not name:
            continue
 
        if event.get("vote") == "up":
            upvotes[name] += 1
        elif event.get("vote") == "down":
            downvotes[name] += 1
 
    # Combine into a single score per POI
    all_names = set(upvotes.keys()) | set(downvotes.keys())
    scores = {}
    for name in all_names:
        scores[name] = (upvotes[name] * UPVOTE_BOOST) + (downvotes[name] * DOWNVOTE_BOOST)
 
    return scores
 
 
def get_poi_boost(poi_name: str, city: str = "") -> float:
    """
    Get the boost score for a single POI.
    Returns 0.0 if no feedback has been recorded for it.
    """
    scores = calculate_boost_scores(city)
    return scores.get(poi_name.lower().strip(), 0.0)
 
 
# ── Apply boosts: re-rank a list of POIs ─────────────────────────────────────
 
def apply_boosts_to_pois(pois: list[dict], city: str = "") -> list[dict]:
    """
    Re-rank a list of POI dicts using accumulated feedback boost scores.
 
    Adds a "boost" key to each POI dict showing its current score,
    then sorts by boost descending so liked places come first.
 
    POIs with no feedback keep boost=0.0 and stay in their original order
    relative to each other (stable sort).
    """
    boost_scores = calculate_boost_scores(city)
 
    for poi in pois:
        name  = poi.get("name", "").lower().strip()
        boost = boost_scores.get(name, 0.0)
        poi["boost"] = round(boost, 4)
 
    # Stable sort: higher boost first, original order preserved for ties
    pois_sorted = sorted(pois, key=lambda p: p["boost"], reverse=True)
    return pois_sorted
 
 
# ── Stats: summarise feedback for display ────────────────────────────────────
 
def get_feedback_stats(city: str = "") -> dict:
    """
    Return a summary of all recorded feedback for display in the UI.
 
    Returns dict with:
        total_votes      : int
        unique_pois      : int
        top_liked        : list of (poi_name, score) — top 5 highest boost
        top_disliked     : list of (poi_name, score) — top 5 lowest boost
        city_filter      : str — which city was filtered (or "all")
    """
    events = load_all_feedback()
 
    if city:
        events = [e for e in events if e.get("city", "").lower() == city.lower().strip()]
 
    scores = calculate_boost_scores(city)
 
    if not scores:
        return {
            "total_votes": len(events),
            "unique_pois": 0,
            "top_liked": [],
            "top_disliked": [],
            "city_filter": city or "all",
        }
 
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
 
    return {
        "total_votes":   len(events),
        "unique_pois":   len(scores),
        "top_liked":     sorted_scores[:5],
        "top_disliked":  sorted_scores[-5:][::-1],
        "city_filter":   city or "all",
    }
 
 
def get_session_votes(session_id: str) -> set[str]:
    """
    Return the set of POI names already voted on in the given session.
    Used to prevent duplicate votes within one session.
    """
    events = load_all_feedback()
    return {
        e["poi_name"].lower()
        for e in events
        if e.get("session_id") == session_id
    }
 

