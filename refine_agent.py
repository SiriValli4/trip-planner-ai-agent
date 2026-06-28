
"""
refine_agent.py — Itinerary Refinement Agent
 
Handles two refinement modes:
  1. FULL  — rewrite the entire itinerary based on a user request
             e.g. "make it more outdoorsy", "add more food stops"
  2. DAY   — regenerate only a single day, keeping all other days unchanged
             e.g. "Day 2 feels too rushed, slow it down"
 
Pipeline for both modes:
  - Build a focused prompt containing the existing itinerary + available POIs + guide passages
  - Call OpenAI (no tool loop needed — we already have all the data)
  - Validate that the refined output only mentions POI names from our known list
  - Splice single-day changes back into the full itinerary (DAY mode)
  - Track every version in a refinement history list
  - Persist the current itinerary + history to a JSON file on disk
"""
 
import re
import json
import os
import datetime
from openai import OpenAI
 
# ── Constants ─────────────────────────────────────────────────────────────────
 
PERSIST_DIR = "itineraries"    # folder where JSON files are saved
DEFAULT_MODEL = "llama-3.3-70b-versatile"   # default free Groq model
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
 
REFINE_SYSTEM_PROMPT = """You are an expert travel planner AI helping a user refine their trip itinerary.
 
You will receive:
- The current itinerary (full text)
- A list of real, available POIs (places) with their names and categories
- Relevant travel guide passages for context
- The user's refinement request
 
Rules you MUST follow:
1. Only use place names that appear in the "Available Places" list provided.
   Never invent new place names.
2. Keep the day-by-day structure (Day 1, Day 2, etc.) clear and consistent.
3. For each place include: what it is, why to visit, and how long to spend.
4. Honour the user's refinement request while keeping the trip coherent.
5. If refining a single day, output ONLY that day's content — nothing else.
6. Maintain the same trip pace and general style unless the user asks to change it."""
 
 
# ── Persistence helpers ───────────────────────────────────────────────────────
 
def _ensure_persist_dir():
    """Create the itineraries/ folder if it doesn't exist."""
    os.makedirs(PERSIST_DIR, exist_ok=True)
 
 
def save_to_disk(city: str, itinerary: str, history: list, meta: dict) -> str:
    """
    Save the current itinerary and full refinement history to a JSON file.
 
    File name: itineraries/<city>_<date>.json
    Returns the file path.
    """
    _ensure_persist_dir()
    safe_city = re.sub(r"[^\w]", "_", city.lower())
    date_str  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath  = os.path.join(PERSIST_DIR, f"{safe_city}_{date_str}.json")
 
    data = {
        "city": city,
        "saved_at": datetime.datetime.now().isoformat(),
        "meta": meta,
        "current_itinerary": itinerary,
        "refinement_history": history,
    }
 
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
 
    return filepath
 
 
def load_from_disk(filepath: str) -> dict | None:
    """Load a previously saved itinerary JSON. Returns None on error."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
 
 
# ── Validation helpers ────────────────────────────────────────────────────────
 
def validate_poi_names(itinerary_text: str, known_pois: list[dict]) -> dict:
    """
    Check that the refined itinerary only mentions known POI names.
 
    Returns dict:
        valid         : bool — True if no unknown names detected
        known_used    : list of known POI names that appear in the text
        unknown_found : list of words/phrases that look like place names but aren't in our list
        warning       : human-readable message
    """
    known_names = {p["name"].lower() for p in known_pois}
    text_lower  = itinerary_text.lower()
 
    known_used    = [p["name"] for p in known_pois if p["name"].lower() in text_lower]
    unknown_found = []
 
    # Heuristic: check for proper-noun-like phrases not in our known list
    # Look for capitalized multi-word phrases in the itinerary
    candidates = re.findall(r"\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+){1,4})\b", itinerary_text)
    # Filter out common non-place phrases
    skip_words = {"Day", "Morning", "Afternoon", "Evening", "Note", "Travel", "Tips",
                  "Visit", "Enjoy", "Head", "Walk", "Take", "Stop", "Return", "Grab"}
    for phrase in set(candidates):
        first_word = phrase.split()[0]
        if first_word not in skip_words and phrase.lower() not in known_names:
            unknown_found.append(phrase)
 
    valid   = len(known_used) > 0
    warning = None
    if unknown_found:
        warning = (
            f"⚠️ The refined itinerary may contain {len(unknown_found)} place name(s) "
            f"not in our verified list: {', '.join(unknown_found[:5])}. "
            f"Please verify these are real places."
        )
 
    return {
        "valid": valid,
        "known_used": known_used,
        "unknown_found": unknown_found,
        "warning": warning,
    }
 
 
# ── Day extraction / splicing ─────────────────────────────────────────────────
 
def extract_day_section(itinerary_text: str, day_num: int) -> tuple[str, int, int]:
    """
    Extract the text block for a specific day from the full itinerary.
 
    Returns (day_text, start_pos, end_pos) so we can splice it back later.
    Returns ("", 0, 0) if the day is not found.
    """
    pattern = re.compile(
        r"(?:#{1,3}\s*|\*{1,2})?Day\s+" + str(day_num) + r"\b",
        re.IGNORECASE,
    )
    next_day_pattern = re.compile(
        r"(?:#{1,3}\s*|\*{1,2})?Day\s+\d+\b",
        re.IGNORECASE,
    )
 
    match = pattern.search(itinerary_text)
    if not match:
        return "", 0, 0
 
    start = match.start()
 
    # Find where the NEXT day starts (or end of text)
    remaining = itinerary_text[match.end():]
    next_match = next_day_pattern.search(remaining)
    end = (match.end() + next_match.start()) if next_match else len(itinerary_text)
 
    return itinerary_text[start:end].strip(), start, end
 
 
def splice_day_back(full_itinerary: str, new_day_text: str, start: int, end: int) -> str:
    """
    Replace the old day section in full_itinerary with new_day_text.
    """
    return full_itinerary[:start] + new_day_text + "\n\n" + full_itinerary[end:]
 
 
# ── Core refinement function ──────────────────────────────────────────────────
 
def refine_itinerary(
    current_itinerary: str,
    pois: list[dict],
    guide_chunks: list[dict],
    refinement_request: str,
    mode: str = "full",           # "full" or "day"
    day_num: int = 1,             # only used when mode == "day"
    openai_api_key: str = "",
    model: str = DEFAULT_MODEL,
    provider: str = "groq",       # "groq" (free) or "openai"
) -> dict:
    """
    Refine the itinerary based on the user's request.
 
    Args:
        current_itinerary   : the itinerary text to refine
        pois                : list of known POI dicts (name, category, lat, lon)
        guide_chunks        : list of RAG passage dicts (text, score)
        refinement_request  : natural language request from the user
        mode                : "full" (whole trip) or "day" (single day)
        day_num             : which day to regenerate (only for mode="day")
        openai_api_key      : OpenAI key
        model               : model name
 
    Returns dict:
        success             : bool
        refined_itinerary   : full itinerary text after refinement
        changed_section     : just the changed portion (for diff display)
        original_section    : the original portion that was changed
        validation          : result of validate_poi_names()
        error               : error message if failed
    """
    base_url = GROQ_BASE_URL if provider == "groq" else None
    client = OpenAI(api_key=openai_api_key, base_url=base_url)
 
    # ── Build context strings ─────────────────────────────────────────────
    poi_list_str = "\n".join(
        f"- {p['name']} ({p.get('category', 'place').title()})"
        for p in pois
    )
 
    guide_str = ""
    if guide_chunks:
        guide_str = "\n\n".join(
            f"[Guide passage {i+1}]: {c['text'][:500]}"
            for i, c in enumerate(guide_chunks[:4])
        )
 
    # ── Mode: single day ─────────────────────────────────────────────────
    if mode == "day":
        original_day, start, end = extract_day_section(current_itinerary, day_num)
 
        if not original_day:
            return {
                "success": False,
                "refined_itinerary": current_itinerary,
                "changed_section": "",
                "original_section": "",
                "validation": {},
                "error": f"Could not find Day {day_num} in the current itinerary.",
            }
 
        user_prompt = f"""Here is the CURRENT Day {day_num} of the itinerary:
 
--- CURRENT DAY {day_num} ---
{original_day}
---
 
Available places (use ONLY these):
{poi_list_str}
 
Travel guide context:
{guide_str if guide_str else "No guide passages available."}
 
Refinement request: {refinement_request}
 
Please rewrite ONLY Day {day_num} based on the refinement request.
Output just the Day {day_num} section — no other days, no preamble.
Keep the "Day {day_num}" heading at the top."""
 
    # ── Mode: full itinerary ──────────────────────────────────────────────
    else:
        original_day = None
        start, end = 0, 0
 
        user_prompt = f"""Here is the CURRENT full itinerary:
 
--- CURRENT ITINERARY ---
{current_itinerary}
---
 
Available places (use ONLY these):
{poi_list_str}
 
Travel guide context:
{guide_str if guide_str else "No guide passages available."}
 
Refinement request: {refinement_request}
 
Please rewrite the full itinerary based on the refinement request.
Keep all days, maintain the day-by-day structure, and only use places from the list above."""
 
    # ── Call OpenAI ───────────────────────────────────────────────────────
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REFINE_SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.7,
        )
        refined_section = response.choices[0].message.content.strip()
    except Exception as e:
        return {
            "success": False,
            "refined_itinerary": current_itinerary,
            "changed_section": "",
            "original_section": "",
            "validation": {},
            "error": f"API error: {e}",
        }
 
    # ── Splice back for day mode ──────────────────────────────────────────
    if mode == "day":
        refined_full = splice_day_back(current_itinerary, refined_section, start, end)
        original_section = original_day
        changed_section  = refined_section
    else:
        refined_full     = refined_section
        original_section = current_itinerary
        changed_section  = refined_section
 
    # ── Validate POI names ────────────────────────────────────────────────
    validation = validate_poi_names(refined_full, pois)
 
    return {
        "success": True,
        "refined_itinerary": refined_full,
        "changed_section":   changed_section,
        "original_section":  original_section,
        "validation":        validation,
        "error":             None,
    }
 
 
# ── History helpers ───────────────────────────────────────────────────────────
 
def make_history_entry(
    request: str,
    mode: str,
    day_num: int | None,
    before: str,
    after: str,
) -> dict:
    """Create one entry for the refinement history list."""
    return {
        "timestamp":  datetime.datetime.now().isoformat(),
        "request":    request,
        "mode":       mode,
        "day":        day_num,
        "before":     before,
        "after":      after,
    }
 

