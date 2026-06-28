
"""
api_clients.py — External API helpers for the Trip Planner AI Agent
 
Covers:
  - Nominatim (OpenStreetMap geocoding)
  - Overpass API (live Points of Interest)
  - Interest-to-OSM-tag mapping
  - Caching with @st.cache_data to reduce API calls
  - Feedback boost scores applied to POI ranking
"""
 
import requests
import streamlit as st
from feedback import apply_boosts_to_pois
from error_handling import retry_with_backoff, safe_json_parse, safe_extract_pois
 
# ── Shared config ─────────────────────────────────────────────────────────────
 
USER_AGENT = "TripPlannerAI/1.0 (Infosys Springboard Capstone; contact: student@example.com)"
 
NOMINATIM_BASE = "https://nominatim.openstreetmap.org"
OVERPASS_BASE  = "https://overpass-api.de/api/interpreter"
 
HEADERS = {"User-Agent": USER_AGENT}
 
# ── Interest → OpenStreetMap tag mapping ──────────────────────────────────────
#
# When a user says they like "food", we search for restaurants, cafes, etc.
# Each interest maps to a list of (key, value) OSM tags.
 
INTEREST_TO_OSM_TAGS = {
    "food": [
        ("amenity", "restaurant"),
        ("amenity", "cafe"),
        ("amenity", "fast_food"),
        ("amenity", "food_court"),
    ],
    "history": [
        ("tourism", "museum"),
        ("historic", "monument"),
        ("historic", "castle"),
        ("historic", "ruins"),
        ("tourism", "gallery"),
    ],
    "outdoors": [
        ("leisure", "park"),
        ("tourism", "viewpoint"),
        ("natural", "peak"),
        ("leisure", "nature_reserve"),
        ("tourism", "camp_site"),
    ],
    "shopping": [
        ("shop", "mall"),
        ("shop", "market"),
        ("amenity", "marketplace"),
        ("shop", "department_store"),
    ],
    "entertainment": [
        ("amenity", "theatre"),
        ("amenity", "cinema"),
        ("amenity", "nightclub"),
        ("leisure", "amusement_arcade"),
    ],
    "religion": [
        ("amenity", "place_of_worship"),
        ("historic", "church"),
        ("historic", "temple"),
    ],
    "art": [
        ("tourism", "gallery"),
        ("tourism", "artwork"),
        ("amenity", "arts_centre"),
    ],
    "attraction": [
        ("tourism", "attraction"),
        ("tourism", "theme_park"),
        ("tourism", "zoo"),
    ],
}
 
 
def get_osm_tags_for_interests(interests: list[str]) -> list[tuple[str, str]]:
    """
    Convert a list of user interest strings into OpenStreetMap tag pairs.
    Example: ["food", "history"] -> [("amenity","restaurant"), ("tourism","museum"), ...]
    """
    tags = []
    for interest in interests:
        tags.extend(INTEREST_TO_OSM_TAGS.get(interest.lower(), []))
    # Remove duplicates while preserving order
    seen = set()
    unique_tags = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            unique_tags.append(tag)
    return unique_tags
 
 
# ── Geocoding: Nominatim → Photon fallback ────────────────────────────────────
 
PHOTON_BASE = "https://photon.komoot.io/api"
 
def _nominatim_request(city: str) -> requests.Response:
    """Raw HTTP call to Nominatim."""
    params = {"q": city, "format": "json", "limit": 1}
    response = requests.get(
        f"{NOMINATIM_BASE}/search",
        params=params,
        headers=HEADERS,
        timeout=10,
    )
    response.raise_for_status()
    return response
 
 
def _geocode_via_nominatim(city: str) -> dict | None:
    """Try Nominatim geocoding. Returns dict or None."""
    try:
        response = retry_with_backoff(
            _nominatim_request,
            args=(city.strip(),),
            max_retries=2,
            base_delay=1.0,
        )
    except Exception as e:
        print(f"[Nominatim] Failed: {e}")
        return None
 
    parsed, err = safe_json_parse(response.text, context="Nominatim")
    if err or not isinstance(parsed, list) or len(parsed) == 0:
        return None
 
    r = parsed[0]
    try:
        return {
            "display_name": r.get("display_name", city),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
        }
    except (KeyError, ValueError, TypeError):
        return None
 
 
def _geocode_via_photon(city: str) -> dict | None:
    """Fallback geocoding using Photon (komoot) — free, no key needed."""
    try:
        response = requests.get(
            PHOTON_BASE,
            params={"q": city, "limit": 1},
            headers=HEADERS,
            timeout=10,
        )
        response.raise_for_status()
    except Exception as e:
        print(f"[Photon] Failed: {e}")
        return None
 
    parsed, err = safe_json_parse(response.text, context="Photon")
    if err:
        return None
 
    features = parsed.get("features", [])
    if not features:
        return None
 
    try:
        coords = features[0]["geometry"]["coordinates"]  # [lon, lat]
        props  = features[0].get("properties", {})
        name   = props.get("name", city)
        country = props.get("country", "")
        display = f"{name}, {country}" if country else name
        return {
            "display_name": display,
            "lat": float(coords[1]),
            "lon": float(coords[0]),
        }
    except (KeyError, IndexError, ValueError, TypeError) as e:
        print(f"[Photon] Unexpected response shape: {e}")
        return None
 
 
@st.cache_data(ttl=3600, show_spinner=False)
def geocode_city(city: str) -> dict | None:
    """
    Convert a city name to coordinates.
    Tries Nominatim first, then falls back to Photon if Nominatim fails.
    Results cached for 1 hour.
    """
    if not city or not city.strip():
        return None
 
    # Try Nominatim first
    result = _geocode_via_nominatim(city.strip())
    if result:
        return result
 
    # Fallback to Photon
    print(f"[Geocode] Nominatim failed for '{city}', trying Photon...")
    result = _geocode_via_photon(city.strip())
    if result:
        return result
 
    print(f"[Geocode] Both Nominatim and Photon failed for '{city}'")
    return None
 
 
def test_nominatim() -> tuple[bool, str]:
    """Quick connectivity check."""
    result = geocode_city("Paris, France")
    if result:
        return True, f"Connected (Paris -> {result['lat']:.4f}, {result['lon']:.4f})"
    return False, "Could not reach Nominatim"
 
 
# ── Overpass: Points of Interest ──────────────────────────────────────────────
 
def _overpass_request(query: str) -> requests.Response:
    """Raw HTTP call to Overpass — separated so retry_with_backoff can wrap it."""
    response = requests.post(
        OVERPASS_BASE,
        data={"data": query},
        headers=HEADERS,
        timeout=35,
    )
    response.raise_for_status()
    return response
 
 
@st.cache_data(ttl=1800, show_spinner=False)
def search_pois(
    lat: float,
    lon: float,
    interests: tuple,
    radius_m: int = 2000,
    limit: int = 30,
) -> list[dict]:
    """
    Search for Points of Interest near (lat, lon) matching the given interests.
 
    Hardened with:
      - Input guard: returns [] if interests is empty or coords are invalid
      - Exponential backoff retry on 429/500 errors
      - Safe JSON parsing — never crashes on malformed responses
      - Per-element error isolation — one bad element won't skip the rest
      - Boost re-ranking using accumulated user feedback
    """
    # Guard: validate coordinates
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        print(f"[Overpass] Invalid coordinates: lat={lat}, lon={lon}")
        return []
 
    # Guard: clamp radius and limit to safe ranges
    radius_m = max(100, min(int(radius_m), 50_000))
    limit    = max(1,   min(int(limit),    100))
 
    osm_tags = get_osm_tags_for_interests(list(interests))
    if not osm_tags:
        print(f"[Overpass] No OSM tags found for interests: {interests}")
        return []
 
    # Build Overpass QL query
    union_parts = []
    for key, value in osm_tags:
        union_parts.append(f'node["{key}"="{value}"](around:{radius_m},{lat},{lon});')
        union_parts.append(f'way["{key}"="{value}"](around:{radius_m},{lat},{lon});')
 
    query = f"""
    [out:json][timeout:30];
    (
      {''.join(union_parts)}
    );
    out center {limit};
    """
 
    # Retry with exponential backoff
    try:
        response = retry_with_backoff(
            _overpass_request,
            args=(query,),
            max_retries=3,
            base_delay=2.0,   # Overpass needs more breathing room than Nominatim
        )
    except Exception as e:
        print(f"[Overpass] Failed after retries: {e}")
        return []
 
    # Safe JSON parse
    parsed, err = safe_json_parse(response.text, context="Overpass API")
    if err:
        print(f"[Overpass] {err}")
        return []
 
    # Safe element extraction
    elements = safe_extract_pois(parsed, context="Overpass API")
 
    pois = []
    for el in elements:
        try:
            el_type = el.get("type", "")
            if el_type == "node":
                elat = el.get("lat")
                elon = el.get("lon")
            else:
                center = el.get("center") or {}
                elat = center.get("lat")
                elon = center.get("lon")
 
            # Skip elements with missing or obviously invalid coordinates
            if elat is None or elon is None:
                continue
            if not (-90 <= elat <= 90) or not (-180 <= elon <= 180):
                continue
 
            tags = el.get("tags") or {}
            name = (tags.get("name") or tags.get("name:en") or "").strip()
            if not name:
                continue   # skip unnamed places
 
            # Reverse-lookup category from the tag that matched
            category = "attraction"
            for key, value in osm_tags:
                if tags.get(key) == value:
                    for interest, tag_list in INTEREST_TO_OSM_TAGS.items():
                        if (key, value) in tag_list:
                            category = interest
                            break
                    break
 
            pois.append({
                "name":     name,
                "lat":      float(elat),
                "lon":      float(elon),
                "category": category,
                "tags":     tags,
            })
 
        except (TypeError, ValueError, AttributeError) as e:
            # Isolate bad elements — log and move on instead of crashing
            print(f"[Overpass] Skipping malformed element: {e}")
            continue
 
    # Re-rank by user feedback boost scores
    pois = apply_boosts_to_pois(pois)
    return pois
 
 
@st.cache_data(ttl=1800, show_spinner=False)
def search_pois_by_category(
    lat: float,
    lon: float,
    category: str = "attraction",
    radius_m: int = 2000,
    limit: int = 20,
) -> list[dict]:
    """
    Search POIs by a single category string (convenience wrapper).
    """
    return search_pois(lat, lon, interests=(category,), radius_m=radius_m, limit=limit)
 
 
def test_overpass() -> tuple[bool, str]:
    """Quick connectivity check."""
    pois = search_pois(lat=48.8566, lon=2.3522, interests=("attraction",), radius_m=1000, limit=3)
    if pois:
        return True, f"Connected ({len(pois)} POIs found near Paris)"
    try:
        r = requests.get(OVERPASS_BASE, params={"data": "[out:json];node(1);out;"}, timeout=10)
        r.raise_for_status()
        return True, "Connected (API reachable)"
    except Exception as e:
        return False, f"Could not reach Overpass: {e}"
 

