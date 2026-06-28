
"""
map_utils.py — PyDeck Map Visualization for Trip Planner AI
 
Builds interactive maps with:
  - ScatterplotLayer: coloured POI markers (one colour per day)
  - PathLayer: route lines connecting POIs in visit order per day
  - Tooltips: name, category, day
  - Auto zoom: calculated from the bounding box of all POIs
  - Day filter: show all days or a single day
  - Dark / light map style toggle
"""
 
import math
import re
import pydeck as pdk
 
# ── Colour palette — one distinct colour per day (RGB tuples) ────────────────
DAY_COLORS = [
    [124, 106, 247],   # purple   — Day 1
    [74, 222, 128],    # green    — Day 2
    [251, 191, 36],    # yellow   — Day 3
    [248, 113, 113],   # red      — Day 4
    [56, 189, 248],    # sky blue — Day 5
    [251, 146, 60],    # orange   — Day 6
    [167, 139, 250],   # lavender — Day 7
    [34, 211, 238],    # cyan     — Day 8
    [244, 114, 182],   # pink     — Day 9
    [163, 230, 53],    # lime     — Day 10
    [94, 234, 212],    # teal     — Day 11
    [196, 181, 253],   # soft purple — Day 12
    [253, 186, 116],   # peach   — Day 13
    [110, 231, 183],   # mint    — Day 14
]
 
UNASSIGNED_COLOR = [150, 150, 150]   # grey for POIs not matched to a day
 
 
# ── Step 1: Parse itinerary text → assign day numbers to POIs ────────────────
 
def assign_days_to_pois(pois: list[dict], itinerary_text: str) -> list[dict]:
    """
    Try to figure out which day each POI appears in the itinerary.
 
    Strategy:
      1. Split itinerary text into day sections by looking for
         "Day 1", "Day 2", etc. headings.
      2. For each POI name, search which day section it appears in.
      3. POIs not found in any section are marked day=0 (shown as grey).
 
    Returns a new list of POI dicts with an added "day" key (1-indexed).
    """
    if not itinerary_text or not pois:
        return [{**p, "day": 1} for p in pois]
 
    # Split itinerary into sections by day heading
    # Matches: "Day 1", "DAY 1", "**Day 1**", "## Day 1", etc.
    day_pattern = re.compile(r"(?:#{1,3}\s*|\*{1,2})?Day\s+(\d+)", re.IGNORECASE)
    sections = {}
 
    # Find all day headings and their positions
    matches = list(day_pattern.finditer(itinerary_text))
    for i, match in enumerate(matches):
        day_num = int(match.group(1))
        start   = match.start()
        end     = matches[i + 1].start() if i + 1 < len(matches) else len(itinerary_text)
        sections[day_num] = itinerary_text[start:end].lower()
 
    # If no day sections found, assign everyone to Day 1
    if not sections:
        return [{**p, "day": 1} for p in pois]
 
    # Match each POI to the day section where its name appears
    result = []
    for poi in pois:
        assigned_day = 0
        poi_name_lower = poi["name"].lower()
 
        # Try exact name match first, then partial match
        for day_num, section_text in sections.items():
            if poi_name_lower in section_text:
                assigned_day = day_num
                break
 
        # Fallback: match on first significant word (≥4 chars) of the POI name
        if assigned_day == 0:
            words = [w for w in re.findall(r"\b\w{4,}\b", poi_name_lower)]
            for day_num, section_text in sections.items():
                if any(w in section_text for w in words):
                    assigned_day = day_num
                    break
 
        result.append({**poi, "day": assigned_day})
 
    return result
 
 
# ── Step 2: Calculate map centre and zoom from POI bounding box ──────────────
 
def calculate_view_state(pois: list[dict], padding: float = 0.1) -> pdk.ViewState:
    """
    Auto-calculate the map centre (lat/lon) and zoom level so all POIs are visible.
 
    Uses a simple formula: zoom = log2(360 / span) where span is the larger
    of the lat/lon range. Adds padding so markers aren't right at the edge.
 
    Falls back to zoom 12 on a single point.
    """
    if not pois:
        return pdk.ViewState(latitude=0, longitude=0, zoom=2)
 
    lats = [p["lat"] for p in pois]
    lons = [p["lon"] for p in pois]
 
    centre_lat = (min(lats) + max(lats)) / 2
    centre_lon = (min(lons) + max(lons)) / 2
 
    lat_span = (max(lats) - min(lats)) + padding
    lon_span = (max(lons) - min(lons)) + padding
    span = max(lat_span, lon_span)
 
    if span < 0.001:
        zoom = 15   # single tight cluster
    else:
        zoom = max(1, min(16, math.log2(180 / span) + 1))
 
    return pdk.ViewState(
        latitude=centre_lat,
        longitude=centre_lon,
        zoom=zoom,
        pitch=25,          # slight tilt gives a 3D city feel
        bearing=0,
        transition_duration=800,   # smooth animated zoom on filter change
    )
 
 
# ── Step 3: Filter POIs by selected day ──────────────────────────────────────
 
def filter_pois_by_day(pois: list[dict], selected_day: int | str) -> list[dict]:
    """
    Return only the POIs for a specific day, or all POIs if selected_day == 'All'.
    """
    if selected_day == "All":
        return pois
    return [p for p in pois if p.get("day") == int(selected_day)]
 
 
# ── Step 4: Build PyDeck layers ───────────────────────────────────────────────
 
def build_scatter_layer(pois: list[dict]) -> pdk.Layer:
    """
    ScatterplotLayer — one coloured circle per POI.
 
    Colour = day colour from DAY_COLORS palette.
    Radius scales with zoom (radius_min_pixels keeps markers visible at all zooms).
    """
    data = []
    for poi in pois:
        day = poi.get("day", 0)
        color = DAY_COLORS[(day - 1) % len(DAY_COLORS)] if day > 0 else UNASSIGNED_COLOR
        data.append({
            "name":     poi["name"],
            "category": poi.get("category", "attraction").title(),
            "day":      f"Day {day}" if day > 0 else "Unassigned",
            "lon":      poi["lon"],
            "lat":      poi["lat"],
            "color":    color,
        })
 
    return pdk.Layer(
        "ScatterplotLayer",
        data=data,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius=80,
        radius_min_pixels=7,    # never smaller than 7px — stays clickable
        radius_max_pixels=18,   # never too big at low zoom
        pickable=True,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 80],
        get_line_color=[255, 255, 255, 200],
        stroked=True,
        line_width_min_pixels=1,
        opacity=0.92,
    )
 
 
def build_path_layer(pois: list[dict]) -> pdk.Layer | None:
    """
    PathLayer — a line connecting POIs in visit order, grouped by day.
 
    Each day gets its own coloured path so routes don't overlap confusingly.
    Returns None if fewer than 2 POIs exist (nothing to connect).
    """
    # Group POIs by day, in their list order (which reflects visit order)
    day_groups: dict[int, list] = {}
    for poi in pois:
        day = poi.get("day", 0)
        day_groups.setdefault(day, []).append(poi)
 
    paths = []
    for day, day_pois in day_groups.items():
        if len(day_pois) < 2:
            continue
        color = DAY_COLORS[(day - 1) % len(DAY_COLORS)] if day > 0 else UNASSIGNED_COLOR
        path_coords = [[p["lon"], p["lat"]] for p in day_pois]
        paths.append({
            "day":   f"Day {day}" if day > 0 else "Unassigned",
            "path":  path_coords,
            "color": color,
        })
 
    if not paths:
        return None
 
    return pdk.Layer(
        "PathLayer",
        data=paths,
        get_path="path",
        get_color="color",
        get_width=4,
        width_min_pixels=2,
        width_max_pixels=5,
        pickable=False,
        rounded=True,
        joint_rounded=True,
        opacity=0.7,
        dash_size=1,
        gap_size=0,
    )
 
 
# ── Step 5: Assemble the full PyDeck deck ────────────────────────────────────
 
MAP_STYLES = {
    "Dark":       "mapbox://styles/mapbox/dark-v10",
    "Light":      "mapbox://styles/mapbox/light-v10",
    "Streets":    "mapbox://styles/mapbox/streets-v11",
    "Satellite":  "mapbox://styles/mapbox/satellite-streets-v11",
}
 
# Fallback open-source styles (no Mapbox token needed)
OPEN_STYLES = {
    "Dark":      "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    "Light":     "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    "Streets":   "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
    "Satellite": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
}
 
TOOLTIP_STYLE = {
    "backgroundColor": "#1e1e2e",
    "color": "#ffffff",
    "fontSize": "13px",
    "borderRadius": "6px",
    "padding": "8px 12px",
    "border": "1px solid #7c6af7",
}
 
TOOLTIP_HTML = """
<b>{name}</b><br>
<span style="color:#aaa">Category:</span> {category}<br>
<span style="color:#aaa">Visit:</span> {day}
"""
 
 
def build_map(
    pois: list[dict],
    itinerary_text: str,
    selected_day: int | str = "All",
    map_style: str = "Dark",
) -> pdk.Deck | None:
    """
    Main entry point — builds and returns a complete PyDeck Deck object.
 
    Args:
        pois           : list of POI dicts (with lat, lon, name, category)
        itinerary_text : raw itinerary string used to assign POIs to days
        selected_day   : "All" or an integer day number
        map_style      : one of "Dark", "Light", "Streets", "Satellite"
 
    Returns a pdk.Deck ready to pass to st.pydeck_chart(), or None if no POIs.
    """
    if not pois:
        return None
 
    # 1. Assign days
    pois_with_days = assign_days_to_pois(pois, itinerary_text)
 
    # 2. Filter by selected day
    filtered = filter_pois_by_day(pois_with_days, selected_day)
    if not filtered:
        filtered = pois_with_days   # fallback: show all if filter returns nothing
 
    # 3. Build layers
    layers = [build_scatter_layer(filtered)]
    path_layer = build_path_layer(filtered)
    if path_layer:
        layers.insert(0, path_layer)   # path below dots
 
    # 4. Calculate view
    view_state = calculate_view_state(filtered)
 
    # 5. Assemble deck (use open CARTO styles — no Mapbox token required)
    style_url = OPEN_STYLES.get(map_style, OPEN_STYLES["Dark"])
 
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=style_url,
        tooltip={
            "html": TOOLTIP_HTML,
            "style": TOOLTIP_STYLE,
        },
    )
 
    return deck
 
 
def get_day_options(pois: list[dict], itinerary_text: str) -> list:
    """
    Return a sorted list of day filter options for the dropdown.
    Always includes "All", followed by "Day 1", "Day 2", etc.
    """
    pois_with_days = assign_days_to_pois(pois, itinerary_text)
    days = sorted({p["day"] for p in pois_with_days if p["day"] > 0})
    options = ["All"] + [f"Day {d}" for d in days]
    return options
 
 
def get_day_legend(pois: list[dict], itinerary_text: str) -> list[dict]:
    """
    Return a list of {day_label, color_hex} dicts for rendering a colour legend.
    """
    pois_with_days = assign_days_to_pois(pois, itinerary_text)
    days = sorted({p["day"] for p in pois_with_days if p["day"] > 0})
    legend = []
    for d in days:
        rgb = DAY_COLORS[(d - 1) % len(DAY_COLORS)]
        hex_color = "#{:02x}{:02x}{:02x}".format(*rgb)
        legend.append({"label": f"Day {d}", "color": hex_color})
    return legend
 

