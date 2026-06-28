
"""
agent.py — AI Agent using Chat Completions API (Groq or OpenAI)
 
Works with:
  - Groq (free): use model "llama-3.3-70b-versatile", base_url="https://api.groq.com/openai/v1"
  - OpenAI: use model "gpt-4o-mini" or "gpt-4o", base_url=None
 
Uses chat.completions.create() which is supported by both providers.
"""
 
import json
import time
from openai import OpenAI
from api_clients import geocode_city, search_pois
from wikivoyage_rag import get_travel_context
 
# ── Constants ─────────────────────────────────────────────────────────────────
 
MAX_STEPS      = 10
FAST_MAX_STEPS = 5
DEFAULT_MODEL  = "llama-3.3-70b-versatile"   # free Groq model
 
FAST_POI_LIMIT = 10
FAST_RAG_TOP_K = 2
 
GROQ_BASE_URL  = "https://api.groq.com/openai/v1"
 
SYSTEM_PROMPT = """You are an expert travel planner AI. Your job is to create
detailed, personalized day-by-day itineraries for travellers.
 
You have two tools available:
- search_pois: Find real Points of Interest from OpenStreetMap for a city
- retrieve_guides: Fetch relevant passages from Wikivoyage travel guides
 
Workflow:
1. ALWAYS call search_pois first to find real places near the destination
2. ALWAYS call retrieve_guides to get local tips and context
3. Use the real POI names and guide context in your itinerary
4. Structure the itinerary clearly by day (Day 1, Day 2, etc.)
5. Include practical details: timing suggestions, category of each place, tips
 
Never invent place names. Only use places returned by search_pois.
Keep the itinerary friendly, practical, and well-organized."""
 
# ── Tool schemas for chat.completions function calling ────────────────────────
# Note: chat.completions format wraps parameters in a "function" key.
# No "strict" field — Groq does not support strict mode.
 
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_pois",
            "description": (
                "Search for real Points of Interest near a city using OpenStreetMap. "
                "Returns a list of places with names, coordinates, and categories. "
                "Call this first before building any itinerary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name to search in, e.g. 'Paris' or 'Tokyo, Japan'",
                    },
                    "interests": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of interest categories. "
                            "Valid values: food, history, outdoors, shopping, "
                            "entertainment, religion, art, attraction"
                        ),
                    },
                    "radius_km": {
                        "type": "number",
                        "description": "Search radius in kilometres. Use 2 as default, max 10.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max POIs to return. Use 20 as default, max 50.",
                    },
                },
                "required": ["city", "interests", "radius_km", "limit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_guides",
            "description": (
                "Fetch relevant passages from the Wikivoyage travel guide for a destination. "
                "Uses TF-IDF semantic search to return the most relevant sections. "
                "Call this to get local tips, cultural context, and practical advice."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City or destination name, e.g. 'Paris'",
                    },
                    "query": {
                        "type": "string",
                        "description": (
                            "What you want to know about the destination, "
                            "e.g. 'top attractions and things to do'"
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of relevant passages to retrieve. Use 3 as default.",
                    },
                },
                "required": ["city", "query", "top_k"],
            },
        },
    },
]
 
 
# ── Agent State ───────────────────────────────────────────────────────────────
 
class AgentState:
    def __init__(self, city, days, interests, pace="moderate", constraints=None):
        self.city = city
        self.days = days
        self.interests = interests
        self.pace = pace
        self.constraints = constraints or []
 
        self.location = None
        self.pois_discovered = []
        self.guide_chunks = []
 
        self.trace = []
        self.steps = 0
        self.tool_calls_made = 0
        self.start_time = time.time()
        self._last_ts = self.start_time
        self.fast_mode = False
 
    def add_trace(self, step_type, content, details=None):
        now      = time.time()
        elapsed  = round(now - self.start_time, 2)
        duration = round(now - self._last_ts, 2)
        self._last_ts = now
        self.trace.append({
            "step":     self.steps,
            "type":     step_type,
            "content":  content,
            "details":  details or {},
            "elapsed":  elapsed,
            "duration": duration,
        })
 
    def total_duration(self):
        return round(time.time() - self.start_time, 2)
 
    def to_summary(self):
        return (
            f"City: {self.city} | Days: {self.days} | "
            f"POIs: {len(self.pois_discovered)} | "
            f"Guide chunks: {len(self.guide_chunks)} | "
            f"Steps: {self.steps} | Elapsed: {self.total_duration()}s"
        )
 
 
# ── Tool Execution ────────────────────────────────────────────────────────────
 
def execute_tool(tool_name, arguments, state):
    state.tool_calls_made += 1
 
    if tool_name == "search_pois":
        city      = arguments.get("city", state.city)
        interests = arguments.get("interests", state.interests)
        radius_km = float(arguments.get("radius_km", 2))
        limit     = int(arguments.get("limit", 20))
        if state.fast_mode:
            limit = min(limit, FAST_POI_LIMIT)
 
        if state.location is None:
            state.location = geocode_city(city)
        if state.location is None:
            return json.dumps({"error": f"Could not geocode city: {city}"})
 
        pois = search_pois(
            lat=state.location["lat"],
            lon=state.location["lon"],
            interests=tuple(interests),
            radius_m=int(radius_km * 1000),
            limit=limit,
        )
 
        existing_names = {p["name"] for p in state.pois_discovered}
        new_pois = [p for p in pois if p["name"] not in existing_names]
        state.pois_discovered.extend(new_pois)
 
        result = [
            {"name": p["name"], "category": p["category"],
             "lat": p["lat"], "lon": p["lon"]}
            for p in pois
        ]
        return json.dumps({"pois_found": len(result), "places": result})
 
    elif tool_name == "retrieve_guides":
        city  = arguments.get("city", state.city)
        query = arguments.get("query", "things to do")
        top_k = int(arguments.get("top_k", 3))
        if state.fast_mode:
            top_k = min(top_k, FAST_RAG_TOP_K)
 
        rag_result = get_travel_context(city, query, top_k=top_k)
        if not rag_result["found"]:
            return json.dumps({"error": rag_result.get("error", "Guide not found")})
 
        state.guide_chunks.extend(rag_result["results"])
        passages = [{"score": r["score"], "text": r["text"]} for r in rag_result["results"]]
        return json.dumps({
            "article": rag_result["title"],
            "url": rag_result["url"],
            "passages_retrieved": len(passages),
            "passages": passages,
        })
 
    else:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
 
 
# ── Agent Loop ────────────────────────────────────────────────────────────────
 
def run_agent(
    city,
    days,
    interests,
    openai_api_key,
    model=DEFAULT_MODEL,
    pace="moderate",
    constraints=None,
    fast_mode=False,
    on_step=None,
    provider="groq",   # "groq" or "openai"
):
    """
    Main agent loop using chat.completions API (works with Groq and OpenAI).
 
    For Groq (free): provider="groq", model="llama-3.3-70b-versatile"
    For OpenAI:      provider="openai", model="gpt-4o-mini"
    """
    # Choose base URL based on provider
    base_url = GROQ_BASE_URL if provider == "groq" else None
    client = OpenAI(api_key=openai_api_key, base_url=base_url)
 
    constraints = constraints or []
    state = AgentState(city=city, days=days, interests=interests,
                       pace=pace, constraints=constraints)
    state.fast_mode = fast_mode
 
    effective_max_steps = FAST_MAX_STEPS if fast_mode else MAX_STEPS
 
    # Build user message
    constraint_str = f" Special requirements: {', '.join(constraints)}." if constraints else ""
    pace_desc = {
        "relaxed":  "a relaxed pace — max 2-3 activities per day, long breaks, no rushing",
        "moderate": "a moderate pace — 3-4 activities per day with time to explore",
        "packed":   "a packed pace — 5-6 activities per day, maximising every hour",
    }.get(pace, "a moderate pace")
 
    user_message = (
        f"Plan a {days}-day trip to {city}. "
        f"I am interested in: {', '.join(interests)}. "
        f"Travel pace: {pace_desc}.{constraint_str} "
        f"First search for real POIs, then get travel guide context, "
        f"then write a detailed day-by-day itinerary. "
        f"For each place include: what it is, why I should visit it, and how long to spend there."
    )
 
    # Chat completions format uses a messages list
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_message},
    ]
 
    state.add_trace("user_message", user_message)
    final_text = None
 
    # ── Agent loop ────────────────────────────────────────────────────────
    while state.steps < effective_max_steps:
        state.steps += 1
        state.add_trace("model_call", f"Calling {model} (step {state.steps})")
 
        if on_step:
            on_step({"type": "model_call", "step": state.steps,
                     "duration": state.trace[-1]["duration"],
                     "elapsed":  state.trace[-1]["elapsed"],
                     "state_summary": state.to_summary()})
 
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception as e:
            return {
                "success": False,
                "itinerary": None,
                "state": state,
                "error": f"API error: {e}",
            }
 
        msg = response.choices[0].message
 
        # ── Check for tool calls ──────────────────────────────────────────
        if not msg.tool_calls:
            # No tool calls → model produced the final text response
            final_text = msg.content or ""
            state.add_trace("final", final_text)
            if on_step:
                on_step({"type": "final", "step": state.steps,
                         "duration": state.trace[-1]["duration"],
                         "elapsed":  state.trace[-1]["elapsed"]})
            break
 
        # ── Add assistant message with tool calls to history ──────────────
        messages.append(msg)
 
        # ── Execute each tool call ────────────────────────────────────────
        for tool_call in msg.tool_calls:
            tool_name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {}
 
            state.add_trace(
                "tool_call",
                f"Calling tool: {tool_name}",
                {"tool": tool_name, "arguments": arguments},
            )
            if on_step:
                on_step({"type": "tool_call", "step": state.steps,
                         "tool": tool_name, "arguments": arguments,
                         "duration": state.trace[-1]["duration"],
                         "elapsed":  state.trace[-1]["elapsed"]})
 
            tool_result = execute_tool(tool_name, arguments, state)
 
            state.add_trace(
                "tool_result",
                f"Tool {tool_name} returned result",
                {"tool": tool_name, "result_preview": tool_result[:300]},
            )
            if on_step:
                on_step({"type": "tool_result", "step": state.steps,
                         "tool": tool_name, "result_preview": tool_result[:300],
                         "duration": state.trace[-1]["duration"],
                         "elapsed":  state.trace[-1]["elapsed"]})
 
            # Feed result back using chat completions "tool" role
            messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "content":      tool_result,
            })
 
    # ── Max steps reached without a final response ────────────────────────
    if final_text is None:
        state.add_trace("max_steps", f"Stopped after {state.steps} steps")
        return {
            "success": False,
            "itinerary": None,
            "state": state,
            "error": f"Agent stopped after {state.steps} steps without finishing. Try a shorter trip.",
        }
 
    return {
        "success":        True,
        "itinerary":      final_text,
        "state":          state,
        "error":          None,
        "total_duration": state.total_duration(),
        "fast_mode":      fast_mode,
    }
 