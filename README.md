# ✈️ Trip Planner AI Agent

> **Infosys Springboard Capstone Project**  
> An intelligent AI trip planning application built with function calling, real-time OpenStreetMap data, and Wikivoyage travel guides.  
> **Runs completely free using Groq AI — no paid API needed.**

---

## 📋 Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [API Requirements](#api-requirements)
- [Usage Guide](#usage-guide)
- [Example Outputs](#example-outputs)
- [Deployment](#deployment)
- [Rate Limits](#rate-limits)
- [Troubleshooting](#troubleshooting)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **AI Agent** | Chat completions function calling (Groq or OpenAI) — autonomously searches POIs and fetches travel guides |
| 🗺️ **Live POI Search** | Real-time Points of Interest from OpenStreetMap via Overpass API |
| 📖 **Wikivoyage RAG** | TF-IDF semantic search over real travel guides for grounded recommendations |
| 🗺️ **Interactive Map** | PyDeck visualisation with day-coloured markers, route lines, and tooltips |
| ✏️ **Itinerary Refinement** | Natural language refinement — full trip or single day, with before/after comparison |
| 👍 **Feedback Loop** | Upvote/downvote POIs; boost scores re-rank future recommendations automatically |
| ⚡ **Fast Mode** | Faster results by capping POIs, guide passages, and agent steps |
| 💾 **Persistence** | Itineraries saved to JSON; refinement history tracked across sessions |
| 🛡️ **Error Handling** | Exponential backoff retries, input validation, 3-minute agent timeout |

---

## 🏗️ Architecture

```
User Input (Streamlit UI)
        │
        ▼
┌───────────────────────────────────────────────────┐
│              Input Validation Layer               │
│   (error_handling.py — validate_trip_inputs)      │
└───────────────────────┬───────────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────────┐
│                  Agent Loop                       │
│               (agent.py — run_agent)              │
│                                                   │
│  ┌──────────────────┐    ┌──────────────────────┐ │
│  │ Groq / OpenAI    │◄──►│  Tool Router         │ │
│  │ Chat Completions │    │  execute_tool()       │ │
│  │ (llama-3.3-70b)  │    └──────────┬───────────┘ │
│  └──────────────────┘               │              │
│                           ┌─────────┴──────┐       │
│                           ▼                ▼       │
│                   search_pois      retrieve_guides │
└───────────────────────────────────────────────────┘
                    │                    │
         ┌──────────┘                    └──────────┐
         ▼                                          ▼
┌─────────────────────┐              ┌──────────────────────┐
│   api_clients.py    │              │  wikivoyage_rag.py   │
│                     │              │                      │
│ Nominatim API       │              │ Wikivoyage MediaWiki │
│ (geocoding)         │              │ API → HTML fetch     │
│ + Photon fallback   │              │         +            │
│         +           │              │         +            │
│ Overpass API        │              │ HTML clean → chunks  │
│ (live POIs)         │              │         +            │
│         +           │              │ TF-IDF vectorizer    │
│ Feedback boosts     │              │ (scikit-learn)       │
│ (feedback.py)       │              │         +            │
└─────────────────────┘              │ Cosine similarity    │
                                     │ top-k retrieval      │
                                     └──────────────────────┘
                    │                          │
                    └─────────┬────────────────┘
                              ▼
                ┌─────────────────────────┐
                │      Streamlit UI       │
                │      (app.py)           │
                │                        │
                │  Itinerary display      │
                │  PyDeck map             │  ◄── map_utils.py
                │  Refinement UI          │  ◄── refine_agent.py
                │  Feedback buttons       │  ◄── feedback.py
                │  Download / Save        │
                └─────────────────────────┘
                              │
                    ┌─────────┴──────────┐
                    ▼                    ▼
             itineraries/          feedback.jsonl
             (JSON files)          (vote log)
```

### Data Flow Summary

1. User enters destination, days, pace, and interests
2. Inputs are validated before any API call is made
3. The AI agent calls `search_pois` → Overpass API returns real POI coordinates
4. The AI agent calls `retrieve_guides` → Wikivoyage article is chunked and searched with TF-IDF
5. Groq (or OpenAI) writes a day-by-day itinerary using the real POI names and guide context
6. PyDeck renders an interactive map with colour-coded day routes
7. User rates POIs → scores saved to `feedback.jsonl`
8. Next search automatically re-ranks POIs by feedback boost scores

---

## 📁 Project Structure

```
trip-planner/
│
├── app.py               # Main Streamlit application (all UI)
├── agent.py             # AI agent loop with chat completions function calling
├── api_clients.py       # Nominatim geocoding + Overpass POI search
├── wikivoyage_rag.py    # Fetch → clean → chunk → TF-IDF → semantic search
├── map_utils.py         # PyDeck ScatterplotLayer + PathLayer + zoom calc
├── refine_agent.py      # Full and single-day itinerary refinement
├── feedback.py          # JSONL vote storage + boost score calculation
├── error_handling.py    # Retry, validation, timeout, safe JSON parsing
│
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── itineraries/         # Auto-created — saved itinerary JSON files
└── feedback.jsonl       # Auto-created — vote log (one event per line)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- A **free** Groq API key ([get one at console.groq.com](https://console.groq.com)) — or an OpenAI key if you have one
- Internet connection (for OpenStreetMap and Wikivoyage APIs)

### Installation

```bash
# 1. Create project folder
mkdir trip-planner
cd trip-planner

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

### First Run

1. In the **sidebar**, select **Groq (Free ✅)** as the AI Provider
2. Paste your Groq API key (starts with `gsk_`)
3. Go to the **✈️ Plan My Trip** tab
4. Enter a city (e.g. `Paris, France`), set your days and interests
5. Click **✈️ Generate My Itinerary**

---

## 🔑 API Requirements

| API | Purpose | Cost | Key Required |
|---|---|---|---|
| **Groq API** | AI agent, itinerary generation (default) | **Free** | ✅ `gsk_...` from console.groq.com |
| **OpenAI API** | AI agent alternative (optional) | Paid (~$0.01–0.10/trip) | ✅ `sk-...` from platform.openai.com |
| **Nominatim** | City geocoding (primary) | Free | ❌ None needed |
| **Photon** | City geocoding (automatic fallback if Nominatim fails) | Free | ❌ None needed |
| **Overpass API** | Live Points of Interest | Free | ❌ None needed |
| **Wikivoyage** | Travel guide articles | Free | ❌ None needed |

### Groq Models Available (all free)

| Model | Speed | Quality |
|---|---|---|
| `llama-3.3-70b-versatile` | Fast | Best — recommended |
| `llama3-8b-8192` | Fastest | Good for quick tests |

### OpenAI Cost Estimates (if using OpenAI instead)

| Trip length | Model | Approximate cost |
|---|---|---|
| 3–5 days | gpt-4o-mini | $0.01–0.03 |
| 3–5 days | gpt-4o | $0.03–0.08 |

---

## 📖 Usage Guide

### Planning a Trip

1. Enter your **destination** (city name — add country for accuracy, e.g. `Kyoto, Japan`)
2. Set **number of days** (1–14)
3. Choose your **pace**: Relaxed (2–3 stops/day) · Moderate (3–4) · Packed (5–6)
4. Select **interests**: food, history, outdoors, shopping, entertainment, art, religion, attraction
5. Add optional **constraints**: budget travel, wheelchair accessible, family-friendly, etc.
6. Click **✈️ Generate My Itinerary**

### Refining Your Itinerary

After generation, scroll down to the **✏️ Refine Your Itinerary** section:

- **Whole trip**: "Make it more budget-friendly" / "Add more outdoor activities"
- **Single day**: Select "Single day", choose the day number, e.g. "Day 2 feels too rushed, slow it down"

Each refinement is saved to history so you can compare versions.

### Rating Places

After generation, the **👍 Rate the Places** grid shows every POI the agent found.
Click 👍 or 👎 to rate. Ratings persist in `feedback.jsonl` and automatically improve
future recommendations for the same city.

### Fast Mode

Toggle **⚡ Fast Mode** in the sidebar for quicker results:
- POIs fetched: 10 (vs 30)
- Guide passages: 2 (vs 3)
- Max agent steps: 5 (vs 10)

---

## 📸 Example Outputs

### Example — Paris, 3 Days, Attraction + Food + History (actual output)

```
Day 1:
1. The Louvre (9:00am–12:00pm): One of the world's largest museums, home to the Mona Lisa.
   Book tickets in advance. ⏱ 3 hours
2. Lunch at a traditional French bistro (12:00–1:30pm): Try escargots or confit de canard.
3. Explore the Latin Quarter (2:00–5:00pm): Narrow streets, cafes, Luxembourg Gardens.
4. Dinner at a Parisian bistro (7:00–10:00pm): Classic coq au vin or duck confit.

Day 2:
1. Notre-Dame Cathedral (9:00–10:30am): Stunning Gothic architecture on the Seine.
2. Street food market lunch (11:00am–12:30pm): Crepes, baguettes, local vendors.
3. The Eiffel Tower (1:00–3:00pm): Take the elevator for panoramic city views.
4. Montmartre (4:00–7:00pm): Sacré-Cœur Basilica, street artists, charming cafes.

Day 3:
1. Palace of Versailles (9:00am–12:00pm): Opulent palace with stunning gardens.
2. Lunch at a French bakery (12:00–1:30pm): Croissants, pain au chocolat, baguettes.
3. Musée d'Orsay (2:00–5:00pm): Impressionist art — Monet, Renoir, Van Gogh.
4. Farewell dinner (7:00–10:00pm): Classic Parisian bistro to end your trip.
```

### Example Downloaded JSON

```json
{
  "generated_at": "2026-06-28T13:32:17.238586",
  "trip": {
    "city": "Paris, France",
    "days": 3,
    "pace": "moderate",
    "interests": ["attraction", "food", "history"],
    "constraints": []
  },
  "itinerary": "Day 1: ...",
  "places_found": [],
  "guide_passages_used": 2,
  "agent_stats": {
    "steps": 2,
    "tool_calls": 2,
    "model": "llama-3.3-70b-versatile"
  }
}
```

---

## 🚢 Deployment

### Option 1 — Streamlit Community Cloud (Free, Recommended)

1. Push your project to a **GitHub repository**:
   ```bash
   git init
   git add .
   git commit -m "Trip Planner AI Agent — Infosys Springboard Capstone"
   git remote add origin https://github.com/YOUR_USERNAME/trip-planner.git
   git push -u origin main
   ```

2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**

3. Connect your GitHub repo, set `app.py` as the main file

4. Add your Groq API key as a **Secret** (Settings → Secrets):
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```

5. Click **Deploy** — your app will be live at `https://your-app.streamlit.app`

### Option 2 — Local Network Share

Share with others on the same WiFi:
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
Others access it at `http://YOUR_IP:8501`

### Option 3 — Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

---

## ⚠️ Rate Limits

| Service | Limit | Our handling |
|---|---|---|
| **Groq API** | 30 requests/min (free tier) | Caught as 429, shown to user |
| **Nominatim** | 1 request/second | Results cached 1 hour via `@st.cache_data` |
| **Overpass API** | ~1–2 requests/minute for heavy queries | Results cached 30 min; retry with backoff |
| **Wikivoyage** | No stated limit (be polite) | Results cached 24 hours |

### Caching Strategy

```
geocode_city()      → cached 1 hour   (same city = same coordinates)
search_pois()       → cached 30 min   (POIs don't change often)
fetch_wikivoyage()  → cached 24 hours (articles change rarely)
get_travel_context()→ cached 1 hour   (same query = same passages)
```

Use the **🗑️ Clear Cache** button in the sidebar to force fresh data.

---

## 🛠️ Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `API key looks invalid` | Wrong key format | Groq keys start with `gsk_`, OpenAI keys start with `sk-` |
| `429 rate limit` | Too many requests | Wait a moment and try again; or use Fast Mode |
| `Groq quota exceeded` | Free tier limit hit | Wait a minute — Groq resets limits quickly |
| `City not found` | Nominatim blocked/rate-limited | App automatically retries with Photon fallback; also click 🗑️ Clear Cache in sidebar |
| `No POIs found` | City too small or Overpass slow | Try a larger nearby city or increase radius |
| `Agent timed out` | Slow response | Enable Fast Mode or reduce number of days |
| Map not showing | WebGL blocked | Try a different browser (Chrome recommended) |

---

## 🏛️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| AI Agent | Groq (llama-3.3-70b-versatile) — free; or OpenAI (gpt-4o-mini / gpt-4o) |
| Agent Protocol | Chat Completions API with function calling |
| Maps | PyDeck (deck.gl) with CARTO tile styles |
| Geocoding | OpenStreetMap Nominatim + Photon fallback |
| POI Data | OpenStreetMap Overpass API |
| Travel Guides | Wikivoyage MediaWiki API |
| Semantic Search | scikit-learn TF-IDF + cosine similarity |
| Data Storage | JSON files + JSONL feedback log |
| Error Handling | Custom retry/backoff + threading timeout |

---

## 👤 Author

**SiriValli**  
Infosys Springboard AI/ML Certification Program  
Capstone Project — Trip Planner AI Agent

---

## 📄 License

This project was built as part of the Infosys Springboard certification program.  
OpenStreetMap data is © OpenStreetMap contributors (ODbL licence).  
Wikivoyage content is CC-BY-SA licensed.