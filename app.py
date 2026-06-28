
"""
Trip Planner AI Agent - Main Streamlit Application
Capstone Project: Step 6 - Interactive Map Visualization
"""
 
import json
import datetime
import streamlit as st
from api_clients import (
    geocode_city,
    search_pois,
    test_nominatim,
    test_overpass,
    INTEREST_TO_OSM_TAGS,
)
from wikivoyage_rag import get_travel_context
from agent import run_agent, MAX_STEPS
from map_utils import (
    build_map,
    assign_days_to_pois,
    get_day_options,
    get_day_legend,
    MAP_STYLES,
)
from refine_agent import (
    refine_itinerary,
    make_history_entry,
    save_to_disk,
)
from feedback import (
    record_feedback,
    get_feedback_stats,
    calculate_boost_scores,
    get_session_votes,
)
from error_handling import (
    validate_trip_inputs,
    validate_refinement_input,
    run_with_timeout,
    categorise_api_error,
    TimeoutError,
)
 
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trip Planner AI",
    page_icon="✈️",
    layout="wide",
)
 
# ── Custom CSS for polished look ──────────────────────────────────────────────
st.markdown("""
<style>
    .itinerary-box {
        background: #1e1e2e;
        border-left: 4px solid #7c6af7;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        line-height: 1.7;
    }
    .day-header {
        font-size: 1.2rem;
        font-weight: 700;
        color: #7c6af7;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .poi-card {
        background: #262637;
        border-radius: 6px;
        padding: 0.6rem 1rem;
        margin: 0.4rem 0;
        border-left: 3px solid #4ade80;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #7c6af7;
    }
    .citation-box {
        background: #1a2a1a;
        border-left: 3px solid #4ade80;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-size: 0.85rem;
        color: #aaa;
        margin-top: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)
 
# ── Session state initialisation ──────────────────────────────────────────────
# These keys persist across page refreshes so the itinerary is not lost.
import uuid
for key, default in {
    "openai_api_key": None,
    "model_choice": "llama-3.3-70b-versatile",
    "provider": "groq",
    "saved_itineraries": [],
    "last_result": None,
    "last_trip_meta": None,
    "refinement_history": [],
    "current_itinerary": None,
    "session_id": str(uuid.uuid4()),
    "voted_pois": set(),
    "fast_mode":  False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default
 
# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")
 
    provider_choice = st.radio(
        "AI Provider",
        ["Groq (Free ✅)", "OpenAI (Paid 💳)"],
        index=0,
        help="Groq is free. OpenAI requires a paid account.",
    )
    is_groq = provider_choice.startswith("Groq")
    st.session_state["provider"] = "groq" if is_groq else "openai"
 
    key_label = "Groq API Key (free)" if is_groq else "OpenAI API Key"
    key_hint  = "gsk_..." if is_groq else "sk-..."
    key_help  = "Get free key at console.groq.com" if is_groq else "Get key at platform.openai.com"
 
    api_key_input = st.text_input(
        key_label,
        type="password",
        placeholder=key_hint,
        help=key_help,
    )
    if api_key_input:
        st.session_state["openai_api_key"] = api_key_input
        st.success("✅ API key saved")
    elif not st.session_state["openai_api_key"]:
        st.warning(f"Enter your {key_label} to use the agent.")
 
    if is_groq:
        model_choice = st.selectbox(
            "Model",
            ["llama-3.3-70b-versatile", "llama3-8b-8192"],
            index=0,
            help="llama-3.3-70b = best quality (free) | llama3-8b = faster",
        )
    else:
        model_choice = st.selectbox(
            "Model",
            ["gpt-4o-mini", "gpt-4o"],
            index=0,
            help="gpt-4o-mini = cheaper | gpt-4o = best quality",
        )
    st.session_state["model_choice"] = model_choice
 
    fast_mode = st.toggle(
        "⚡ Fast Mode",
        value=False,
        help=(
            "Reduces POIs fetched (10 vs 30), RAG passages (2 vs 3), "
            "and max agent steps (5 vs 10). "
            "Results arrive ~40% faster but with less detail."
        ),
    )
    st.session_state["fast_mode"] = fast_mode
    if fast_mode:
        st.caption("⚡ Fast Mode: fewer POIs, fewer guide passages, quicker result.")
 
    st.markdown("---")
 
    # ── Saved itineraries list ────────────────────────────────────────────
    if st.session_state["saved_itineraries"]:
        st.markdown("### 📁 Saved Itineraries")
        for i, saved in enumerate(reversed(st.session_state["saved_itineraries"])):
            st.caption(f"✈️ {saved['city']} · {saved['days']}d · {saved['created_at']}")
    else:
        st.caption("No saved itineraries yet.")
 
    st.markdown("---")
    if st.button("🗑️ Clear Cache", help="Force-refresh geocoding and POI data"):
        st.cache_data.clear()
        st.success("Cache cleared — next search fetches fresh data.")
    st.caption("🔒 API key is session-only — cleared on tab close.")
 
# ── Header ────────────────────────────────────────────────────────────────────
st.title("✈️ Trip Planner AI Agent")
st.markdown("Powered by **Groq or OpenAI function calling**, **OpenStreetMap**, and **Wikivoyage** travel guides.")
st.markdown("---")
 
# ── Connection Status ─────────────────────────────────────────────────────────
with st.expander("🔌 API Connection Status", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        _provider = st.session_state.get("provider", "groq")
        _label    = "Groq API" if _provider == "groq" else "OpenAI API"
        _base_url = "https://api.groq.com/openai/v1" if _provider == "groq" else None
        st.markdown(f"**{_label}**")
        if st.session_state.get("openai_api_key"):
            try:
                from openai import OpenAI as _OAI
                _client = _OAI(api_key=st.session_state["openai_api_key"], base_url=_base_url)
                _client.models.list()
                st.success("✅ Connected")
            except Exception as e:
                st.error(f"❌ {e}")
        else:
            st.info("⏳ Awaiting key")
    with col2:
        st.markdown("**Nominatim**")
        ok, msg = test_nominatim()
        st.success(f"✅ {msg}") if ok else st.error(f"❌ {msg}")
    with col3:
        st.markdown("**Overpass API**")
        ok, msg = test_overpass()
        st.success(f"✅ {msg}") if ok else st.error(f"❌ {msg}")
 
st.markdown("---")
 
# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_agent, tab_poi, tab_rag = st.tabs(["✈️ Plan My Trip", "🔍 POI Search", "📖 Travel Guide (RAG)"])
 
# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — AI Agent (main feature, Step 5 polish)
# ════════════════════════════════════════════════════════════════════════════
with tab_agent:
 
    # ── Input section ─────────────────────────────────────────────────────
    st.subheader("🗺️ Plan Your Trip")
 
    col_dest, col_days, col_pace = st.columns([3, 1, 2])
    with col_dest:
        agent_city = st.text_input(
            "Destination",
            placeholder="e.g. Kyoto, Japan",
            key="agent_city",
        )
    with col_days:
        agent_days = st.number_input("Days", min_value=1, max_value=14, value=3)
    with col_pace:
        agent_pace = st.select_slider(
            "Trip pace",
            options=["relaxed", "moderate", "packed"],
            value="moderate",
            help="Relaxed = 2-3 stops/day · Moderate = 3-4 · Packed = 5-6",
        )
 
    all_interests = list(INTEREST_TO_OSM_TAGS.keys())
    agent_interests = st.multiselect(
        "Your interests",
        options=all_interests,
        default=["attraction", "food", "history"],
        help="Select everything you enjoy — the agent will balance them across days.",
    )
 
    agent_constraints = st.multiselect(
        "Any special requirements? (optional)",
        options=[
            "budget travel", "wheelchair accessible", "family-friendly",
            "vegetarian / vegan food", "avoid crowds", "solo traveller",
            "skip museums", "no nightlife",
        ],
        default=[],
    )
 
    # ── Generate button ───────────────────────────────────────────────────
    st.markdown("")
    if not st.session_state.get("openai_api_key"):
        _prov = st.session_state.get("provider", "groq")
        _key_label = "Groq API key (gsk_...)" if _prov == "groq" else "OpenAI API key (sk-...)"
        st.info(f"👈 Enter your {_key_label} in the sidebar to generate an itinerary.")
 
    if st.button("✈️ Generate My Itinerary", type="primary"):
 
        # ── Pre-flight validation ─────────────────────────────────────────
        is_valid, errors = validate_trip_inputs(
            city=agent_city,
            days=int(agent_days),
            interests=agent_interests,
            openai_api_key=st.session_state.get("openai_api_key", ""),
        )
 
        if not is_valid:
            for err in errors:
                st.error(f"❌ {err}")
        else:
            fast_mode_active = st.session_state.get("fast_mode", False)
            mode_label = "⚡ Fast Mode" if fast_mode_active else "Normal Mode"
            st.markdown("---")
            st.markdown(f"### ⚙️ Agent Execution Trace &nbsp; `{mode_label}`")
 
            # Capture model name — session_state is not accessible from threads
            captured_model = st.session_state.get("model_choice", "llama-3.3-70b-versatile")
 
            # Each step stored as (icon, label, duration_str) — filled by on_step
            # on_step runs inside a background thread so it must NOT call any
            # Streamlit UI methods. It only appends to this plain list.
            live_steps: list[tuple[str, str, str]] = []
 
            def on_step(info):
                """Collect step info — NO Streamlit calls allowed here (runs in thread)."""
                t        = info["type"]
                step     = info.get("step", 0)
                duration = info.get("duration", 0)
                elapsed  = info.get("elapsed", 0)
                dur_str  = f"{duration:.1f}s" if duration else ""
 
                if t == "model_call":
                    icon  = "🧠"
                    label = f"Step {step} — Model thinking ({captured_model})"
                elif t == "tool_call":
                    args     = info.get("arguments", {})
                    args_str = ", ".join(f"{k}={repr(v)}" for k, v in list(args.items())[:3])
                    icon  = "🔧"
                    label = f"Step {step} — `{info['tool']}`({args_str})"
                elif t == "tool_result":
                    preview = info.get("result_preview", "")[:120]
                    icon  = "📦"
                    label = f"Step {step} — Result: {preview}..."
                elif t == "final":
                    icon  = "✅"
                    label = f"Step {step} — Itinerary complete! (total: {elapsed:.1f}s)"
                else:
                    icon  = "ℹ️"
                    label = f"{t}"
 
                live_steps.append((icon, label, dur_str))
 
            # ── Run agent with hard timeout ────────────────────────────────
            timeout_secs = 90 if fast_mode_active else 180
            spinner_msg  = (
                "⚡ Fast Mode — should finish in ~20-30s..."
                if fast_mode_active else
                "Planning your trip — usually takes 30-60 seconds..."
            )
            with st.spinner(spinner_msg):
                try:
                    result = run_with_timeout(
                        run_agent,
                        kwargs=dict(
                            city=agent_city,
                            days=agent_days,
                            interests=agent_interests,
                            openai_api_key=st.session_state.get("openai_api_key", ""),
                            model=captured_model,
                            pace=agent_pace,
                            constraints=agent_constraints,
                            fast_mode=fast_mode_active,
                            on_step=on_step,
                            provider=st.session_state.get("provider", "groq"),
                        ),
                        timeout_seconds=timeout_secs,
                    )
                except TimeoutError as te:
                    err_info = categorise_api_error(te, "Agent")
                    st.error(f"⏱️ **{err_info['message']}**")
                    st.info(f"💡 {err_info['action']}")
                    result = None
                except Exception as e:
                    _active_provider = st.session_state.get("provider", "groq").title()
                    err_info = categorise_api_error(e, _active_provider)
                    st.error(f"❌ **{err_info['message']}**")
                    st.info(f"💡 {err_info['action']}")
                    if err_info["retryable"]:
                        st.caption("This error may be temporary — try again in a moment.")
                    result = None
 
            # ── Render trace table after agent finishes (main thread) ──────
            if live_steps:
                rows = "".join(
                    f"<tr>"
                    f"<td style='padding:3px 8px;font-size:1.1rem'>{ic}</td>"
                    f"<td style='padding:3px 8px;font-size:0.85rem;color:#ddd'>{lb}</td>"
                    f"<td style='padding:3px 8px;font-size:0.75rem;color:#888;text-align:right'>{ds}</td>"
                    f"</tr>"
                    for ic, lb, ds in live_steps
                )
                st.markdown(
                    f"<table style='width:100%;border-collapse:collapse'>{rows}</table>",
                    unsafe_allow_html=True,
                )
            if result is not None:
                st.success("✅ Itinerary generated!")
 
            if result is not None:
                st.session_state["last_result"] = result
                st.session_state["last_trip_meta"] = {
                    "city": agent_city,
                    "days": agent_days,
                    "pace": agent_pace,
                    "interests": agent_interests,
                    "constraints": agent_constraints,
                }
                if result.get("success"):
                    st.session_state["current_itinerary"] = result["itinerary"]
                    st.session_state["refinement_history"] = []
                    st.session_state["voted_pois"] = set()
 
    # ── Display result (persists after generation) ────────────────────────
    result = st.session_state.get("last_result")
    meta   = st.session_state.get("last_trip_meta")
 
    if result:
        st.markdown("---")
 
        if not result["success"]:
            st.error(f"❌ Agent failed: {result['error']}")
        else:
            state = result["state"]
 
            # ── Agent Stats row ───────────────────────────────────────────
            total_dur = result.get("total_duration", 0)
            mode_tag  = "⚡ Fast" if result.get("fast_mode") else "🔬 Normal"
            st.markdown(f"### 📊 Agent Stats &nbsp; `{mode_tag} · {total_dur:.1f}s`")
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Steps", state.steps)
            s2.metric("Tool calls", state.tool_calls_made)
            s3.metric("Places found", len(state.pois_discovered))
            s4.metric("Guide passages", len(state.guide_chunks))
            s5.metric("Total time", f"{total_dur:.1f}s")
 
            st.markdown("---")
 
            # ── Itinerary display ─────────────────────────────────────────
            st.markdown(f"### 🗺️ Your {meta['days']}-Day Trip to {meta['city']}")
            st.caption(
                f"Pace: **{meta['pace']}** · "
                f"Interests: {', '.join(meta['interests'])}"
                + (f" · Constraints: {', '.join(meta['constraints'])}" if meta.get("constraints") else "")
            )
 
            # Render itinerary inside a styled box
            st.markdown(
                f'<div class="itinerary-box">{result["itinerary"].replace(chr(10), "<br>")}</div>',
                unsafe_allow_html=True,
            )
 
            # ── Interactive Map ───────────────────────────────────────────
            if state.pois_discovered:
                st.markdown("---")
                st.markdown("### 🗺️ Interactive Map")
 
                # Controls row — use session state keys so changing them
                # does NOT trigger a full rerun that clears the itinerary
                map_ctrl_col1, map_ctrl_col2, map_ctrl_col3 = st.columns([2, 2, 1])
 
                day_options = get_day_options(
                    state.pois_discovered, result["itinerary"]
                )
                with map_ctrl_col1:
                    selected_day = st.selectbox(
                        "Filter by day",
                        options=day_options,
                        key="map_day_filter",
                    )
                with map_ctrl_col2:
                    map_style = st.selectbox(
                        "Map style",
                        options=list(MAP_STYLES.keys()),
                        index=0,
                        key="map_style_select",
                    )
                with map_ctrl_col3:
                    show_paths = st.checkbox("Show routes", value=True, key="map_show_paths")
 
                # Parse selected_day back to int or "All"
                day_filter = "All" if selected_day == "All" else int(selected_day.replace("Day ", ""))
 
                # Build and render map
                deck = build_map(
                    pois=state.pois_discovered,
                    itinerary_text=result["itinerary"],
                    selected_day=day_filter,
                    map_style=map_style,
                )
 
                if deck:
                    # Remove PathLayer if user unchecked routes
                    if not show_paths:
                        deck.layers = [l for l in deck.layers if l.type != "PathLayer"]
                    st.pydeck_chart(deck, use_container_width=True)
                else:
                    st.info("No POI coordinates available to map.")
 
                # Colour legend
                legend = get_day_legend(state.pois_discovered, result["itinerary"])
                if legend:
                    legend_html = " &nbsp; ".join(
                        f'<span style="display:inline-block;width:12px;height:12px;'
                        f'border-radius:50%;background:{d["color"]};margin-right:4px"></span>'
                        f'<span style="font-size:0.8rem;color:#ccc">{d["label"]}</span>'
                        for d in legend
                    )
                    st.markdown(legend_html, unsafe_allow_html=True)
 
            # ── RAG Citations ─────────────────────────────────────────────
            if state.guide_chunks:
                with st.expander(f"📚 Wikivoyage Sources ({len(state.guide_chunks)} passages used)", expanded=False):
                    for i, chunk in enumerate(state.guide_chunks, 1):
                        st.markdown(
                            f'<div class="citation-box">📖 <b>Passage {i}</b> '
                            f'(relevance: {chunk["score"]:.3f})<br>{chunk["text"][:400]}...</div>',
                            unsafe_allow_html=True,
                        )
 
            # ── Feedback: rate each POI ───────────────────────────────────
            if state.pois_discovered:
                st.markdown("---")
                st.markdown("### 👍 Rate the Places")
                st.markdown(
                    "Your ratings improve future recommendations — "
                    "upvoted places rank higher next time, downvoted ones drop down."
                )
 
                # Load boost scores to show alongside each POI
                city_for_boost = meta["city"].split(",")[0].strip().lower()
                boost_scores   = calculate_boost_scores(city_for_boost)
                voted_this_session = st.session_state["voted_pois"]
 
                # Display POIs in 2 columns with vote buttons
                poi_col1, poi_col2 = st.columns(2)
                for i, poi in enumerate(state.pois_discovered):
                    col = poi_col1 if i % 2 == 0 else poi_col2
                    poi_name     = poi["name"]
                    poi_name_key = poi_name.lower().strip()
                    boost        = boost_scores.get(poi_name_key, 0.0)
                    already_voted = poi_name_key in voted_this_session
 
                    boost_color = "#4ade80" if boost > 0 else ("#f87171" if boost < 0 else "#aaa")
                    boost_label = f"+{boost:.2f}" if boost >= 0 else f"{boost:.2f}"
 
                    with col:
                        with st.container():
                            st.markdown(
                                f'<div class="poi-card">'
                                f'📌 <b>{poi_name}</b> &nbsp; '
                                f'<span style="color:#aaa;font-size:0.8rem">{poi["category"].title()}</span>'
                                f'<br><span style="color:{boost_color};font-size:0.8rem">Boost: {boost_label}</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
 
                            if already_voted:
                                st.caption("✅ Voted this session")
                            else:
                                btn_up_key   = f"up_{i}_{poi_name_key[:20]}"
                                btn_down_key = f"dn_{i}_{poi_name_key[:20]}"
                                up_col, dn_col, _ = st.columns([1, 1, 2])
 
                                with up_col:
                                    if st.button("👍", key=btn_up_key):
                                        record_feedback(
                                            poi_name=poi_name,
                                            city=city_for_boost,
                                            category=poi["category"],
                                            vote="up",
                                            session_id=st.session_state["session_id"],
                                        )
                                        st.session_state["voted_pois"].add(poi_name_key)
                                        st.rerun()
 
                                with dn_col:
                                    if st.button("👎", key=btn_down_key):
                                        record_feedback(
                                            poi_name=poi_name,
                                            city=city_for_boost,
                                            category=poi["category"],
                                            vote="down",
                                            session_id=st.session_state["session_id"],
                                        )
                                        st.session_state["voted_pois"].add(poi_name_key)
                                        st.rerun()
 
                # ── Feedback stats panel ──────────────────────────────────
                with st.expander("📊 Feedback Stats (all sessions)", expanded=False):
                    stats = get_feedback_stats(city_for_boost)
                    s1, s2 = st.columns(2)
                    s1.metric("Total votes recorded", stats["total_votes"])
                    s2.metric("Unique places rated", stats["unique_pois"])
 
                    if stats["top_liked"]:
                        st.markdown("**🏆 Most liked places:**")
                        for name, score in stats["top_liked"]:
                            st.markdown(f"- {name.title()} &nbsp; `+{score:.2f}`")
 
                    if stats["top_disliked"]:
                        st.markdown("**📉 Least liked places:**")
                        for name, score in stats["top_disliked"]:
                            st.markdown(f"- {name.title()} &nbsp; `{score:.2f}`")
 
                    st.caption(
                        "💡 These scores are applied automatically next time you generate "
                        "an itinerary — liked places will appear higher in the results."
                    )
 
            st.markdown("---")
 
            # ── Download & Save buttons ───────────────────────────────────
            st.markdown("### 💾 Save Your Itinerary")
            dl_col, save_col = st.columns(2)
 
            # Build export JSON
            export_data = {
                "generated_at": datetime.datetime.now().isoformat(),
                "trip": {
                    "city": meta["city"],
                    "days": meta["days"],
                    "pace": meta["pace"],
                    "interests": meta["interests"],
                    "constraints": meta.get("constraints", []),
                },
                "itinerary": result["itinerary"],
                "places_found": [
                    {"name": p["name"], "category": p["category"],
                     "lat": p["lat"], "lon": p["lon"]}
                    for p in state.pois_discovered
                ],
                "guide_passages_used": len(state.guide_chunks),
                "agent_stats": {
                    "steps": state.steps,
                    "tool_calls": state.tool_calls_made,
                    "model": st.session_state["model_choice"],
                },
            }
            export_json = json.dumps(export_data, indent=2, ensure_ascii=False)
 
            with dl_col:
                st.download_button(
                    label="⬇️ Download as JSON",
                    data=export_json,
                    file_name=f"itinerary_{meta['city'].replace(' ', '_').replace(',', '')}_{meta['days']}days.json",
                    mime="application/json",
                    help="Download the full itinerary with all POI data as a JSON file.",
                )
 
            with save_col:
                if st.button("📌 Save to Sidebar"):
                    entry = {
                        "city": meta["city"],
                        "days": meta["days"],
                        "itinerary": result["itinerary"],
                        "export": export_data,
                        "created_at": datetime.datetime.now().strftime("%d %b %Y %H:%M"),
                    }
                    st.session_state["saved_itineraries"].append(entry)
                    st.success("✅ Saved! Check the sidebar.")
 
            # ══════════════════════════════════════════════════════════════
            # REFINEMENT SECTION
            # Uses current_itinerary (may have been updated by prior refines)
            # ══════════════════════════════════════════════════════════════
            st.markdown("---")
            st.markdown("### ✏️ Refine Your Itinerary")
            st.markdown(
                "Not happy with something? Ask the AI to adjust it — "
                "you can refine as many times as you like without losing previous work."
            )
 
            # Active itinerary is either the latest refined version or the original
            active_itinerary = (
                st.session_state["current_itinerary"] or result["itinerary"]
            )
 
            ref_col1, ref_col2 = st.columns([2, 1])
            with ref_col1:
                refinement_request = st.text_input(
                    "What would you like to change?",
                    placeholder='e.g. "make Day 2 more outdoorsy" or "add more food stops overall"',
                    key="refinement_input",
                )
            with ref_col2:
                refinement_mode = st.radio(
                    "Scope",
                    options=["Whole trip", "Single day"],
                    horizontal=True,
                    key="refinement_mode",
                )
 
            day_to_refine = None
            if refinement_mode == "Single day":
                day_to_refine = st.number_input(
                    "Which day?",
                    min_value=1,
                    max_value=meta["days"],
                    value=1,
                    key="refinement_day",
                )
 
            # Show refinement count badge
            history = st.session_state["refinement_history"]
            if history:
                st.caption(f"🔄 {len(history)} refinement(s) applied so far.")
 
            if st.button("✨ Apply Refinement", type="primary", key="btn_refine"):
                ref_valid, ref_err = validate_refinement_input(refinement_request)
                if not ref_valid:
                    st.warning(f"⚠️ {ref_err}")
                else:
                    mode_key = "day" if refinement_mode == "Single day" else "full"
 
                    with st.spinner("Refining your itinerary..."):
                        try:
                            refine_result = run_with_timeout(
                                refine_itinerary,
                                kwargs=dict(
                                    current_itinerary=active_itinerary,
                                    pois=state.pois_discovered,
                                    guide_chunks=state.guide_chunks,
                                    refinement_request=refinement_request,
                                    mode=mode_key,
                                    day_num=int(day_to_refine) if day_to_refine else 1,
                                    openai_api_key=st.session_state.get("openai_api_key", ""),
                                    model=st.session_state.get("model_choice", "llama-3.3-70b-versatile"),
                                    provider=st.session_state.get("provider", "groq"),
                                ),
                                timeout_seconds=90,
                            )
                        except TimeoutError:
                            st.error("⏱️ Refinement timed out. Try a simpler request.")
                            refine_result = None
                        except Exception as e:
                            err_info = categorise_api_error(e, "OpenAI")
                            st.error(f"❌ {err_info['message']}")
                            st.info(f"💡 {err_info['action']}")
                            refine_result = None
 
                    if refine_result is not None and refine_result["success"]:
                        # Record history entry
                        entry = make_history_entry(
                            request=refinement_request,
                            mode=mode_key,
                            day_num=int(day_to_refine) if day_to_refine else None,
                            before=active_itinerary,
                            after=refine_result["refined_itinerary"],
                        )
                        st.session_state["refinement_history"].append(entry)
 
                        # Update live itinerary
                        st.session_state["current_itinerary"] = refine_result["refined_itinerary"]
 
                        # Persist to disk
                        saved_path = save_to_disk(
                            city=meta["city"],
                            itinerary=refine_result["refined_itinerary"],
                            history=st.session_state["refinement_history"],
                            meta=meta,
                        )
 
                        st.success(f"✅ Itinerary refined and saved! ({saved_path})")
 
                        # Validation warning
                        v = refine_result["validation"]
                        if v.get("warning"):
                            st.warning(v["warning"])
 
                        # ── Before / After comparison ─────────────────
                        st.markdown("#### 🔍 Before vs. After")
                        before_col, after_col = st.columns(2)
                        with before_col:
                            st.markdown("**Before**")
                            st.markdown(
                                f'<div class="itinerary-box" style="border-color:#555;font-size:0.85rem">'
                                f'{refine_result["original_section"].replace(chr(10), "<br>")[:1500]}...'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        with after_col:
                            st.markdown("**After**")
                            st.markdown(
                                f'<div class="itinerary-box" style="font-size:0.85rem">'
                                f'{refine_result["changed_section"].replace(chr(10), "<br>")[:1500]}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
 
                        # ── Full refined itinerary ─────────────────────
                        st.markdown("#### 📋 Full Refined Itinerary")
                        st.markdown(
                            f'<div class="itinerary-box">'
                            f'{refine_result["refined_itinerary"].replace(chr(10), "<br>")}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
 
            # ── Refinement history log ────────────────────────────────────
            history = st.session_state["refinement_history"]
            if history:
                with st.expander(f"📜 Refinement History ({len(history)} changes)", expanded=False):
                    for i, h in enumerate(reversed(history), 1):
                        ts = h["timestamp"][:19].replace("T", " ")
                        scope = f"Day {h['day']}" if h["mode"] == "day" else "Whole trip"
                        st.markdown(
                            f"**#{len(history) - i + 1}** · {ts} · Scope: {scope}  \n"
                            f"> _{h['request']}_"
                        )
                        st.markdown("---")
 
 
# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — POI Search
# ════════════════════════════════════════════════════════════════════════════
with tab_poi:
    st.subheader("🔍 POI Search Tool")
    st.markdown("Directly search OpenStreetMap for Points of Interest in any city.")
 
    col_city, col_radius = st.columns([3, 1])
    with col_city:
        destination = st.text_input("City", placeholder="e.g. Tokyo, Japan", key="poi_city")
    with col_radius:
        radius_km = st.selectbox("Radius", [1, 2, 5, 10], index=1)
 
    selected_interests = st.multiselect(
        "Interests", options=list(INTEREST_TO_OSM_TAGS.keys()),
        default=["attraction", "food"],
    )
    max_results = st.slider("Max results", 5, 50, 20)
 
    if st.button("🔎 Search POIs", type="primary", key="btn_poi"):
        if not destination.strip():
            st.warning("Enter a destination.")
        elif not selected_interests:
            st.warning("Select at least one interest.")
        else:
            with st.spinner("Searching..."):
                location = geocode_city(destination)
            if not location:
                st.error("City not found. Both Nominatim and Photon geocoding failed.")
                st.info("💡 Try: 'Paris, France' or 'Tokyo, Japan'. Also click 🗑️ Clear Cache in the sidebar and retry.")
            else:
                st.info(f"📍 {location['display_name']} ({location['lat']:.4f}, {location['lon']:.4f})")
                with st.spinner("Fetching POIs from OpenStreetMap..."):
                    pois = search_pois(
                        lat=location["lat"], lon=location["lon"],
                        interests=tuple(selected_interests),
                        radius_m=radius_km * 1000, limit=max_results,
                    )
                if not pois:
                    st.warning("No POIs found. Try a larger radius.")
                else:
                    st.success(f"✅ {len(pois)} places found!")
                    categories = {}
                    for poi in pois:
                        categories.setdefault(poi["category"], []).append(poi)
                    for cat, places in categories.items():
                        with st.expander(f"📌 {cat.title()} ({len(places)})", expanded=True):
                            for p in places:
                                tags = p["tags"]
                                extras = []
                                if tags.get("cuisine"):   extras.append(f"Cuisine: {tags['cuisine']}")
                                if tags.get("opening_hours"): extras.append(f"Hours: {tags['opening_hours']}")
                                if tags.get("website"):   extras.append(f"[Website]({tags['website']})")
                                st.markdown(f"**{p['name']}** — {' · '.join(extras) if extras else 'No extra info'}")
 
# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Wikivoyage RAG
# ════════════════════════════════════════════════════════════════════════════
with tab_rag:
    st.subheader("📖 Travel Guide Search (RAG)")
    st.markdown("Fetch real Wikivoyage guides and find the most relevant passages using TF-IDF.")
 
    col_a, col_b = st.columns([2, 3])
    with col_a:
        rag_city = st.text_input("Destination", placeholder="e.g. Rome", key="rag_city")
    with col_b:
        rag_query = st.text_input(
            "What do you want to know?",
            placeholder="e.g. best museums, local food, transport tips",
            key="rag_query",
        )
    top_k = st.slider("Passages to retrieve", 1, 6, 3)
 
    if st.button("📚 Search Travel Guide", type="primary", key="btn_rag"):
        if not rag_city.strip():
            st.warning("Enter a destination.")
        elif not rag_query.strip():
            st.warning("Enter what you want to know.")
        else:
            with st.spinner("Fetching and indexing Wikivoyage guide..."):
                result = get_travel_context(rag_city, rag_query, top_k=top_k)
 
            if not result["found"]:
                st.error(f"❌ {result['error']}")
            else:
                st.success(
                    f"✅ **[{result['title']}]({result['url']})** — "
                    f"{result['num_chunks']} chunks, top {top_k} retrieved."
                )
                for i, chunk in enumerate(result["results"], 1):
                    with st.expander(f"Passage {i} — Score: {chunk['score']:.4f}", expanded=(i == 1)):
                        st.markdown(chunk["text"])
                st.session_state["rag_context"] = result["results"]
                st.session_state["last_rag_city"] = rag_city
 
    with st.expander("ℹ️ How does RAG work?"):
        st.markdown("""
- **Fetch** → Wikivoyage API returns the full travel guide as HTML
- **Clean** → HTML tags stripped, plain text extracted
- **Chunk** → Split into ~900-character segments with overlap
- **Index** → TF-IDF vectors built with scikit-learn
- **Search** → Cosine similarity finds the most relevant passages
- **Feed to AI** → Top-k passages become agent context
        """)
 
# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Infosys Springboard Capstone Project · Step 10 Complete · Trip Planner AI Agent")
 

