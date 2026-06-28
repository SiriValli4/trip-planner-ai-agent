
"""
error_handling.py — Robust Error Handling for Trip Planner AI
 
Provides:
  1. retry_with_backoff   — exponential backoff for flaky APIs
  2. validate_trip_inputs — check user inputs before hitting any API
  3. safe_json_parse      — parse JSON without crashing on bad responses
  4. run_with_timeout     — hard timeout for long-running agent calls
  5. categorise_api_error — turn raw exceptions into helpful user messages
  6. safe_api_call        — one wrapper that combines retry + error handling
"""
 
import time
import json
import threading
import re
import requests
 
 
# ── 1. Exponential Backoff Retry ─────────────────────────────────────────────
 
def retry_with_backoff(
    fn,
    args: tuple = (),
    kwargs: dict = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    retryable_statuses: tuple = (429, 500, 502, 503, 504),
    on_retry=None,   # optional callback(attempt, delay, error) for logging
):
    """
    Call fn(*args, **kwargs) and retry on failure with exponential backoff.
 
    How exponential backoff works:
      - Attempt 1 fails  → wait base_delay × 2^0 = 1s
      - Attempt 2 fails  → wait base_delay × 2^1 = 2s
      - Attempt 3 fails  → wait base_delay × 2^2 = 4s
      - Attempt 4 fails  → raise the final exception
 
    This prevents hammering a rate-limited API and gives it time to recover.
 
    Args:
        fn               : function to call
        args             : positional arguments for fn
        kwargs           : keyword arguments for fn
        max_retries      : total number of attempts (not extra retries)
        base_delay       : starting wait time in seconds
        max_delay        : cap on wait time (never waits longer than this)
        retryable_statuses: HTTP status codes that should trigger a retry
        on_retry         : optional callback called before each retry
 
    Returns the result of fn on success, or raises the last exception.
    """
    kwargs = kwargs or {}
    last_error = None
 
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
 
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else 0
            last_error = e
 
            if status == 429:
                # Rate limited — check for Retry-After header
                retry_after = e.response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(base_delay * (2 ** (attempt - 1)), max_delay)
            elif status in retryable_statuses:
                delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            else:
                # Non-retryable HTTP error (e.g. 404, 400) — fail immediately
                raise
 
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            last_error = e
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
 
        except Exception as e:
            # Non-network errors — don't retry
            raise
 
        if attempt < max_retries:
            if on_retry:
                on_retry(attempt, delay, last_error)
            time.sleep(delay)
 
    raise last_error
 
 
# ── 2. Input Validation ───────────────────────────────────────────────────────
 
VALID_INTERESTS = {
    "food", "history", "outdoors", "shopping",
    "entertainment", "religion", "art", "attraction",
}
 
def validate_trip_inputs(
    city: str,
    days: int,
    interests: list,
    openai_api_key: str = "",
) -> tuple[bool, list[str]]:
    """
    Validate all user inputs before passing them to the agent.
 
    Returns (is_valid: bool, errors: list[str])
    errors is empty when is_valid is True.
 
    Checks:
      - City is not empty and looks like a real place name
      - Days is between 1 and 14
      - At least one interest is selected
      - All interests are from the valid set
      - API key is present and has the right format
    """
    errors = []
 
    # ── City ──────────────────────────────────────────────────────────────
    city = city.strip() if city else ""
    if not city:
        errors.append("Destination city is required.")
    elif len(city) < 2:
        errors.append("City name is too short — please enter a full city name.")
    elif len(city) > 100:
        errors.append("City name is too long — please shorten it.")
    elif re.search(r"[<>{}\[\]\\|^`]", city):
        errors.append("City name contains invalid characters.")
    elif re.match(r"^\d+$", city):
        errors.append("City name cannot be only numbers.")
 
    # ── Days ──────────────────────────────────────────────────────────────
    if not isinstance(days, int) or days < 1:
        errors.append("Number of days must be at least 1.")
    elif days > 14:
        errors.append("Maximum trip length is 14 days.")
 
    # ── Interests ─────────────────────────────────────────────────────────
    if not interests:
        errors.append("Please select at least one interest category.")
    else:
        invalid = [i for i in interests if i not in VALID_INTERESTS]
        if invalid:
            errors.append(f"Unknown interest(s): {', '.join(invalid)}. "
                          f"Valid options: {', '.join(sorted(VALID_INTERESTS))}.")
 
    # ── API key (OpenAI starts with sk-, Groq starts with gsk_) ──────────
    if not openai_api_key:
        errors.append("API key is missing. Please enter it in the sidebar.")
    elif not (openai_api_key.startswith("sk-") or openai_api_key.startswith("gsk_")):
        errors.append("API key looks invalid — OpenAI keys start with 'sk-', Groq keys start with 'gsk_'.")
    elif len(openai_api_key) < 20:
        errors.append("API key is too short — please paste the full key.")
 
    return (len(errors) == 0, errors)
 
 
def validate_refinement_input(request: str) -> tuple[bool, str | None]:
    """
    Validate a refinement request before sending it to the AI.
 
    Returns (is_valid, error_message_or_None).
    """
    request = request.strip() if request else ""
    if not request:
        return False, "Please describe what you'd like to change."
    if len(request) < 5:
        return False, "Refinement request is too short — please be more specific."
    if len(request) > 500:
        return False, "Refinement request is too long (max 500 characters)."
    return True, None
 
 
# ── 3. Safe JSON Parsing ──────────────────────────────────────────────────────
 
def safe_json_parse(text: str, context: str = "") -> tuple[dict | list | None, str | None]:
    """
    Parse a JSON string without crashing.
 
    Returns (parsed_object, error_message).
    If parsing succeeds, error_message is None.
    If parsing fails, parsed_object is None and error_message explains why.
 
    The `context` argument is included in the error message so you know
    which API call produced the bad JSON.
    """
    if not text or not text.strip():
        return None, f"Empty response{' from ' + context if context else ''}."
 
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        # Try to give a specific, helpful message
        snippet = text[:200].replace("\n", " ")
        msg = (
            f"JSON parsing error{' in ' + context if context else ''}: {e.msg} "
            f"at position {e.pos}. "
            f"Response started with: '{snippet}...'"
        )
        return None, msg
 
 
def safe_extract_pois(api_response: dict, context: str = "Overpass API") -> list[dict]:
    """
    Safely extract 'elements' from an Overpass API response dict.
    Returns [] with a printed warning instead of crashing.
    """
    if not isinstance(api_response, dict):
        print(f"[{context}] Expected dict, got {type(api_response)}")
        return []
 
    elements = api_response.get("elements")
    if elements is None:
        print(f"[{context}] Response has no 'elements' key. Keys: {list(api_response.keys())}")
        return []
 
    if not isinstance(elements, list):
        print(f"[{context}] 'elements' is not a list: {type(elements)}")
        return []
 
    return elements
 
 
# ── 4. Timeout Wrapper ────────────────────────────────────────────────────────
 
class TimeoutError(Exception):
    """Raised when a function exceeds the allowed execution time."""
    pass
 
 
def run_with_timeout(fn, args=(), kwargs=None, timeout_seconds: int = 120):
    """
    Run fn(*args, **kwargs) in a background thread.
    If it doesn't finish within timeout_seconds, raise TimeoutError.
 
    Why we use threading: Python's signal-based timeouts only work on the
    main thread. A thread-based approach works everywhere, including Streamlit.
 
    Args:
        fn              : function to run
        args            : positional arguments
        kwargs          : keyword arguments
        timeout_seconds : how long to wait before giving up
 
    Returns the function's return value, or raises TimeoutError.
    """
    kwargs = kwargs or {}
    result_container = [None]
    error_container  = [None]
 
    def target():
        try:
            result_container[0] = fn(*args, **kwargs)
        except Exception as e:
            error_container[0] = e
 
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout_seconds)
 
    if thread.is_alive():
        raise TimeoutError(
            f"Operation timed out after {timeout_seconds} seconds. "
            f"The API may be slow or overloaded — please try again."
        )
 
    if error_container[0] is not None:
        raise error_container[0]
 
    return result_container[0]
 
 
# ── 5. API Error Categoriser ─────────────────────────────────────────────────
 
def categorise_api_error(e: Exception, service: str = "API") -> dict:
    """
    Turn a raw exception into a structured, user-friendly error message.
 
    Returns dict with:
        type     : short error type string
        message  : user-friendly explanation
        action   : what the user can do
        retryable: bool — whether retrying might help
    """
    err_str = str(e).lower()
 
    # HTTP errors
    if isinstance(e, requests.exceptions.HTTPError):
        status = e.response.status_code if e.response is not None else 0
        if status == 429:
            return {
                "type": "rate_limit",
                "message": f"{service} rate limit reached — too many requests.",
                "action": "Wait a few seconds and try again.",
                "retryable": True,
            }
        elif status == 401:
            return {
                "type": "auth_error",
                "message": f"{service} rejected the API key (401 Unauthorized).",
                "action": "Check your API key in the sidebar — it may be invalid or expired.",
                "retryable": False,
            }
        elif status == 403:
            return {
                "type": "forbidden",
                "message": f"{service} access denied (403 Forbidden).",
                "action": "Your API key may not have permission for this operation.",
                "retryable": False,
            }
        elif status == 404:
            return {
                "type": "not_found",
                "message": f"{service} resource not found (404).",
                "action": "The destination or article may not exist. Try a different city name.",
                "retryable": False,
            }
        elif status >= 500:
            return {
                "type": "server_error",
                "message": f"{service} server error ({status}) — the service is temporarily down.",
                "action": "Try again in a few minutes.",
                "retryable": True,
            }
 
    # Connection / network errors
    if isinstance(e, requests.exceptions.ConnectionError):
        return {
            "type": "connection_error",
            "message": f"Could not connect to {service}.",
            "action": "Check your internet connection and try again.",
            "retryable": True,
        }
 
    if isinstance(e, requests.exceptions.Timeout):
        return {
            "type": "timeout",
            "message": f"{service} took too long to respond.",
            "action": "The service may be busy — try again in a moment.",
            "retryable": True,
        }
 
    # Our custom timeout
    if isinstance(e, TimeoutError):
        return {
            "type": "agent_timeout",
            "message": str(e),
            "action": "Try a shorter trip (fewer days) or simpler interests.",
            "retryable": True,
        }
 
    # OpenAI specific
    if "insufficient_quota" in err_str or "billing" in err_str:
        return {
            "type": "quota_exceeded",
            "message": f"{service} quota exceeded — your account has run out of credits.",
            "action": "For Groq: wait a minute (free tier resets quickly). For OpenAI: add credits at platform.openai.com/account/billing.",
            "retryable": False,
        }
 
    if "invalid_api_key" in err_str or "incorrect api key" in err_str:
        return {
            "type": "invalid_key",
            "message": f"Invalid {service} API key.",
            "action": "Groq keys start with gsk_ — OpenAI keys start with sk-. Double-check the key in the sidebar.",
            "retryable": False,
        }
 
    if "context_length" in err_str or "maximum context" in err_str:
        return {
            "type": "context_too_long",
            "message": "The itinerary is too long for the AI model to process.",
            "action": "Try a shorter trip (1-2 days) or fewer interests.",
            "retryable": False,
        }
 
    # Generic fallback
    return {
        "type": "unknown_error",
        "message": f"Unexpected error from {service}: {str(e)[:200]}",
        "action": "Try again. If this keeps happening, check the terminal for details.",
        "retryable": True,
    }
 
 
# ── 6. Safe API Call (combines retry + error categorisation) ─────────────────
 
def safe_api_call(
    fn,
    args: tuple = (),
    kwargs: dict = None,
    service: str = "API",
    max_retries: int = 3,
    base_delay: float = 1.0,
    timeout_seconds: int = 30,
    default=None,
) -> tuple:
    """
    One-stop wrapper: timeout + retry + categorised error.
 
    Returns (result, error_dict).
    On success: (result, None)
    On failure: (default, error_dict from categorise_api_error)
    """
    kwargs = kwargs or {}
    try:
        result = run_with_timeout(
            retry_with_backoff,
            args=(fn,),
            kwargs={
                "args": args,
                "kwargs": kwargs,
                "max_retries": max_retries,
                "base_delay": base_delay,
            },
            timeout_seconds=timeout_seconds,
        )
        return result, None
    except Exception as e:
        return default, categorise_api_error(e, service)
 

