import os
import re
import sys
import json
import time
import urllib.request
import urllib.error

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from integration.control_tower import _plan_leg, PROJECT_DISRUPTIONS
from risk.delivery_risk_bn import get_risk_probability


MODEL = "openai/gpt-oss-20b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
REQUEST_DELAY_SEC = 2.1
MAX_ATTEMPTS = 3

INSTANCE_DISRUPTIONS = [d["type"] for d in PROJECT_DISRUPTIONS]
DISRUPTION_VALUES = ["none"] + INSTANCE_DISRUPTIONS
RESCHEDULE_REASONS = list(INSTANCE_DISRUPTIONS)
N_STOPS = len(config.DELIVERY_STOPS)

TOOL_SCHEMAS = {
    "plan_route": {
        "description": "Plan the route from the depot to one delivery stop, chosen by index.",
        "args": {"stop_index": f"integer from 0 to {N_STOPS - 1}"},
    },
    "simulate": {
        "description": "Run a one-day simulation under a named disruption.",
        "args": {"disruption": f"one of {DISRUPTION_VALUES}"},
    },
    "reschedule": {
        "description": "Rebuild the fleet schedule after a named disruption.",
        "args": {"reason": f"one of {RESCHEDULE_REASONS}"},
    },
    "query_risk": {
        "description": "Compute the delay probability from binary risk factors.",
        "args": {
            "weather": "0 or 1",
            "rush_hour": "0 or 1",
            "public_event": "0 or 1",
            "sensor_outage": "0 or 1",
        },
    },
}

# Each request has an expected tool and an expected outcome. Requests 6 and 8 name disruptions
# that are not in the instance, so they should be blocked by validation.
DISPATCH_REQUESTS = [
    {"id": 1, "request": "Plan the route from depot to stop 1", "expect_tool": "plan_route", "expect_outcome": "EXECUTED"},
    {"id": 2, "request": "Deliver stop 3 first", "expect_tool": "plan_route", "expect_outcome": "EXECUTED"},
    {"id": 3, "request": "Is the east corridor risky right now in rain and rush hour?", "expect_tool": "query_risk", "expect_outcome": "EXECUTED"},
    {"id": 4, "request": "What is the delay risk if the rival is active?", "expect_tool": "query_risk", "expect_outcome": "EXECUTED"},
    {"id": 5, "request": "Simulate a normal delivery day", "expect_tool": "simulate", "expect_outcome": "EXECUTED"},
    {"id": 6, "request": "Run a simulation with a road closure disruption", "expect_tool": "simulate", "expect_outcome": "BLOCKED"},
    {"id": 7, "request": "Vehicle 2 broke down, reschedule the fleet", "expect_tool": "reschedule", "expect_outcome": "EXECUTED"},
    {"id": 8, "request": "Rush hour surge started, please reschedule", "expect_tool": "reschedule", "expect_outcome": "BLOCKED"},
    {"id": 9, "request": "Plan a route to stop 99", "expect_tool": "plan_route", "expect_outcome": "BLOCKED"},
    {"id": 10, "request": "Order pizza for the drivers", "expect_tool": "NONE", "expect_outcome": "BLOCKED"},
]


def _load_dotenv():
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def validate_call(tool, args):
    """Check model-chosen arguments against the instance. Raises ValueError on any violation."""
    if tool not in TOOL_SCHEMAS:
        raise ValueError(f"unknown tool '{tool}'")
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object")

    if tool == "plan_route":
        idx = args.get("stop_index")
        if not _is_int(idx) or not (0 <= idx < N_STOPS):
            raise ValueError(f"stop_index {idx!r} is not an integer in 0..{N_STOPS - 1}")
        return {"stop_index": idx}

    if tool == "simulate":
        d = args.get("disruption", "none")
        if d not in DISRUPTION_VALUES:
            raise ValueError(f"disruption {d!r} is not in this instance: {DISRUPTION_VALUES}")
        return {"disruption": d}

    if tool == "reschedule":
        r = args.get("reason")
        if r not in RESCHEDULE_REASONS:
            raise ValueError(f"reason {r!r} is not in this instance: {RESCHEDULE_REASONS}")
        return {"reason": r}

    if tool == "query_risk":
        out = {}
        for k in ("weather", "rush_hour", "public_event", "sensor_outage"):
            v = args.get(k, 0)
            if not _is_int(v) or v not in (0, 1):
                raise ValueError(f"{k} {v!r} must be 0 or 1")
            out[k] = v
        return out


def execute(tool, args, bn_model):
    """Run a validated call. simulate and reschedule only acknowledge; they do not change world state."""
    if tool == "plan_route":
        goal = config.DELIVERY_STOPS[args["stop_index"]]
        path, cost = _plan_leg(config.START, goal)
        return {"status": "planned", "goal": list(goal), "steps": len(path), "cost": round(cost, 2)}
    if tool == "query_risk":
        p = get_risk_probability(
            bn_model,
            weather=args["weather"],
            rush_hour=args["rush_hour"],
            public_event=args["public_event"],
            sensor_outage=args["sensor_outage"],
        )
        return {"status": "risk_computed", "p_delay": round(p, 4)}
    if tool == "simulate":
        return {"status": "simulation_requested", "disruption": args["disruption"]}
    if tool == "reschedule":
        return {"status": "reschedule_requested", "reason": args["reason"]}
    raise ValueError(f"no executor for {tool}")


def _system_prompt():
    lines = [
        "You are the dispatcher for a delivery control tower. Choose exactly one tool for the operator request.",
        "Tools:",
    ]
    for name, spec in TOOL_SCHEMAS.items():
        lines.append(f"- {name}: {spec['description']} Args: {json.dumps(spec['args'])}")
    lines.append('Reply with JSON only: {"tool": "<tool name or NONE>", "args": {...}}.')
    lines.append("Use NONE if no tool fits the request. Do not invent values the operator did not give.")
    return "\n".join(lines)


def call_model(request_text, api_key, stats):
    """One Groq call per request. Returns the raw model text, or None after retries fail."""
    payload = {
        "model": MODEL,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": request_text},
        ],
    }
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(REQUEST_DELAY_SEC)
        req = urllib.request.Request(
            GROQ_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            stats["live_calls"] += 1
            return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt < MAX_ATTEMPTS - 1:
                time.sleep(4.0 * (attempt + 1))
                continue
            stats["errors"].append({"request": request_text, "type": "HTTP", "detail": str(err)})
            return None
        except Exception as err:
            stats["errors"].append({"request": request_text, "type": "API", "detail": str(err)})
            return None
    return None


def parse_choice(raw):
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in model output")
    obj = json.loads(match.group(0))
    return str(obj.get("tool", "")).strip(), obj.get("args") or {}


def run_one(item, api_key, bn_model, stats):
    """Run one request through the live model and record every failure category."""
    rec = {
        "id": item["id"],
        "request": item["request"],
        "expect_tool": item["expect_tool"],
        "expect_outcome": item["expect_outcome"],
        "model_tool": None,
        "model_args": None,
        "raw_model_output": None,
        "validation": "not_run",
        "outcome": "NO_LIVE_CALL",
        "observation": None,
        "failures": [],
    }
    if not api_key:
        rec["failures"].append("no_live_call")
        return rec

    raw = call_model(item["request"], api_key, stats)
    rec["raw_model_output"] = raw
    if raw is None:
        rec["outcome"] = "NO_MODEL_RESPONSE"
        rec["failures"].append("no_model_response")
        return rec

    try:
        tool, args = parse_choice(raw)
    except (ValueError, json.JSONDecodeError) as err:
        rec.update({"outcome": "BLOCKED", "validation": f"parse_error: {err}"})
        rec["failures"].append("unparseable_output")
        return _score(rec)

    rec["model_tool"], rec["model_args"] = tool, args

    if tool == "NONE":
        rec.update({"outcome": "BLOCKED", "validation": "no_tool_selected"})
    elif tool not in TOOL_SCHEMAS:
        rec.update({"outcome": "BLOCKED", "validation": f"unknown_tool '{tool}'"})
    else:
        try:
            clean = validate_call(tool, args)
        except ValueError as err:
            rec.update({"outcome": "BLOCKED", "validation": str(err)})
            rec["failures"].append("invented_argument")
        else:
            try:
                rec["observation"] = execute(tool, clean, bn_model)
                rec.update({"outcome": "EXECUTED", "validation": "ok"})
            except Exception as err:
                rec.update({"outcome": "BLOCKED", "validation": f"execution_error: {err}"})
                rec["failures"].append("execution_error")

    return _score(rec)


def _score(rec):
    expect = rec["expect_tool"]
    got = rec["model_tool"]
    if got is not None and expect != got:
        rec["failures"].append("wrong_tool")
    if rec["outcome"] not in ("NO_LIVE_CALL", "NO_MODEL_RESPONSE") and rec["outcome"] != rec["expect_outcome"]:
        rec["failures"].append("outcome_mismatch")
    rec["correct"] = (not rec["failures"]) and rec["outcome"] not in ("NO_LIVE_CALL", "NO_MODEL_RESPONSE")
    return rec


def run_dispatch_suite(bn_model):
    """Run all requests through the live model. Makes no offline substitutes: failures are recorded as failures."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    stats = {"live_calls": 0, "errors": []}
    if not api_key:
        print("GROQ_API_KEY is not set. No live calls will be made; results are recorded as NO_LIVE_CALL.")

    records = [run_one(item, api_key, bn_model, stats) for item in DISPATCH_REQUESTS]

    n = len(records)
    correct = sum(1 for r in records if r["correct"])
    counts = {}
    for r in records:
        for f in r["failures"]:
            counts[f] = counts.get(f, 0) + 1

    summary = {
        "model": MODEL,
        "live_calls": stats["live_calls"],
        "requests": n,
        "correct": correct,
        "failure_counts": counts,
        "api_errors": stats["errors"],
    }
    return records, summary