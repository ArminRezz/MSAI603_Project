"""Columns on a Native step row, taken from one Raw log entry.

Pair: s01_data_in_native_run.py fills group and split on the Native run row.
This file fills text, agent, err_field, err_text, and the words used for overlap.

Only the keys in TEXT_ORDER become the text column. is_injected is left out.
On a magentic-one final step the ledger is present exactly when that step was injected, so the ledger is left out too.
"""
import json
import re

AGENT_KEYS = ["agent", "agent_name", "agent_id", "name", "speaker", "sender", "source", "role"]
TEXT_ORDER = ["content", "plan", "reasoning", "thought", "action", "code",
              "tool_calls", "tool_call", "tool_actions", "tool", "arguments", "observation",
              "output", "result", "error"]
OBS_KEYS = ["observation", "output", "result"]
ERR_RE = re.compile(r"(traceback|exception|error:|\berror\b|failed|timed out|"
                    r"timeout|not found|invalid|cannot|unable to)", re.I)
WORD_RE = re.compile(r"[a-z0-9]+")


def loadj(x):
    """json.loads that tolerates an already-parsed Raw cell."""
    if x is None or isinstance(x, (dict, list)):
        return x
    try:
        return json.loads(x)
    except Exception:
        return x


def to_text(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return str(v)


def step_agent(e):
    """agent column on a Native step row."""
    for k in AGENT_KEYS:
        v = e.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def step_text(e, max_field=2000):
    """text column on a Native step row."""
    parts = []
    for k in TEXT_ORDER:
        if k not in e:
            continue
        t = to_text(e[k]).strip()
        if not t or t in ("null", "[]", "{}", "None"):
            continue
        parts.append(f"[{k}] {t[:max_field]}")
    return "\n".join(parts)


def err_field(e):
    """err_field column on a Native step row."""
    v = e.get("error")
    return int(v not in (None, "", [], {}, False))


def err_text(e):
    """err_text column on a Native step row."""
    obs = " ".join(to_text(e.get(k)) for k in OBS_KEYS if k in e)
    return int(bool(ERR_RE.search(obs[:4000])))


def words(s):
    """Word set used for the overlap column on a Native step row."""
    return set(WORD_RE.findall(s.lower()))
