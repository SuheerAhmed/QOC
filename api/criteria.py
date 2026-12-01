"""QACE scoring criteria by call category — editable, versioned, persisted.

Builtin templates seed `config/criteria.json` on first use. Each run snapshots
the parameters used at score time (see reevaluation); editing/deleting here
only affects new evaluations.
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CRITERIA_PATH = ROOT / "config" / "criteria.json"

_LOCK = threading.RLock()

# --- Builtin seed (used once to create the store) ----------------------------

_SEED_COMMON: dict[str, dict[str, Any]] = {
    "greeting_opening": {
        "name": "Greeting & opening",
        "max_points": 5,
        "rule": "Agent greets the customer, states name/department, and offers assistance.",
    },
    "verification_kyc": {
        "name": "Customer verification / KYC",
        "max_points": 15,
        "rule": "Agent verifies required identity details (e.g. name, CNIC, DOB, account) before sensitive actions.",
    },
    "active_listening": {
        "name": "Active listening & understanding",
        "max_points": 10,
        "rule": "Agent acknowledges the request, clarifies when needed, and restates understanding.",
    },
    "process_adherence": {
        "name": "Process & policy adherence",
        "max_points": 20,
        "rule": "Agent follows the approved process for the product/issue and does not give incorrect policy advice.",
    },
    "accuracy_information": {
        "name": "Accuracy of information",
        "max_points": 15,
        "rule": "Information provided is correct, complete, and aligned with bank guidelines.",
    },
    "empathy_tone": {
        "name": "Empathy & professional tone",
        "max_points": 10,
        "rule": "Agent remains courteous, calm, and empathetic throughout the call.",
    },
    "hold_transfer": {
        "name": "Hold / transfer handling",
        "max_points": 10,
        "rule": "If hold/transfer is used, agent seeks permission, explains reason, and returns appropriately. N/A if unused.",
        "allow_na": True,
    },
    "resolution_ownership": {
        "name": "Resolution & ownership",
        "max_points": 10,
        "rule": "Agent owns the issue, provides next steps/timeline, or correctly escalates with a reference.",
    },
    "call_closure": {
        "name": "Call closure",
        "max_points": 5,
        "rule": "Agent summarizes, asks if further help is needed, and closes politely.",
    },
}

_SEED_OUTBOUND = {
    "disclosure_purpose": {
        "name": "Purpose disclosure",
        "max_points": 10,
        "rule": "Agent clearly states the purpose of the outbound call and obtains consent to continue where required.",
    },
}

_SEED_ONLINE = {
    "auth_challenge": {
        "name": "Authorization challenge",
        "max_points": 15,
        "rule": "Agent correctly challenges/authenticates the transaction and confirms customer consent.",
    },
    "fraud_alert_handling": {
        "name": "Fraud / risk handling",
        "max_points": 10,
        "rule": "Agent handles suspected fraud/risk cues per policy and does not approve unsafe actions.",
        "allow_na": True,
    },
}

_SEED_BANK = {**_SEED_COMMON, **_SEED_OUTBOUND, **_SEED_ONLINE}

_SEED_LAYOUT: dict[str, dict[str, Any]] = {
    "inbound": {
        "label": "Inbound",
        "parameter_ids": [
            "greeting_opening",
            "verification_kyc",
            "active_listening",
            "process_adherence",
            "accuracy_information",
            "empathy_tone",
            "hold_transfer",
            "resolution_ownership",
            "call_closure",
        ],
    },
    "outbound": {
        "label": "Outbound",
        "parameter_ids": [
            "greeting_opening",
            "disclosure_purpose",
            "verification_kyc",
            "active_listening",
            "process_adherence",
            "accuracy_information",
            "empathy_tone",
            "hold_transfer",
            "resolution_ownership",
            "call_closure",
        ],
    },
    "online_authorization": {
        "label": "Online authorization",
        "parameter_ids": [
            "greeting_opening",
            "verification_kyc",
            "auth_challenge",
            "fraud_alert_handling",
            "process_adherence",
            "accuracy_information",
            "empathy_tone",
            "resolution_ownership",
            "call_closure",
        ],
    },
}

RULE_MIN_CHARS = 40
NAME_MIN_CHARS = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _param_from_seed(pid: str) -> dict[str, Any]:
    meta = deepcopy(_SEED_BANK[pid])
    meta["id"] = pid
    meta.setdefault("allow_na", False)
    meta["max_points"] = float(meta["max_points"])
    return meta


def _seed_store() -> dict[str, Any]:
    categories: dict[str, Any] = {}
    for key, layout in _SEED_LAYOUT.items():
        params = [_param_from_seed(pid) for pid in layout["parameter_ids"]]
        categories[key] = {
            "label": layout["label"],
            "parameters": params,
        }
    return {
        "revision": 1,
        "version": "qace-v1",
        "updated_at": _utc_now(),
        "categories": categories,
    }


def normalize_category(category: str) -> str:
    key = (category or "inbound").strip().lower().replace(" ", "_").replace("-", "_")
    if key in {"online", "online_auth", "onlineauth"}:
        key = "online_authorization"
    return key


def _slugify(name: str) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:48] or "param"


def validate_parameter_fields(
    *,
    name: str,
    rule: str,
    max_points: float,
    allow_na: bool = False,
) -> list[str]:
    errors: list[str] = []
    if len((name or "").strip()) < NAME_MIN_CHARS:
        errors.append(f"Name must be at least {NAME_MIN_CHARS} characters")
    if len((rule or "").strip()) < RULE_MIN_CHARS:
        errors.append(
            f"Rule must explain how to score this parameter "
            f"(at least {RULE_MIN_CHARS} characters)"
        )
    try:
        pts = float(max_points)
    except (TypeError, ValueError):
        errors.append("Max points must be a number")
        return errors
    if pts <= 0 or pts > 100:
        errors.append("Max points must be between 0 (exclusive) and 100")
    if not isinstance(allow_na, bool):
        errors.append("allow_na must be true or false")
    return errors


def _load_raw() -> dict[str, Any]:
    with _LOCK:
        if not CRITERIA_PATH.exists():
            store = _seed_store()
            _write_raw(store)
            return store
        try:
            data = json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            store = _seed_store()
            _write_raw(store)
            return store
        if not isinstance(data, dict) or "categories" not in data:
            store = _seed_store()
            _write_raw(store)
            return store
        return data


def _write_raw(store: dict[str, Any]) -> None:
    CRITERIA_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CRITERIA_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(CRITERIA_PATH)


def _bump(store: dict[str, Any]) -> None:
    rev = int(store.get("revision") or 1) + 1
    store["revision"] = rev
    store["version"] = f"qace-v{rev}"
    store["updated_at"] = _utc_now()


def _category_or_raise(store: dict[str, Any], category: str) -> tuple[str, dict[str, Any]]:
    key = normalize_category(category)
    cats = store.get("categories") or {}
    if key not in cats:
        raise KeyError(f"Unknown call category: {category}")
    return key, cats[key]


def get_store_meta() -> dict[str, Any]:
    store = _load_raw()
    return {
        "version": store.get("version") or "qace-v1",
        "revision": int(store.get("revision") or 1),
        "updated_at": store.get("updated_at"),
    }


def get_template(category: str) -> dict[str, Any]:
    store = _load_raw()
    key, cat = _category_or_raise(store, category)
    params = []
    for p in cat.get("parameters") or []:
        if not isinstance(p, dict) or not p.get("id"):
            continue
        item = deepcopy(p)
        item["id"] = str(item["id"])
        item["name"] = str(item.get("name") or item["id"])
        item["rule"] = str(item.get("rule") or "")
        item["max_points"] = float(item.get("max_points") or 0)
        item["allow_na"] = bool(item.get("allow_na", False))
        params.append(item)
    return {
        "category": key,
        "label": str(cat.get("label") or key),
        "version": str(store.get("version") or "qace-v1"),
        "parameters": params,
        "total_max_points": sum(p["max_points"] for p in params),
    }


CALL_CATEGORIES = [
    {"id": "inbound", "label": "Inbound"},
    {"id": "outbound", "label": "Outbound"},
    {"id": "online_authorization", "label": "Online authorization"},
]


def list_templates() -> list[dict[str, Any]]:
    # Refresh labels/versions from store
    out = []
    for c in CALL_CATEGORIES:
        try:
            t = get_template(c["id"])
            out.append(t)
        except KeyError:
            continue
    return out


def list_parameters(category: str) -> list[dict[str, Any]]:
    return get_template(category)["parameters"]


def _unique_id(existing: set[str], base: str) -> str:
    if base not in existing:
        return base
    n = 2
    while f"{base}_{n}" in existing:
        n += 1
    return f"{base}_{n}"


def add_parameter(
    category: str,
    *,
    name: str,
    rule: str,
    max_points: float,
    allow_na: bool = False,
    param_id: str | None = None,
) -> dict[str, Any]:
    errors = validate_parameter_fields(
        name=name, rule=rule, max_points=max_points, allow_na=allow_na
    )
    if errors:
        raise ValueError("; ".join(errors))
    with _LOCK:
        store = _load_raw()
        key, cat = _category_or_raise(store, category)
        params = list(cat.get("parameters") or [])
        existing = {str(p.get("id")) for p in params if isinstance(p, dict)}
        base = _slugify(param_id or name)
        pid = _unique_id(existing, base)
        item = {
            "id": pid,
            "name": name.strip(),
            "rule": rule.strip(),
            "max_points": float(max_points),
            "allow_na": bool(allow_na),
        }
        params.append(item)
        cat["parameters"] = params
        _bump(store)
        _write_raw(store)
        return {"parameter": item, "template": get_template(key), "meta": get_store_meta()}


def update_parameter(
    category: str,
    param_id: str,
    *,
    name: str | None = None,
    rule: str | None = None,
    max_points: float | None = None,
    allow_na: bool | None = None,
) -> dict[str, Any]:
    with _LOCK:
        store = _load_raw()
        key, cat = _category_or_raise(store, category)
        params = list(cat.get("parameters") or [])
        hit: dict[str, Any] | None = None
        for p in params:
            if isinstance(p, dict) and str(p.get("id")) == param_id:
                hit = p
                break
        if hit is None:
            raise KeyError(f"Parameter not found: {param_id}")
        new_name = name.strip() if name is not None else str(hit.get("name") or "")
        new_rule = rule.strip() if rule is not None else str(hit.get("rule") or "")
        new_pts = float(max_points) if max_points is not None else float(hit.get("max_points") or 0)
        new_na = bool(allow_na) if allow_na is not None else bool(hit.get("allow_na", False))
        errors = validate_parameter_fields(
            name=new_name, rule=new_rule, max_points=new_pts, allow_na=new_na
        )
        if errors:
            raise ValueError("; ".join(errors))
        hit["name"] = new_name
        hit["rule"] = new_rule
        hit["max_points"] = new_pts
        hit["allow_na"] = new_na
        cat["parameters"] = params
        _bump(store)
        _write_raw(store)
        return {"parameter": deepcopy(hit), "template": get_template(key), "meta": get_store_meta()}


def delete_parameter(category: str, param_id: str) -> dict[str, Any]:
    with _LOCK:
        store = _load_raw()
        key, cat = _category_or_raise(store, category)
        params = [p for p in (cat.get("parameters") or []) if isinstance(p, dict)]
        keep = [p for p in params if str(p.get("id")) != param_id]
        if len(keep) == len(params):
            raise KeyError(f"Parameter not found: {param_id}")
        if not keep:
            raise ValueError("Cannot delete the last parameter in a category")
        cat["parameters"] = keep
        _bump(store)
        _write_raw(store)
        return {"deleted": param_id, "template": get_template(key), "meta": get_store_meta()}


def review_parameter_rule(
    *,
    name: str,
    rule: str,
    max_points: float = 10,
    allow_na: bool = False,
) -> dict[str, Any]:
    """Optional LLM assist — never blocks save. Returns structured feedback."""
    local_errors = validate_parameter_fields(
        name=name, rule=rule, max_points=max_points, allow_na=allow_na
    )
    if local_errors:
        return {
            "status": "needs_work",
            "ok_to_save": False,
            "issues": local_errors,
            "questions": [],
            "suggested_rule": "",
            "source": "validation",
        }

    import os

    host = (os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    model = (
        os.getenv("PII_OLLAMA_MODEL")
        or os.getenv("LLM_MODEL")
        or "qwen3.8:27b-iq4xs"
    )
    prompt = f"""You review a call-quality scoring parameter for a Pakistani bank QACE tool.
Decide if the RULE is specific enough for an AI evaluator to score agent behavior consistently.

Parameter name: {name.strip()}
Max points: {max_points}
Allow N/A: {allow_na}
Rule:
{rule.strip()}

Return ONLY JSON:
{{
  "status": "clear" | "needs_work" | "uncertain",
  "issues": ["short issue", ...],
  "questions": ["question for the author if uncertain", ...],
  "suggested_rule": "improved rule text, or empty if clear"
}}
Rules for you:
- clear = scorable (what good/partial/fail looks like is understandable).
- needs_work = too vague / missing fail or N/A guidance when relevant.
- uncertain = ask 1-2 clarifying questions; still suggest a tighter rule if possible.
- Keep suggested_rule in English, 1-3 sentences, actionable.
- Do not invent bank policy facts."""

    try:
        body = json.dumps(
            {
                "model": model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.1, "num_predict": 600},
                "messages": [
                    {
                        "role": "system",
                        "content": "You help author clear scoring rubrics. Reply with JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = ((data.get("message") or {}).get("content") or "").strip()
        parsed = _parse_review_json(raw)
        if not parsed:
            return {
                "status": "uncertain",
                "ok_to_save": True,
                "issues": ["AI review returned an unreadable response"],
                "questions": ["Can you re-check the rule wording?"],
                "suggested_rule": "",
                "source": "ollama",
            }
        status = str(parsed.get("status") or "uncertain").lower()
        if status not in {"clear", "needs_work", "uncertain"}:
            status = "uncertain"
        return {
            "status": status,
            "ok_to_save": True,  # assist only — never block
            "issues": [str(x) for x in (parsed.get("issues") or []) if str(x).strip()][:6],
            "questions": [str(x) for x in (parsed.get("questions") or []) if str(x).strip()][:4],
            "suggested_rule": str(parsed.get("suggested_rule") or "").strip(),
            "source": "ollama",
        }
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
        return {
            "status": "uncertain",
            "ok_to_save": True,
            "issues": [f"AI review unavailable ({exc}) — you can still save"],
            "questions": [],
            "suggested_rule": "",
            "source": "offline",
        }


def _parse_review_json(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    cleaned = re.sub(
        r"<think(?:ing)?>.*?</think(?:ing)?>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# Back-compat alias used in older docs/comments
CRITERIA_VERSION = "qace-v1"
