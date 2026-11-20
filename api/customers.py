"""Repeat-customer tracking from identifiers found in analysis (local JSON)."""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = ROOT / "runs" / "customers.json"
_lock = threading.Lock()

_CNIC_RE = re.compile(r"\b(\d{5}[-\s]?\d{7}[-\s]?\d|\d{13})\b")
_PHONE_RE = re.compile(r"\b(0?3\d{2}[-\s]?\d{7}|\+?92\d{10})\b")


def extract_customer_keys(text: str) -> list[str]:
    keys: list[str] = []
    for m in _CNIC_RE.finditer(text or ""):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) == 13:
            keys.append(f"cnic:{digits}")
    for m in _PHONE_RE.finditer(text or ""):
        digits = re.sub(r"\D", "", m.group(1))
        if digits.startswith("92") and len(digits) == 12:
            digits = "0" + digits[2:]
        if len(digits) == 11 and digits.startswith("03"):
            keys.append(f"phone:{digits}")
    # stable unique order
    seen: set[str] = set()
    out: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _load() -> dict[str, Any]:
    if not STORE_PATH.is_file():
        return {"customers": {}}
    try:
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("customers"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"customers": {}}


def _save(data: dict[str, Any]) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STORE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def record_customer_interaction(
    *,
    keys: list[str],
    job_id: str,
    display_name: str | None = None,
) -> dict[str, Any]:
    """Upsert customer records; return primary identity stats for this call."""
    if not keys:
        return {
            "keys": [],
            "is_repeat": False,
            "prior_call_count": 0,
            "total_calls": 1,
            "display_name": display_name,
        }

    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        data = _load()
        customers: dict[str, Any] = data.setdefault("customers", {})
        primary = keys[0]
        # Merge aliases onto primary if any key already exists
        existing_id = None
        for k in keys:
            for cid, rec in customers.items():
                aliases = set(rec.get("aliases") or []) | {cid}
                if k in aliases:
                    existing_id = cid
                    break
            if existing_id:
                break
        cid = existing_id or primary
        rec = customers.get(cid) or {
            "aliases": [],
            "call_ids": [],
            "first_seen": now,
            "display_name": None,
        }
        aliases = set(rec.get("aliases") or [])
        aliases.update(keys)
        aliases.add(cid)
        rec["aliases"] = sorted(aliases)
        calls = list(rec.get("call_ids") or [])
        prior = len(calls)
        if job_id not in calls:
            calls.append(job_id)
        rec["call_ids"] = calls
        rec["last_seen"] = now
        if display_name:
            rec["display_name"] = display_name
        customers[cid] = rec
        # Drop duplicate secondary ids if we merged
        for k in list(customers.keys()):
            if k != cid and k in aliases:
                # fold call ids
                other = customers.pop(k)
                for oid in other.get("call_ids") or []:
                    if oid not in rec["call_ids"]:
                        rec["call_ids"].append(oid)
                customers[cid] = rec
        _save(data)

    total = len(rec["call_ids"])
    return {
        "keys": keys,
        "customer_id": cid,
        "is_repeat": prior > 0,
        "prior_call_count": prior,
        "total_calls": total,
        "display_name": rec.get("display_name") or display_name,
    }


def customer_stats() -> dict[str, Any]:
    with _lock:
        data = _load()
    customers = data.get("customers") or {}
    repeat = sum(1 for c in customers.values() if len(c.get("call_ids") or []) > 1)
    return {
        "unique_customers": len(customers),
        "repeat_customers": repeat,
        "total_tracked_calls": sum(len(c.get("call_ids") or []) for c in customers.values()),
    }


def remove_call_from_customers(job_id: str) -> None:
    """Drop a session id from customer call lists; remove empty customer records."""
    with _lock:
        data = _load()
        customers: dict[str, Any] = data.get("customers") or {}
        changed = False
        for cid in list(customers.keys()):
            rec = customers[cid]
            calls = [c for c in (rec.get("call_ids") or []) if c != job_id]
            if len(calls) != len(rec.get("call_ids") or []):
                changed = True
                if not calls:
                    customers.pop(cid, None)
                else:
                    rec["call_ids"] = calls
                    customers[cid] = rec
        if changed:
            data["customers"] = customers
            _save(data)
