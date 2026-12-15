"""Agent list, plus the campaign and team each agent belongs to."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config" / "agents.json"


def _read() -> dict[str, Any]:
    if not PATH.is_file():
        return {"agents": [], "campaigns": [], "teams": []}
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"agents": [], "campaigns": [], "teams": []}
    return data if isinstance(data, dict) else {"agents": [], "campaigns": [], "teams": []}


def _write(data: dict[str, Any]) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _names(rows: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if not isinstance(rows, list):
        return out
    for row in rows:
        name = str(row or "").strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(name[:80])
        if len(out) >= 40:
            break
    return out


def list_campaigns() -> list[str]:
    return _names(_read().get("campaigns"))


def list_teams() -> list[str]:
    return _names(_read().get("teams"))


def list_agents() -> list[dict[str, str]]:
    data = _read()
    campaigns = {name.lower(): name for name in _names(data.get("campaigns"))}
    teams = {name.lower(): name for name in _names(data.get("teams"))}
    rows = data.get("agents")
    if not isinstance(rows, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        campaign = campaigns.get(str(row.get("campaign") or "").strip().lower(), "")
        team = teams.get(str(row.get("team") or "").strip().lower(), "")
        agent_id = str(row.get("id") or "").strip() or name
        out.append({"id": agent_id[:80], "name": name[:80], "campaign": campaign, "team": team})
    return out


def _store_agents(rows: list[Any], data: dict[str, Any]) -> list[dict[str, str]]:
    campaigns = {name.lower(): name for name in _names(data.get("campaigns"))}
    teams = {name.lower(): name for name in _names(data.get("teams"))}
    clean: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        if isinstance(row, str):
            row = {"name": row}
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        agent_id = str(row.get("id") or "").strip() or name
        clean.append(
            {
                "id": agent_id[:80],
                "name": name[:80],
                "campaign": campaigns.get(str(row.get("campaign") or "").strip().lower(), ""),
                "team": teams.get(str(row.get("team") or "").strip().lower(), ""),
            }
        )
    data["agents"] = clean
    data["campaigns"] = _names(data.get("campaigns"))
    data["teams"] = _names(data.get("teams"))
    _write(data)
    return clean


def save_agents(rows: list[Any]) -> list[dict[str, str]]:
    return _store_agents(rows, _read())


def save_names(kind: str, rows: list[Any]) -> dict[str, Any]:
    if kind not in {"campaigns", "teams"}:
        raise ValueError("Unknown list")
    data = _read()
    data[kind] = _names(rows)
    agents = _store_agents(data.get("agents") or [], data)
    return {"agents": agents, "campaigns": list_campaigns(), "teams": list_teams()}
