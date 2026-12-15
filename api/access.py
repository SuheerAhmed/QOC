"""Local sign-in. A built-in account is always required before the app opens."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config" / "access.json"
_sessions: dict[str, dict[str, Any]] = {}
_TTL = 60 * 60 * 12
_STATIC_NAME = "suheer.ahmed"
_STATIC_PASSWORD = "Test@123"
_STATIC_ROLE = "admin"


def _load() -> dict[str, Any]:
    if not PATH.is_file():
        return {"users": []}
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"users": []}
    if not isinstance(data, dict):
        return {"users": []}
    users = data.get("users")
    data["users"] = users if isinstance(users, list) else []
    return data


def _save(data: dict[str, Any]) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def enabled() -> bool:
    return True


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000).hex()


def public_state(token: str | None = None) -> dict[str, Any]:
    user = session_user(token)
    return {
        "enabled": enabled(),
        "signed_in": bool(user),
        "name": user.get("name") if user else None,
        "role": user.get("role") if user else None,
    }


def canon_role(role: str | None) -> str:
    value = (role or "").strip().lower()
    if value == "reviewer":
        return "qa"
    if value in {"admin", "qa", "supervisor", "agent"}:
        return value
    return "qa"


def session_user(token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    row = _sessions.get(token)
    if not row:
        return None
    if row["exp"] < time.time():
        _sessions.pop(token, None)
        return None
    return {"name": row["name"], "role": canon_role(row["role"])}


def _issue(name: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = {"name": name, "role": role, "exp": time.time() + _TTL}
    return token


def _password_matches(given: str, expected: str) -> bool:
    try:
        return secrets.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))
    except (TypeError, ValueError):
        return False


def login(name: str, password: str) -> str | None:
    wanted = name.strip().lower()
    if wanted == _STATIC_NAME and _password_matches(password, _STATIC_PASSWORD):
        return _issue(_STATIC_NAME, _STATIC_ROLE)
    for user in _load()["users"]:
        if str(user.get("name") or "").strip().lower() != wanted:
            continue
        salt = str(user.get("salt") or "")
        if _hash(password, salt) != user.get("hash"):
            return None
        return _issue(str(user["name"]), canon_role(user.get("role")))
    return None


def logout(token: str | None) -> None:
    if token:
        _sessions.pop(token, None)


def add_user(name: str, password: str, role: str) -> None:
    clean = name.strip()
    if not clean or not password:
        raise ValueError("Name and password are required")
    if clean.lower() == _STATIC_NAME:
        raise ValueError("That name is already in use")
    role = canon_role(role)
    data = _load()
    if any(str(u.get("name") or "").lower() == clean.lower() for u in data["users"]):
        raise ValueError("That name is already in use")
    salt = secrets.token_hex(16)
    data["users"].append(
        {
            "name": clean,
            "role": role,
            "salt": salt,
            "hash": _hash(password, salt),
            "secret": _seal_password(password),
        }
    )
    _save(data)


def _drop_sessions(name: str) -> None:
    key = name.strip().lower()
    for token, row in list(_sessions.items()):
        if str(row.get("name") or "").strip().lower() == key:
            _sessions.pop(token, None)


def update_user(
    name: str,
    *,
    new_name: str | None = None,
    role: str | None = None,
    password: str | None = None,
) -> None:
    wanted = name.strip().lower()
    data = _load()
    match = next(
        (user for user in data["users"] if str(user.get("name") or "").strip().lower() == wanted),
        None,
    )
    if match is None:
        raise ValueError("That person was not found")
    old_name = str(match.get("name") or name)
    if new_name is not None:
        clean = new_name.strip()
        if not clean:
            raise ValueError("Username is required")
        taken = clean.lower() == _STATIC_NAME or any(
            user is not match and str(user.get("name") or "").strip().lower() == clean.lower()
            for user in data["users"]
        )
        if taken:
            raise ValueError("That name is already in use")
        match["name"] = clean
        _drop_sessions(old_name)
    if role is not None:
        match["role"] = canon_role(role)
        _drop_sessions(str(match.get("name") or old_name))
    new_password = (password or "").strip()
    if new_password:
        salt = secrets.token_hex(16)
        match["salt"] = salt
        match["hash"] = _hash(new_password, salt)
        match["secret"] = _seal_password(new_password)
        _drop_sessions(str(match.get("name") or old_name))
    _save(data)


def delete_user(name: str) -> None:
    wanted = name.strip().lower()
    data = _load()
    kept = [user for user in data["users"] if str(user.get("name") or "").strip().lower() != wanted]
    if len(kept) == len(data["users"]):
        raise ValueError("That person was not found")
    data["users"] = kept
    _save(data)
    _drop_sessions(name)


def _seal_password(password: str) -> str:
    from api.secretbox import seal

    return seal(password)


def _open_password(value: str) -> str:
    from api.secretbox import open_text

    text = str(value or "")
    if not text:
        return ""
    opened = open_text(text)
    if opened.startswith("enc1:"):
        return ""
    return opened


def users_public() -> list[dict[str, str]]:
    return [{"name": u.get("name") or "", "role": canon_role(u.get("role"))} for u in _load()["users"]]


def users_admin() -> list[dict[str, str]]:
    return [
        {
            "name": u.get("name") or "",
            "role": canon_role(u.get("role")),
            "password": _open_password(str(u.get("secret") or "")),
        }
        for u in _load()["users"]
    ]
