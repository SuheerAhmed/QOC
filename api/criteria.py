"""Approved QACE scoring criteria (versioned) by call category.

Until the bank supplies the official sheet, these templates mirror typical
call-center secondary-evaluation parameters. Swap/edit here without touching STT.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

CRITERIA_VERSION = "qace-v1.0"

# Shared parameter definitions (id → meta). max_points = weight in overall score.
_COMMON: dict[str, dict[str, Any]] = {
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

_OUTBOUND_EXTRA = {
    "disclosure_purpose": {
        "name": "Purpose disclosure",
        "max_points": 10,
        "rule": "Agent clearly states the purpose of the outbound call and obtains consent to continue where required.",
    },
}

_ONLINE_AUTH_EXTRA = {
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

TEMPLATES: dict[str, dict[str, Any]] = {
    "inbound": {
        "category": "inbound",
        "label": "Inbound",
        "version": CRITERIA_VERSION,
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
        "category": "outbound",
        "label": "Outbound",
        "version": CRITERIA_VERSION,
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
        "category": "online_authorization",
        "label": "Online authorization",
        "version": CRITERIA_VERSION,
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

_PARAM_BANK: dict[str, dict[str, Any]] = {
    **_COMMON,
    **_OUTBOUND_EXTRA,
    **_ONLINE_AUTH_EXTRA,
}

CALL_CATEGORIES = [
    {"id": k, "label": v["label"], "version": v["version"]}
    for k, v in TEMPLATES.items()
]


def get_template(category: str) -> dict[str, Any]:
    key = (category or "inbound").strip().lower().replace(" ", "_").replace("-", "_")
    if key in {"online", "online_auth", "onlineauth"}:
        key = "online_authorization"
    if key not in TEMPLATES:
        raise KeyError(f"Unknown call category: {category}")
    tmpl = deepcopy(TEMPLATES[key])
    params = []
    for pid in tmpl["parameter_ids"]:
        meta = deepcopy(_PARAM_BANK[pid])
        meta["id"] = pid
        meta.setdefault("allow_na", False)
        params.append(meta)
    tmpl["parameters"] = params
    tmpl["total_max_points"] = sum(p["max_points"] for p in params)
    return tmpl


def list_templates() -> list[dict[str, Any]]:
    return [get_template(c["id"]) for c in CALL_CATEGORIES]
