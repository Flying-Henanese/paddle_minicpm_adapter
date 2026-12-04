from __future__ import annotations

import json
from typing import Any

import orjson
from fastapi.responses import JSONResponse


def _has_large_number(value: Any) -> bool:
    # orjson can read integers outside its 64-bit range as rounded floats.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, float) and abs(item) >= 2**63:
            return True
    return False


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def loads(payload: bytes) -> Any:
    try:
        value = orjson.loads(payload)
    except orjson.JSONDecodeError:
        return json.loads(payload.decode("utf-8-sig"), parse_constant=_reject_constant)
    return json.loads(payload) if _has_large_number(value) else value


def dumps(value: Any) -> bytes:
    try:
        return orjson.dumps(value)
    except orjson.JSONEncodeError:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


class FastJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return dumps(content)
