from __future__ import annotations

import json
from typing import Any


JSON_PREVIEW_LIMIT = 20000


def build_json_preview_text(
    payload: dict[str, Any],
    *,
    limit: int = JSON_PREVIEW_LIMIT,
) -> tuple[str, bool, int]:
    if limit <= 0:
        raise ValueError("limit must be a positive integer.")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    total_len = len(raw)
    if total_len <= limit:
        return raw, False, total_len
    return raw[:limit], True, total_len
