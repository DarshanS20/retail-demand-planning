from __future__ import annotations


def parse_reason_codes(reason: object) -> list[str]:
    if reason is None:
        return []
    return [part.strip() for part in str(reason).split(";") if part.strip()]
