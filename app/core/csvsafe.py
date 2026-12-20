"""CSV export that is safe to open in Excel / Google Sheets.

A cell starting with `=`, `+`, `-`, `@`, a tab or a carriage return is evaluated as a formula by
spreadsheet apps (CSV / formula injection, OWASP). Campaign names come from links that anybody can
write, so every such cell is prefixed with a single quote, which spreadsheets show as plain text.
"""

import csv
import io
from collections.abc import Iterable, Sequence
from typing import Any

_TRIGGERS = ("=", "+", "-", "@", "\t", "\r", "\n")


def safe_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    text = str(value)
    stripped = text.lstrip(" ")
    if stripped.startswith(_TRIGGERS):
        return "'" + text
    return text


def to_csv(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, quoting=csv.QUOTE_MINIMAL, lineterminator="\r\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([safe_cell(v) for v in row])
    return buffer.getvalue()
