"""Small .env loader for local simulator configuration.

The project intentionally avoids a runtime dependency on python-dotenv. This
loader supports the simple KEY=VALUE shape needed for provider credentials.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPE_MAP: dict[str, str] = {
    "\\": "\\",
    "n": "\n",
    "t": "\t",
    "r": "\r",
    '"': '"',
    "'": "'",
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "v": "\v",
}


def load_dotenv(path: str | Path | None = None, *, override: bool = False) -> Path | None:
    """Load environment variables from a .env file if one exists.

    Existing process environment values win by default. Return the loaded path,
    or ``None`` when no file was found.
    """

    dotenv_path = Path(path).expanduser().resolve() if path is not None else _find_dotenv()
    if dotenv_path is None or not dotenv_path.exists():
        return None

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(raw_line)
        if parsed is None:
            continue
        key, value = parsed
        if override or key not in os.environ:
            os.environ[key] = value
    return dotenv_path


def _find_dotenv() -> Path | None:
    search_roots = [Path.cwd(), Path(__file__).resolve().parents[1]]
    seen: set[Path] = set()
    for root in search_roots:
        for directory in (root, *root.parents):
            if directory in seen:
                continue
            seen.add(directory)
            candidate = directory / ".env"
            if candidate.exists():
                return candidate
    return None


def _parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()
    if "=" not in stripped:
        return None

    key, value = stripped.split("=", 1)
    key = key.strip()
    if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
        return None
    return key, _strip_value(value.strip())


def _strip_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
        if value:
            value = _ESCAPE_RE.sub(lambda m: _ESCAPE_MAP.get(m.group(1), m.group(0)), value)
        return value
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value
