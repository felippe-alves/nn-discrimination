#!/usr/bin/env python3
"""Apply d_recommended values from calibration JSON into a manifest sweep.points list."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


POINT_LABEL_RE = re.compile(r'(^\s*label\s*=\s*"(?P<label>[^"]+)"\s*$)', re.MULTILINE)
D_LINE_RE = re.compile(r'^\s*d\s*=\s*[-+]?\d*\.?\d+\s*$', re.MULTILINE)


def _format_float(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    if text == "-0":
        return "0"
    return text


def _load_recommendations(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("recommendations", [])
    out: dict[str, float] = {}
    for row in rows:
        label = str(row.get("label", "")).strip()
        if not label:
            continue
        out[label] = float(row["d_recommended"])
    if not out:
        raise ValueError("No recommendations found in calibration JSON")
    return out


def apply_recommendations(*, manifest_path: Path, recs_path: Path, output_path: Path | None) -> Path:
    recs = _load_recommendations(recs_path)
    text = manifest_path.read_text(encoding="utf-8")

    idx = 0
    pieces: list[str] = []
    applied = 0
    no_d_line: list[str] = []

    for m in POINT_LABEL_RE.finditer(text):
        label = m.group("label")
        start = m.start()
        pieces.append(text[idx:start])

        block_start = m.start()
        next_point = text.find("[[sweep.points]]", block_start + 1)
        block_end = len(text) if next_point < 0 else next_point
        block = text[block_start:block_end]

        if label in recs:
            rec_label = label

            def _replace_d_line(match: re.Match[str]) -> str:
                return f"d = {_format_float(recs[rec_label])}"

            new_block, n = D_LINE_RE.subn(_replace_d_line, block, count=1)
            if n == 1:
                block = new_block
                applied += 1
            else:
                no_d_line.append(label)
        pieces.append(block)
        idx = block_end

    pieces.append(text[idx:])
    output_text = "".join(pieces)

    if applied == 0:
        raise ValueError("No sweep point labels matched between manifest and recommendations")
    for label in no_d_line:
        print(f"WARNING: label {label!r} matched a recommendation but its block has no 'd = ...' line; value not updated.")

    out_path = output_path or manifest_path
    out_path.write_text(output_text, encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply calibration d recommendations to a manifest")
    parser.add_argument("--manifest", required=True, help="Path to target manifest TOML")
    parser.add_argument("--recommendations", required=True, help="Path to *_d_calibration.json")
    parser.add_argument("--output", help="Optional output manifest path (default: in-place)")
    args = parser.parse_args()

    out = apply_recommendations(
        manifest_path=Path(args.manifest).expanduser().resolve(),
        recs_path=Path(args.recommendations).expanduser().resolve(),
        output_path=Path(args.output).expanduser().resolve() if args.output else None,
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
