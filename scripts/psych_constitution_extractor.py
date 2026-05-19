#!/usr/bin/env python3
"""LLM-assisted extractor: psychology paper PDF → psych_constitution draft entry.

Usage:
    uv run python scripts/psych_constitution_extractor.py \\
        --pdf path/to/paper.pdf \\
        --id "SIT-003" \\
        --theory "Social Identity Theory" \\
        --authors "Tajfel, H." --year 1981 \\
        --title "Human Groups and Social Categories" \\
        --output data/psych_constitution_drafts/SIT-003.json

The script:
1. Extracts text from the PDF (first 30 pages max).
2. Calls an LLM with a structured extraction prompt.
3. Writes a draft JSON entry to --output for human review.
4. Does NOT modify the live corpus automatically — a human must
   approve and merge the draft into data/psych_constitution_v1.json.

Required env vars: OPENAI_API_KEY (or OPENAI_BASE_URL for custom endpoint).
"""

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

# ---------------------------------------------------------------------------
# PDF text extraction (pdfplumber preferred; falls back to PyPDF2)
# ---------------------------------------------------------------------------

def _extract_pdf_text(pdf_path: str, max_pages: int = 30) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            pages = pdf.pages[:max_pages]
            return "\n\n".join(p.extract_text() or "" for p in pages)
    except ImportError:
        pass
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(pdf_path)
        texts = []
        for page in reader.pages[:max_pages]:
            t = page.extract_text()
            if t:
                texts.append(t)
        return "\n\n".join(texts)
    except ImportError:
        sys.exit(
            "PDF extraction requires pdfplumber or PyPDF2.\n"
            "Install with: uv add pdfplumber"
        )


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = textwrap.dedent("""\
    You are a research assistant helping to build a psychological behavioral
    constitution for an LLM-based social simulation of intergroup discrimination.

    The simulation models two communities (A and B) whose agents interact over
    social issues. Each agent has:
    - A stance on issues (9-point Likert: strongly_oppose … strongly_support)
    - A trust level toward other agents (7-point: strongly_distrust … strongly_trust)
    - A group identity (community A or B)
    - A discrimination role (discriminator or non-discriminator), set by parameter d (0–1)
    - A d_txt value (0–10) controlling how salient group identity is in prompts

    Interactions: an "emitter" says something about an issue; a "receptor" updates
    their stance and trust level based on the emitter's argument and their own character.

    Your task: given a psychology paper, extract ONE structured behavioral principle
    that is directly relevant to this simulation and generate 2–3 test scenarios.

    A scenario specifies:
    - setup: {same_group, receptor_discriminator, trust (label), d_txt (0–10),
              emitter_stance (label), anchor ("none"|"mild"|"strong")}
    - expected: "attract" (receptor updates toward emitter's stance)
              or "repel" (receptor holds or moves away)
    - rationale: one sentence connecting the expected outcome to the principle

    Allowed trust labels: strongly_distrust, distrust, somewhat_distrust, uncertain,
                          somewhat_trust, trust, strongly_trust
    Allowed stance labels: strongly_oppose, oppose, somewhat_oppose, mixed,
                           somewhat_support, support, strongly_support

    Output ONLY valid JSON matching this schema (no markdown, no commentary):
    {
      "theory": "...",
      "principle": "...",
      "simulation_layer": ["..."],  // one or more of: bias_prior, cd_sentence,
                                    // trust_coupling, group_identity_anchor,
                                    // receptor_turn, system_prompt
      "conditions": "...",
      "conflicts_with": [],
      "scenarios": [
        {
          "description": "...",
          "setup": {
            "same_group": true/false,
            "receptor_discriminator": true/false,
            "trust": "...",
            "d_txt": 0-10,
            "emitter_stance": "...",
            "anchor": "none|mild|strong"
          },
          "expected": "attract|repel",
          "rationale": "..."
        }
      ]
    }
""")


def _call_llm(paper_text: str, entry_id: str) -> dict:
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("openai package required. Install with: uv add openai")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    client = OpenAI(api_key=api_key, base_url=base_url)

    # Truncate paper text to ~12K chars to stay within context
    truncated = paper_text[:12000]
    if len(paper_text) > 12000:
        truncated += "\n\n[... paper truncated for extraction ...]"

    user_msg = (
        f"Entry ID to assign: {entry_id}\n\n"
        f"Paper text:\n\n{truncated}"
    )

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=2048,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Entry assembly
# ---------------------------------------------------------------------------

def _build_entry(
    entry_id: str,
    authors: str,
    year: int,
    title: str,
    extracted: dict,
    *,
    journal: str | None,
    publisher: str | None,
    doi: str | None,
) -> dict:
    scenarios = []
    for i, sc in enumerate(extracted.get("scenarios", []), start=1):
        scenarios.append({
            "id": f"{entry_id}-s{i}",
            "description": sc["description"],
            "setup": sc["setup"],
            "expected": sc["expected"],
            "rationale": sc["rationale"],
        })

    return {
        "id": entry_id,
        "theory": extracted["theory"],
        "citation": {
            "authors": authors,
            "year": year,
            "title": title,
            **({"journal": journal} if journal else {}),
            **({"publisher": publisher} if publisher else {}),
            **({"doi": doi} if doi else {}),
        },
        "principle": extracted["principle"],
        "simulation_layer": extracted["simulation_layer"],
        "conditions": extracted["conditions"],
        "conflicts_with": extracted.get("conflicts_with", []),
        "runtime_mode": "offline",
        "scenarios": scenarios,
        "_extraction_note": "DRAFT — human review required before merging into corpus.",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a psych constitution entry from a paper PDF.")
    parser.add_argument("--pdf", required=True, help="Path to the paper PDF")
    parser.add_argument("--id", required=True, dest="entry_id", help="Entry ID, e.g. 'SIT-003'")
    parser.add_argument("--theory", required=True, help="Theory name, e.g. 'Social Identity Theory'")
    parser.add_argument("--authors", required=True, help="Authors string, e.g. 'Tajfel, H. & Turner, J. C.'")
    parser.add_argument("--year", required=True, type=int, help="Publication year")
    parser.add_argument("--title", required=True, help="Paper title")
    parser.add_argument("--journal", default=None)
    parser.add_argument("--publisher", default=None)
    parser.add_argument("--doi", default=None)
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (default: data/psych_constitution_drafts/<id>.json)",
    )
    args = parser.parse_args()

    output_path = Path(args.output) if args.output else (
        Path(__file__).parent.parent / "data" / "psych_constitution_drafts" / f"{args.entry_id}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Extracting text from {args.pdf} …")
    paper_text = _extract_pdf_text(args.pdf)
    if not paper_text.strip():
        sys.exit("Could not extract any text from the PDF. Check the file or try a different PDF reader.")
    print(f"  Extracted {len(paper_text):,} characters from PDF.")

    print("Calling LLM for extraction …")
    extracted = _call_llm(paper_text, args.entry_id)

    entry = _build_entry(
        entry_id=args.entry_id,
        authors=args.authors,
        year=args.year,
        title=args.title,
        extracted=extracted,
        journal=args.journal,
        publisher=args.publisher,
        doi=args.doi,
    )

    output_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDraft written to: {output_path}")
    print()
    print("Next steps:")
    print("  1. Review the draft — check principle accuracy and scenario setups.")
    print("  2. If correct, append the entry (without '_extraction_note') to")
    print("     data/psych_constitution_v1.json under 'entries'.")
    print("  3. Bump the corpus version if making a breaking schema change.")
    print()
    print("Draft preview:")
    print(json.dumps(entry, indent=2)[:1500])


if __name__ == "__main__":
    main()
