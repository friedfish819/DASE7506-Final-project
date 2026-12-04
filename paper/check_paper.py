"""Validate the final paper against the course submission constraints."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pymupdf


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SOURCE = PAPER / "manuscript_draft.md"
METADATA = PAPER / "metadata.json"
PDF = ROOT / "DASE7506_StudentID_FullName.pdf"


def main() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    body, rest = source.split("## References", 1)
    references, appendix = rest.split("## Appendix", 1)

    first_seen: list[int] = []
    for match in re.finditer(r"\[(\d+)\](?:–\[(\d+)\])?", body):
        start = int(match.group(1))
        end = int(match.group(2) or start)
        for number in range(start, end + 1):
            if number not in first_seen:
                first_seen.append(number)
    cited = set(first_seen)
    listed = {int(number) for number in re.findall(r"^\[(\d+)\]", references, re.M)}
    if cited != listed:
        raise RuntimeError(
            f"citation mismatch: missing={sorted(cited - listed)}, "
            f"uncited={sorted(listed - cited)}"
        )
    if first_seen != list(range(1, len(first_seen) + 1)):
        raise RuntimeError(
            f"citations are not numbered by first appearance: {first_seen}"
        )

    required_sections = [
        "## Abstract",
        "## I. Introduction",
        "## II. Related Work",
        "## IV. Method",
        "## V. Experimental Setup",
        "## VI. Results",
        "## VII. Discussion and Limitations",
        "## VIII. Conclusion",
        "## Reproducibility Statement",
        "## Contribution Statement",
        "## AI Use Disclosure",
    ]
    missing_sections = [
        heading for heading in required_sections if heading not in source
    ]
    if missing_sections:
        raise RuntimeError(f"missing sections: {missing_sections}")

    document = pymupdf.open(PDF)
    page_texts = [document[index].get_text() for index in range(document.page_count)]
    references_page = next(
        (
            index
            for index, text in enumerate(page_texts, start=1)
            if "REFERENCES" in text
        ),
        None,
    )
    if references_page is None:
        raise RuntimeError("references section not found in PDF")
    main_text_pages = references_page
    if main_text_pages > 8:
        raise RuntimeError(f"main text uses {main_text_pages} pages; limit is 8")

    all_text = "\n".join(page_texts)
    for required in ("FIG. 1.", "FIG. 2.", "FIG. 3.", "TABLE I.", "TABLE II."):
        if required not in all_text.upper():
            raise RuntimeError(f"missing numbered exhibit: {required}")
    github_url = str(metadata["github_url"])
    if not github_url.startswith("[") and github_url not in all_text:
        raise RuntimeError("public GitHub URL from metadata is missing in the PDF")
    if appendix.strip() == "":
        raise RuntimeError("appendix is empty")

    report = {
        "status": "pass",
        "pdf": PDF.name,
        "total_pages": document.page_count,
        "main_text_pages": main_text_pages,
        "references_page": references_page,
        "cited_references": sorted(cited),
        "placeholders": {
            "github_url": metadata["github_url"],
            "student_ids": [author["student_id"] for author in metadata["authors"]],
        },
        "fonts": sorted(
            {
                font[3]
                for index in range(document.page_count)
                for font in document[index].get_fonts(full=True)
            }
        ),
    }
    output = PAPER / "paper_check.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"paper check failed: {error}\n")
        raise
