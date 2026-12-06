# Final Paper Build

The paper follows the IEEE A4 conference layout in
`../conference-template-a4.docx`: A4 page size, two columns, Times New Roman,
full-width title and abstract, 10 pt justified body text, 8 pt captions and
references, and no page numbers.

## Build

From the repository root:

```bash
python -m pip install -r requirements-paper.txt
python paper/build_figures.py
python paper/build_paper.py
python paper/check_paper.py
```

The main output is:

```text
DASE7506_3036801254_Wang Chaoyu.pdf
```

A descriptive copy is written to:

```text
paper/CanvasAgent_Final_Report.pdf
```

## Before Final Submission

The final metadata is stored in `paper/metadata.json`. Rebuild the PDF with:

```text
python paper/build_paper.py
```

## Structure

- `manuscript_draft.md`: editable English manuscript source;
- `metadata.json`: author and repository metadata;
- `figures/`: publication figures;
- `build_figures.py`: deterministic figure generator;
- `build_paper.py`: IEEE-style ReportLab PDF builder;
- `check_paper.py`: page-count, section, citation, and placeholder checks.

`paper_check.json` records the result of the latest validation.
