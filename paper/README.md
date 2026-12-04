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
DASE7506_StudentID_FullName.pdf
```

A descriptive copy is written to:

```text
paper/CanvasAgent_Final_Report.pdf
```

## Before Final Submission

Edit `paper/metadata.json` with:

- the three members' full names;
- Student IDs;
- email addresses;
- affiliation;
- public GitHub repository URL.

Then rebuild the PDF and rename it using the course convention:

```text
DASE7506_<StudentID>_<FullName>.pdf
```

## Structure

- `manuscript_draft.md`: editable English manuscript source;
- `metadata.json`: author and repository metadata;
- `figures/`: publication figures;
- `build_figures.py`: deterministic figure generator;
- `build_paper.py`: IEEE-style ReportLab PDF builder;
- `check_paper.py`: page-count, section, citation, and placeholder checks.

`paper_check.json` records the result of the latest validation.
