"""Build the final IEEE-style CanvasAgent conference paper."""

from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageChops
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    FrameBreak,
    HRFlowable,
    Image as ReportLabImage,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
SOURCE = PAPER / "manuscript_draft.md"
METADATA = PAPER / "metadata.json"
OUTPUT = ROOT / "DASE7506_StudentID_FullName.pdf"
NAMED_OUTPUT = PAPER / "CanvasAgent_Final_Report.pdf"

PAGE_WIDTH, PAGE_HEIGHT = A4
LEFT = 45.35
RIGHT = 45.35
TOP = 54.0
BOTTOM = 72.0
GUTTER = 18.0
CONTENT_WIDTH = PAGE_WIDTH - LEFT - RIGHT
COLUMN_WIDTH = (CONTENT_WIDTH - GUTTER) / 2

NAVY = colors.HexColor("#17324d")
TEAL = colors.HexColor("#0e7c86")
ORANGE = colors.HexColor("#d97757")
MUTED = colors.HexColor("#526773")
GRID = colors.HexColor("#dce5e8")
LIGHT = colors.HexColor("#edf3f5")


def register_fonts() -> None:
    font_dir = Path(r"C:\Windows\Fonts")
    mapping = {
        "PaperTimes": "times.ttf",
        "PaperTimes-Bold": "timesbd.ttf",
        "PaperTimes-Italic": "timesi.ttf",
        "PaperTimes-BoldItalic": "timesbi.ttf",
    }
    for name, file_name in mapping.items():
        path = font_dir / file_name
        if not path.exists():
            path = font_dir / "arial.ttf"
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFont(
        TTFont("PaperCJK", str(font_dir / "msyh.ttc"), subfontIndex=0)
    )
    pdfmetrics.registerFont(
        TTFont("PaperCJK-Bold", str(font_dir / "msyhbd.ttc"), subfontIndex=0)
    )
    from reportlab.pdfbase.pdfmetrics import registerFontFamily

    registerFontFamily(
        "PaperTimes",
        normal="PaperTimes",
        bold="PaperTimes-Bold",
        italic="PaperTimes-Italic",
        boldItalic="PaperTimes-BoldItalic",
    )
    registerFontFamily(
        "PaperCJK",
        normal="PaperCJK",
        bold="PaperCJK-Bold",
        italic="PaperCJK",
        boldItalic="PaperCJK-Bold",
    )


def styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            "Title",
            fontName="PaperTimes-Bold",
            fontSize=24,
            leading=28,
            alignment=TA_CENTER,
            textColor=colors.black,
            spaceAfter=10,
        ),
        "author": ParagraphStyle(
            "Author",
            fontName="PaperTimes",
            fontSize=11,
            leading=13,
            alignment=TA_CENTER,
            spaceAfter=3,
        ),
        "affiliation": ParagraphStyle(
            "Affiliation",
            fontName="PaperTimes",
            fontSize=9,
            leading=11,
            alignment=TA_CENTER,
            textColor=colors.black,
            spaceAfter=9,
        ),
        "abstract": ParagraphStyle(
            "Abstract",
            fontName="PaperTimes-Bold",
            fontSize=9,
            leading=10.4,
            alignment=TA_JUSTIFY,
            firstLineIndent=0,
            spaceAfter=7,
        ),
        "index": ParagraphStyle(
            "IndexTerms",
            fontName="PaperTimes-Bold",
            fontSize=9,
            leading=10.4,
            alignment=TA_JUSTIFY,
            spaceAfter=8,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="PaperTimes",
            fontSize=10,
            leading=11.6,
            alignment=TA_JUSTIFY,
            firstLineIndent=14.4,
            spaceAfter=2.5,
            hyphenationLang="en_US",
        ),
        "body_no_indent": ParagraphStyle(
            "BodyNoIndent",
            fontName="PaperTimes",
            fontSize=10,
            leading=11.6,
            alignment=TA_JUSTIFY,
            firstLineIndent=0,
            spaceAfter=2.5,
            hyphenationLang="en_US",
        ),
        "section": ParagraphStyle(
            "Section",
            fontName="PaperTimes",
            fontSize=10,
            leading=12,
            alignment=TA_CENTER,
            spaceBefore=8,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "subsection": ParagraphStyle(
            "Subsection",
            fontName="PaperTimes-Italic",
            fontSize=10,
            leading=11.5,
            alignment=TA_LEFT,
            spaceBefore=5,
            spaceAfter=2.5,
            keepWithNext=True,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            fontName="PaperTimes",
            fontSize=9.6,
            leading=11.2,
            alignment=TA_JUSTIFY,
            leftIndent=13,
            firstLineIndent=-7,
            bulletIndent=3,
            spaceAfter=1.5,
        ),
        "code": ParagraphStyle(
            "Code",
            fontName="Courier",
            fontSize=7.6,
            leading=9.0,
            alignment=TA_LEFT,
            leftIndent=8,
            firstLineIndent=0,
            spaceBefore=3,
            spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "Caption",
            fontName="PaperTimes",
            fontSize=8,
            leading=9.2,
            alignment=TA_JUSTIFY,
            spaceBefore=3,
            spaceAfter=7,
        ),
        "table_caption": ParagraphStyle(
            "TableCaption",
            fontName="PaperTimes",
            fontSize=8,
            leading=9.2,
            alignment=TA_CENTER,
            spaceBefore=5,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "table": ParagraphStyle(
            "TableText",
            fontName="PaperTimes",
            fontSize=7.0,
            leading=8.1,
            alignment=TA_CENTER,
        ),
        "table_left": ParagraphStyle(
            "TableTextLeft",
            fontName="PaperTimes",
            fontSize=7.0,
            leading=8.1,
            alignment=TA_LEFT,
        ),
        "reference": ParagraphStyle(
            "Reference",
            fontName="PaperTimes",
            fontSize=7.8,
            leading=9.0,
            alignment=TA_JUSTIFY,
            leftIndent=12,
            firstLineIndent=-12,
            spaceAfter=2.0,
        ),
        "small": ParagraphStyle(
            "Small",
            fontName="PaperTimes",
            fontSize=8.4,
            leading=9.6,
            alignment=TA_JUSTIFY,
            firstLineIndent=12,
            spaceAfter=2,
        ),
        "chinese": ParagraphStyle(
            "Chinese",
            fontName="PaperCJK",
            fontSize=8.6,
            leading=11.0,
            alignment=TA_JUSTIFY,
            firstLineIndent=0,
            spaceAfter=4,
            wordWrap="CJK",
        ),
    }


def inline_markup(text: str) -> str:
    value = html.escape(text.strip())
    value = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", value)
    return value


def parse_blocks(path: Path) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    paragraph_lines: list[str] = []
    code_lines: list[str] = []
    in_code = False

    def flush_paragraph() -> None:
        if paragraph_lines:
            blocks.append(("paragraph", " ".join(paragraph_lines).strip()))
            paragraph_lines.clear()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            flush_paragraph()
            if in_code:
                blocks.append(("code", "\n".join(code_lines)))
                code_lines.clear()
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(raw_line)
            continue
        if not line:
            flush_paragraph()
            continue
        if line.startswith("# "):
            flush_paragraph()
            continue
        if line.startswith("## "):
            flush_paragraph()
            blocks.append(("heading", line[3:].strip()))
            continue
        if line.startswith("### "):
            flush_paragraph()
            blocks.append(("subheading", line[4:].strip()))
            continue
        marker = re.fullmatch(r"\[\[(FIG|TABLE):([a-z_]+)\]\]", line)
        if marker:
            flush_paragraph()
            blocks.append((marker.group(1).lower(), marker.group(2)))
            continue
        if line.startswith("- "):
            flush_paragraph()
            blocks.append(("bullet", line[2:].strip()))
            continue
        paragraph_lines.append(line)
    flush_paragraph()
    if code_lines:
        blocks.append(("code", "\n".join(code_lines)))
    return blocks


def trim_whitespace(source: Path, target: Path) -> Path:
    image = Image.open(source).convert("RGB")
    background = Image.new("RGB", image.size, "white")
    difference = ImageChops.difference(image, background)
    bbox = difference.getbbox()
    if bbox is None:
        return source
    padding = 12
    cropped = image.crop(
        (
            max(0, bbox[0] - padding),
            max(0, bbox[1] - padding),
            min(image.width, bbox[2] + padding),
            min(image.height, bbox[3] + padding),
        )
    )
    cropped.save(target)
    return target


def scaled_image(path: Path, max_width: float) -> ReportLabImage:
    with Image.open(path) as image:
        width, height = image.size
    scale = min(max_width / width, 10000 / height)
    return ReportLabImage(str(path), width=width * scale, height=height * scale)


def figure_block(
    key: str,
    caption: str,
    style_map: dict[str, ParagraphStyle],
) -> KeepTogether:
    if key == "qualitative":
        source = trim_whitespace(
            FIGURES / "qualitative.png",
            FIGURES / "qualitative_trimmed.png",
        )
    else:
        source = FIGURES / f"{key}.png"
    image = scaled_image(source, COLUMN_WIDTH - 8)
    return KeepTogether(
        [
            image,
            Paragraph(caption, style_map["caption"]),
        ]
    )


def paragraph_cell(value: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(inline_markup(value), style)


def table_block(
    key: str,
    style_map: dict[str, ParagraphStyle],
) -> KeepTogether:
    table_style = TableStyle(
        [
            ("FONTNAME", (0, 0), (-1, -1), "PaperTimes"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.0),
            ("LEADING", (0, 0), (-1, -1), 8.1),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ]
    )
    if key == "dataset":
        caption = "TABLE I. SYNTHETIC SCENE SPLITS"
        data = [
            ["Split", "Scenes", "Purpose"],
            ["Training", "24,000", "Fit all three models"],
            ["Validation", "2,500", "Calibration and checkpoint selection"],
            ["ID test", "2,500", "Held-out in-distribution test"],
            ["Compositional", "1,000", "Unseen shape-color compositions"],
        ]
        widths = [0.72 * inch, 0.55 * inch, 2.02 * inch]
    elif key == "models":
        caption = "TABLE II. MODEL AND TRAINING SUMMARY"
        data = [
            ["Component", "Model", "Parameters", "Main input"],
            [
                "Generator",
                "4-layer decoder Transformer",
                "825,728",
                "Instruction tokens",
            ],
            [
                "Verifier",
                "Text encoder + CNN",
                "377,857",
                "Text, constraints, 72x72 image",
            ],
            ["Reviser", "Candidate-gain MLP", "28,417", "Verifier and edit features"],
            ["Total", "Three compact models", "1,232,002", "Frozen CPU inference"],
        ]
        widths = [0.62 * inch, 1.25 * inch, 0.62 * inch, 0.80 * inch]
    elif key == "generator":
        caption = "TABLE III. ONE-SHOT GENERATOR RESULTS"
        data = [
            ["Split", "n", "Parse", "Exact", "All", "Conn."],
            ["Validation", "2,500", "100.0", "57.96", "58.00", "50.41"],
            ["ID test", "500", "100.0", "56.8", "56.8", "50.44"],
            ["Compositional", "1,000", "100.0", "44.2", "44.2", "47.18"],
        ]
        widths = [
            0.93 * inch,
            0.43 * inch,
            0.42 * inch,
            0.43 * inch,
            0.42 * inch,
            0.46 * inch,
        ]
    elif key == "verifier":
        caption = "TABLE III. VISUAL VERIFIER GENERALIZATION"
        data = [
            ["Split", "Images", "Constraint Acc.", "AUC", "Sample All", "Neg. Det."],
            ["Validation", "5,000", "97.50", "0.889", "78.28", "57.52"],
            ["ID test", "5,000", "97.50", "0.893", "78.48", "58.04"],
            ["Compositional", "2,000", "86.45", "0.708", "44.3", "75.2"],
        ]
        widths = [
            0.90 * inch,
            0.45 * inch,
            0.69 * inch,
            0.40 * inch,
            0.55 * inch,
            0.48 * inch,
        ]
    elif key == "agent":
        caption = "TABLE IV. CLOSED-LOOP CONSTRAINT SATISFACTION"
        data = [
            ["Split", "n", "Initial", "Final", "Gain", "C-to-I"],
            ["Validation", "2,500", "58.00", "79.72", "+21.72", "19"],
            ["ID test", "500", "56.8", "78.8", "+22.0", "4"],
            ["Compositional", "1,000", "44.2", "71.9", "+27.7", "1"],
        ]
        widths = [
            0.94 * inch,
            0.42 * inch,
            0.45 * inch,
            0.45 * inch,
            0.49 * inch,
            0.45 * inch,
        ]
    else:
        raise KeyError(key)

    rendered_data: list[list[Paragraph]] = []
    for row_index, row in enumerate(data):
        row_style = style_map["table"] if row_index == 0 else style_map["table"]
        rendered_data.append([paragraph_cell(value, row_style) for value in row])
    table = Table(
        rendered_data,
        colWidths=widths,
        hAlign="CENTER",
        repeatRows=1,
    )
    table.setStyle(table_style)
    return KeepTogether(
        [
            Paragraph(caption, style_map["table_caption"]),
            table,
            Spacer(1, 5),
        ]
    )


def author_block(metadata: dict, style_map: dict[str, ParagraphStyle]) -> list:
    authors = metadata["authors"]
    names = ", ".join(author["name"] for author in authors[:-1])
    if names:
        names += ", and "
    names += authors[-1]["name"]
    details_text = " &nbsp;|&nbsp; ".join(
        (
            f'{html.escape(author["name"])}: '
            f'{html.escape(author["student_id"])}, '
            f'{html.escape(author["email"])}'
        )
        for author in authors
    )
    return [
        Paragraph(html.escape(metadata["title"]), style_map["title"]),
        Paragraph(html.escape(names), style_map["author"]),
        Paragraph(
            (
                f'{html.escape(metadata["affiliation"])}<br/>'
                f'{html.escape(metadata["department"])} | '
                f"{details_text}"
            ),
            style_map["affiliation"],
        ),
    ]


def split_blocks(
    blocks: list[tuple[str, str]],
) -> tuple[
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    abstract: list[tuple[str, str]] = []
    index_terms: list[tuple[str, str]] = []
    body: list[tuple[str, str]] = []
    references: list[tuple[str, str]] = []
    appendix: list[tuple[str, str]] = []
    state = "abstract"
    for block in blocks:
        kind, value = block
        normalized = value.strip().lower()
        if kind == "paragraph" and value.strip().startswith("**Index Terms**"):
            state = "index"
            index_terms.append(block)
            continue
        if kind == "heading" and normalized == "references":
            state = "references"
            references.append(block)
            continue
        if kind == "heading" and normalized.startswith("appendix"):
            state = "appendix"
            appendix.append(block)
            continue
        if state == "index" and kind == "heading":
            state = "body"
            body.append(block)
            continue
        if state == "abstract":
            if kind == "heading" and normalized == "abstract":
                continue
            abstract.append(block)
        elif state == "index":
            index_terms.append(block)
        elif state == "body":
            body.append(block)
        elif state == "references":
            references.append(block)
        else:
            appendix.append(block)
    return abstract, index_terms, body, references, appendix


def build_story(metadata: dict, blocks: list[tuple[str, str]]) -> list:
    style_map = styles()
    abstract, index_terms, body, references, appendix = split_blocks(blocks)
    story: list = [NextPageTemplate("two")]
    story.extend(author_block(metadata, style_map))
    for kind, value in abstract:
        if kind == "paragraph":
            value = value.replace(
                "[PUBLIC GITHUB URL TO BE INSERTED]",
                metadata["github_url"],
            )
            story.append(
                Paragraph(
                    "<b>Abstract</b>&mdash;" + inline_markup(value),
                    style_map["abstract"],
                )
            )
        elif kind == "bullet":
            story.append(
                Paragraph(inline_markup(value), style_map["abstract"], bulletText="-")
            )
    for kind, value in index_terms:
        if kind == "paragraph":
            value = value.replace("**Index Terms**", "").lstrip("—- ")
            story.append(
                Paragraph(
                    "<b>Index Terms</b>&mdash;" + inline_markup(value),
                    style_map["index"],
                )
            )
    story.append(
        HRFlowable(
            width="100%",
            thickness=0.5,
            color=colors.black,
            spaceBefore=1,
            spaceAfter=5,
        )
    )
    story.append(FrameBreak())

    figure_captions = {
        "architecture": (
            "Fig. 1. Closed-loop CanvasAgent. The generator emits a parseable AST; "
            "the verifier checks a deterministic rendering constraint by constraint; "
            "the ranked edits are accepted only when the verifier score improves."
        ),
        "qualitative": (
            "Fig. 3. Qualitative repair on validation case val_000019. Two accepted "
            "connection edits transform the initial program (left) into a scene "
            "matching the target (right). The middle panel is the final program "
            "after the bounded loop."
        ),
        "results": (
            "Fig. 2. All-constraint success before and after closed-loop revision. "
            "The ID-test estimate uses 500 generated scenes; validation and "
            "compositional results use all available generated/evaluation scenes."
        ),
    }

    for kind, value in body:
        if kind == "heading":
            story.append(Paragraph(inline_markup(value.upper()), style_map["section"]))
        elif kind == "subheading":
            story.append(Paragraph(inline_markup(value), style_map["subsection"]))
        elif kind == "paragraph":
            style = (
                style_map["body_no_indent"]
                if value.startswith("[")
                else style_map["body"]
            )
            story.append(Paragraph(inline_markup(value), style))
        elif kind == "code":
            escaped = html.escape(value).replace("\n", "<br/>")
            story.append(Paragraph(escaped, style_map["code"]))
        elif kind == "bullet":
            story.append(
                Paragraph(inline_markup(value), style_map["bullet"], bulletText="-")
            )
        elif kind == "fig":
            story.append(figure_block(value, figure_captions[value], style_map))
        elif kind == "table":
            story.append(CondPageBreak(1.8 * inch))
            story.append(table_block(value, style_map))

    if references:
        story.append(CondPageBreak(1.4 * inch))
        for kind, value in references:
            if kind == "heading":
                story.append(
                    Paragraph(inline_markup(value.upper()), style_map["section"])
                )
            elif kind in {"paragraph", "bullet"}:
                story.append(Paragraph(inline_markup(value), style_map["reference"]))
    if appendix:
        story.append(CondPageBreak(1.6 * inch))
        for kind, value in appendix:
            if kind == "heading":
                story.append(
                    Paragraph(inline_markup(value.upper()), style_map["section"])
                )
            elif kind == "subheading":
                story.append(Paragraph(inline_markup(value), style_map["subsection"]))
            elif kind == "paragraph":
                has_cjk = any("\u4e00" <= character <= "\u9fff" for character in value)
                style = style_map["chinese"] if has_cjk else style_map["small"]
                story.append(Paragraph(inline_markup(value), style))
            elif kind == "bullet":
                story.append(
                    Paragraph(inline_markup(value), style_map["bullet"], bulletText="-")
                )
    return story


class PaperDocument(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs):
        super().__init__(filename, **kwargs)
        body_y = BOTTOM
        body_height = PAGE_HEIGHT - TOP - BOTTOM
        title_top = PAGE_HEIGHT - 27
        title_bottom = PAGE_HEIGHT - 385
        title_frame = Frame(
            LEFT,
            title_bottom,
            CONTENT_WIDTH,
            title_top - title_bottom,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="title",
        )
        first_height = title_bottom - 15 - body_y
        first_left = Frame(
            LEFT,
            body_y,
            COLUMN_WIDTH,
            first_height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="first_left",
        )
        first_right = Frame(
            LEFT + COLUMN_WIDTH + GUTTER,
            body_y,
            COLUMN_WIDTH,
            first_height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="first_right",
        )
        body_left = Frame(
            LEFT,
            body_y,
            COLUMN_WIDTH,
            body_height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="body_left",
        )
        body_right = Frame(
            LEFT + COLUMN_WIDTH + GUTTER,
            body_y,
            COLUMN_WIDTH,
            body_height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="body_right",
        )
        self.addPageTemplates(
            [
                PageTemplate(
                    id="first",
                    frames=[title_frame, first_left, first_right],
                ),
                PageTemplate(id="two", frames=[body_left, body_right]),
            ]
        )


def main() -> None:
    register_fonts()
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    blocks = parse_blocks(SOURCE)
    abstract_index = next(
        index
        for index, (kind, value) in enumerate(blocks)
        if kind == "heading" and value.strip().lower() == "abstract"
    )
    blocks = blocks[abstract_index:]
    story = build_story(metadata, blocks)
    document = PaperDocument(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=LEFT,
        rightMargin=RIGHT,
        topMargin=TOP,
        bottomMargin=BOTTOM,
        title=metadata["title"],
        author=", ".join(author["name"] for author in metadata["authors"]),
        subject="DASE7506 CanvasAgent final project report",
    )
    document.build(story)
    shutil.copyfile(OUTPUT, NAMED_OUTPUT)


if __name__ == "__main__":
    main()
