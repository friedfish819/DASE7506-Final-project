from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "CanvasAgent_Project_Outline_CN.pdf"

FONT_REGULAR = Path(r"C:\Windows\Fonts\Deng.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\Dengb.ttf")

NAVY = colors.HexColor("#17324D")
NAVY_2 = colors.HexColor("#244A67")
TEAL = colors.HexColor("#0E7C86")
TEAL_LIGHT = colors.HexColor("#E9F5F5")
ORANGE = colors.HexColor("#E07A5F")
ORANGE_LIGHT = colors.HexColor("#FCEEE9")
PAPER = colors.HexColor("#F6F8FA")
GRID = colors.HexColor("#D8E0E6")
TEXT = colors.HexColor("#25333D")
MUTED = colors.HexColor("#647480")
WHITE = colors.white


def register_fonts() -> None:
    if not FONT_REGULAR.exists() or not FONT_BOLD.exists():
        raise FileNotFoundError(
            "Required Chinese fonts were not found in C:\\Windows\\Fonts."
        )
    pdfmetrics.registerFont(TTFont("Deng", str(FONT_REGULAR)))
    pdfmetrics.registerFont(TTFont("Deng-Bold", str(FONT_BOLD)))
    pdfmetrics.registerFontFamily(
        "Deng",
        normal="Deng",
        bold="Deng-Bold",
        italic="Deng",
        boldItalic="Deng-Bold",
    )


register_fonts()


styles = getSampleStyleSheet()
BODY = ParagraphStyle(
    "Body",
    parent=styles["BodyText"],
    fontName="Deng",
    fontSize=9.5,
    leading=15,
    textColor=TEXT,
    spaceAfter=6,
    wordWrap="CJK",
)
BODY_SMALL = ParagraphStyle(
    "BodySmall",
    parent=BODY,
    fontSize=8.5,
    leading=12.5,
    spaceAfter=4,
)
BULLET = ParagraphStyle(
    "Bullet",
    parent=BODY,
    leftIndent=14,
    firstLineIndent=-9,
    bulletIndent=2,
    spaceAfter=4,
)
CAPTION = ParagraphStyle(
    "Caption",
    parent=BODY_SMALL,
    textColor=MUTED,
    alignment=TA_CENTER,
    spaceBefore=4,
    spaceAfter=8,
)
H1 = ParagraphStyle(
    "H1",
    parent=styles["Heading1"],
    fontName="Deng-Bold",
    fontSize=17,
    leading=23,
    textColor=NAVY,
    spaceBefore=2,
    spaceAfter=9,
    keepWithNext=True,
)
H2 = ParagraphStyle(
    "H2",
    parent=styles["Heading2"],
    fontName="Deng-Bold",
    fontSize=11.8,
    leading=17,
    textColor=TEAL,
    spaceBefore=10,
    spaceAfter=5,
    keepWithNext=True,
)
H3 = ParagraphStyle(
    "H3",
    parent=styles["Heading3"],
    fontName="Deng-Bold",
    fontSize=10.2,
    leading=15,
    textColor=NAVY_2,
    spaceBefore=7,
    spaceAfter=3,
    keepWithNext=True,
)
TABLE_HEAD = ParagraphStyle(
    "TableHead",
    parent=BODY_SMALL,
    fontName="Deng-Bold",
    textColor=WHITE,
    alignment=TA_CENTER,
)
TABLE_CELL = ParagraphStyle(
    "TableCell",
    parent=BODY_SMALL,
    fontSize=8.1,
    leading=11.5,
)
TABLE_CELL_CENTER = ParagraphStyle(
    "TableCellCenter",
    parent=TABLE_CELL,
    alignment=TA_CENTER,
)
CODE = ParagraphStyle(
    "Code",
    fontName="Deng",
    fontSize=8.2,
    leading=12,
    textColor=colors.HexColor("#1E3544"),
    leftIndent=0,
    backColor=PAPER,
    borderColor=GRID,
    borderWidth=0.5,
    borderPadding=8,
    spaceBefore=4,
    spaceAfter=8,
)
TOC1 = ParagraphStyle(
    "TOC1",
    fontName="Deng",
    fontSize=10,
    leading=18,
    leftIndent=0,
    firstLineIndent=0,
    textColor=TEXT,
)
KICKER = ParagraphStyle(
    "Kicker",
    fontName="Deng-Bold",
    fontSize=8,
    leading=10,
    textColor=TEAL,
    spaceAfter=5,
)
COVER_TITLE = ParagraphStyle(
    "CoverTitle",
    fontName="Deng-Bold",
    fontSize=30,
    leading=38,
    textColor=WHITE,
    alignment=TA_LEFT,
)
COVER_SUBTITLE = ParagraphStyle(
    "CoverSubtitle",
    fontName="Deng",
    fontSize=12.5,
    leading=20,
    textColor=colors.HexColor("#DDEAF1"),
    alignment=TA_LEFT,
)


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(text, style)


def bullet(text: str) -> Paragraph:
    return Paragraph(text, BULLET, bulletText="•")


def numbered(number: int, text: str) -> Paragraph:
    return Paragraph(
        f"<b>{number}.</b>&nbsp;&nbsp;{text}",
        ParagraphStyle(
            "Numbered",
            parent=BODY,
            leftIndent=18,
            firstLineIndent=-18,
            spaceAfter=5,
        ),
    )


def callout(title: str, text: str, color=TEAL, bg=TEAL_LIGHT) -> Table:
    title_style = ParagraphStyle(
        "CalloutTitle",
        parent=BODY_SMALL,
        fontName="Deng-Bold",
        textColor=color,
        spaceAfter=3,
    )
    table = Table(
        [[p(f"<b>{title}</b>", title_style), p(text, BODY_SMALL)]],
        colWidths=[26 * mm, None],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.7, color),
                ("LINEBEFORE", (0, 0), (0, -1), 4, color),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def data_table(
    header: list[str],
    rows: list[list[str]],
    widths: list[float] | None = None,
    first_col_bold: bool = False,
) -> Table:
    body: list[list[object]] = [[p(h, TABLE_HEAD) for h in header]]
    for row in rows:
        rendered = []
        for i, cell in enumerate(row):
            if first_col_bold and i == 0:
                rendered.append(
                    p(
                        f"<b>{cell}</b>",
                        ParagraphStyle(
                            "FirstCell",
                            parent=TABLE_CELL,
                            fontName="Deng-Bold",
                            textColor=NAVY,
                        ),
                    )
                )
            else:
                rendered.append(p(cell, TABLE_CELL))
        body.append(rendered)
    table = Table(body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("GRID", (0, 0), (-1, -1), 0.45, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for row_idx in range(1, len(body)):
        style.append(
            (
                "BACKGROUND",
                (0, row_idx),
                (-1, row_idx),
                WHITE if row_idx % 2 else PAPER,
            )
        )
    table.setStyle(TableStyle(style))
    return table


class SystemFlow(Flowable):
    def __init__(self, width: float):
        super().__init__()
        self.width = width
        self.height = 250

    def wrap(self, availWidth: float, availHeight: float):
        self.width = min(self.width, availWidth)
        return self.width, self.height

    def _arrow_down(self, c, x1, y1, y2):
        c.setStrokeColor(TEAL)
        c.setLineWidth(1.4)
        c.line(x1, y1, x1, y2)
        size = 4
        c.setFillColor(TEAL)
        path = c.beginPath()
        path.moveTo(x1, y2 - 1)
        path.lineTo(x1 - size, y2 + size)
        path.lineTo(x1 + size, y2 + size)
        path.close()
        c.drawPath(path, stroke=0, fill=1)

    def _arrow_left(self, c, x1, y, x2):
        c.setStrokeColor(ORANGE)
        c.setLineWidth(1.4)
        c.line(x1, y, x2, y)
        size = 4
        c.setFillColor(ORANGE)
        path = c.beginPath()
        path.moveTo(x2 - 1, y)
        path.lineTo(x2 + size, y + size)
        path.lineTo(x2 + size, y - size)
        path.close()
        c.drawPath(path, stroke=0, fill=1)

    def draw(self):
        c = self.canv
        bar_x = 4
        bar_w = self.width - 66
        bar_h = 35
        gap = 10
        top = self.height - bar_h
        labels = [
            ("01", "文本要求", "Parse count, color, shape, position and relation constraints."),
            ("02", "Program Generator", "Small decoder-only Transformer emits a renderable drawing DSL."),
            ("03", "Render + Visual Verifier", "Render SVG/PNG; predict global quality and per-constraint checks."),
            ("04", "Revision Policy", "Rank edits from verifier feedback; modify one program element per step."),
            ("05", "Submit", "Return the best checked SVG within the three-edit budget."),
        ]
        positions = []
        for i, (num, title, subtitle) in enumerate(labels):
            y = top - i * (bar_h + gap)
            positions.append(y)
            fill = [TEAL, NAVY_2, NAVY, NAVY_2, TEAL][i]
            c.setFillColor(fill)
            c.roundRect(bar_x, y, bar_w, bar_h, 5, stroke=0, fill=1)
            c.setFillColor(WHITE)
            c.setFont("Deng-Bold", 8)
            c.drawString(bar_x + 10, y + bar_h - 13, num)
            c.setFont("Deng-Bold", 9.2)
            c.drawString(bar_x + 30, y + bar_h - 14, title)
            c.setFont("Deng", 7.2)
            c.setFillColor(colors.HexColor("#E6F0F5"))
            c.drawString(bar_x + 30, y + 9, subtitle)
            if i < len(labels) - 1:
                self._arrow_down(
                    c,
                    bar_x + bar_w / 2,
                    y - 1,
                    y - gap + 1,
                )

        loop_x = bar_x + bar_w + 23
        verifier_y = positions[2] + bar_h / 2
        revision_y = positions[3] + bar_h / 2
        c.setStrokeColor(ORANGE)
        c.setLineWidth(1.4)
        c.line(bar_x + bar_w, revision_y, loop_x, revision_y)
        c.line(loop_x, revision_y, loop_x, verifier_y)
        self._arrow_left(c, loop_x, verifier_y, bar_x + bar_w + 2)
        c.saveState()
        c.translate(loop_x + 14, (verifier_y + revision_y) / 2)
        c.rotate(90)
        c.setFillColor(ORANGE)
        c.setFont("Deng-Bold", 7)
        c.drawCentredString(0, 0, "MAX 3 EDITS")
        c.restoreState()


class ProjectDoc(BaseDocTemplate):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
        )
        cover_frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="cover",
        )
        self.addPageTemplates(
            [
                PageTemplate(id="Cover", frames=[cover_frame], onPage=self._cover_page),
                PageTemplate(id="Normal", frames=[frame], onPage=self._normal_page),
            ]
        )

    @staticmethod
    def _cover_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, A4[1] - 285, A4[0], 285, stroke=0, fill=1)
        canvas.setFillColor(TEAL)
        canvas.rect(0, A4[1] - 291, A4[0], 6, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#D9E6EE"))
        canvas.setFont("Deng", 8)
        canvas.drawString(48, 34, "DASE7506 Advanced Machine Learning Methods")
        canvas.drawRightString(A4[0] - 48, 34, "Project Outline  |  v0.1")
        canvas.restoreState()

    @staticmethod
    def _normal_page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.5)
        canvas.line(48, 38, A4[0] - 48, 38)
        canvas.setFont("Deng", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(48, 25, "CanvasAgent  |  DASE7506 Final Project")
        canvas.drawRightString(A4[0] - 48, 25, f"{doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "H1":
            text = flowable.getPlainText()
            key = f"sec-{self.page}-{abs(hash(text)) % 100000}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=0, closed=False)
            self.notify("TOCEntry", (0, text, self.page, key))


def section_title(number: str, title: str) -> Paragraph:
    return p(f"{number}&nbsp;&nbsp;{title}", H1)


def add_footer_space() -> Spacer:
    return Spacer(1, 2)


def build_story() -> list[Flowable]:
    story: list[Flowable] = []

    # Cover
    story.append(Spacer(1, 45))
    story.append(p("FINAL PROJECT / THREE-PERSON GROUP", ParagraphStyle(
        "CoverKicker",
        parent=KICKER,
        textColor=colors.HexColor("#A9D7DA"),
        fontSize=8.5,
    )))
    story.append(Spacer(1, 7))
    story.append(p("CanvasAgent", COVER_TITLE))
    story.append(Spacer(1, 3))
    story.append(
        p(
            "See, Judge, Revise: Closed-Loop Text-to-Vector Drawing<br/>with Visual Feedback",
            COVER_SUBTITLE,
        )
    )
    story.append(Spacer(1, 50))

    cover_cards = Table(
        [
            [
                p("<b>课程</b><br/>DASE7506", BODY_SMALL),
                p("<b>团队</b><br/>3 人", BODY_SMALL),
                p("<b>报告</b><br/>IEEE 风格，主文 ≤ 8 页", BODY_SMALL),
            ],
            [
                p("<b>核心产物</b><br/>三个小型模型 + Agent Loop", BODY_SMALL),
                p("<b>视觉产物</b><br/>SVG / 编辑动画 / 错误热力图", BODY_SMALL),
                p("<b>截止日期</b><br/>2026-12-10 23:59", BODY_SMALL),
            ],
        ],
        colWidths=[53 * mm, 53 * mm, 53 * mm],
    )
    cover_cards.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF4F7")),
                ("GRID", (0, 0), (-1, -1), 6, WHITE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(cover_cards)
    story.append(Spacer(1, 32))
    story.append(
        callout(
            "一句话定义",
            "从零训练一个文本到矢量程序的小型语言模型；让学习到的视觉检查器发现问题，"
            "再由编辑策略在有限预算内反复修改，最终产生可观看、可解释、可复现的绘图过程。",
            TEAL,
            TEAL_LIGHT,
        )
    )
    story.append(Spacer(1, 20))
    story.append(p("团队成员、Student ID、GitHub 链接：最终稿补充", CAPTION))
    story.append(PageBreak())

    # TOC
    toc_title_style = ParagraphStyle("TOCTitle", parent=H1)
    story.append(p("目录", toc_title_style))
    story.append(
        p(
            "本文件是项目执行大纲，不是最终论文。它的作用是冻结研究问题、模块边界、"
            "三人训练责任和结果证据链，减少最后六天的接口返工。",
            BODY,
        )
    )
    story.append(Spacer(1, 8))
    toc = TableOfContents()
    toc.levelStyles = [TOC1]
    toc.dotsMinLevel = 0
    story.append(toc)
    story.append(PageBreak())

    # 1
    story.append(section_title("01", "项目定位与研究问题"))
    story.append(
        callout(
            "研究问题",
            "一个从零训练的视觉程序生成模型，能否借助 learned visual verifier 和 "
            "revision policy，在有限编辑预算内逐步修正自己的组合构图错误？",
            NAVY,
            colors.HexColor("#ECF1F5"),
        )
    )
    story.append(Spacer(1, 10))
    story.append(p("核心背景", H2))
    story.append(
        p(
            "一次性文本生成模型可以画出“看起来合理”的图片，但可能画错对象数量、颜色、"
            "左右关系或连接关系。常见评估只检查最终图像或一个总相似度，无法说明模型是否知道"
            "自己错在哪里，也无法展示修正过程。CanvasAgent 将绘图视作可检查的程序合成问题："
            "文本先转成 DSL，DSL 可被精确渲染；视觉检查器返回逐约束反馈；编辑策略据此选择"
            "下一步修改。"
        )
    )
    story.append(p("三个研究问题", H2))
    story.append(
        numbered(
            1,
            "<b>闭环是否有效？</b> 学习到的视觉验证与修改是否优于一次性生成和单纯多次采样？",
        )
    )
    story.append(
        numbered(
            2,
            "<b>错误如何被修正？</b> 反馈循环主要改善数量、颜色、位置还是关系错误？"
            "验证器能否定位与解释错误？",
        )
    )
    story.append(
        numbered(
            3,
            "<b>代价和失败边界是什么？</b> 增加编辑次数是否值得？在未见组合上，"
            "验证器是否会误判并让错误累积？",
        )
    )
    story.append(p("与课程三部分的关系", H2))
    relation_rows = [
        [
            "Part I · LLM",
            "从零实现 tokenizer 与 decoder-only Transformer；训练 next-token prediction。",
        ],
        [
            "Part II · Reasoning",
            "学习 verifier、逐步骤反馈、候选重排序和有限步自我修正。",
        ],
        [
            "Part III · Agents",
            "render / verify / edit / submit 工具循环，预算、停止条件与可复现评估。",
        ],
    ]
    story.append(
        data_table(
            ["课程部分", "项目中的对应内容"],
            relation_rows,
            [36 * mm, 139 * mm],
            first_col_bold=True,
        )
    )

    # 2
    story.append(PageBreak())
    story.append(section_title("02", "预期贡献与论文故事线"))
    story.append(
        p(
            "论文故事不是“某个生成指标提高了几个点”，而是：一次性生成器会犯可观察的组合错误；"
            "视觉检查器能把这些错误变成可检查的约束反馈；编辑策略能利用反馈修正部分错误，"
            "但错误会在验证器盲区中累积。最后用可视画廊解释哪些情况有效、哪些无效。"
        )
    )
    contributions = [
        (
            "C1 · Controlled Benchmark",
            "完全程序生成、可固定种子复现的 text-to-vector drawing benchmark，包含同分布与组合泛化测试。",
        ),
        (
            "C2 · Three Trainable Models",
            "program generator、visual verifier、revision policy 各自拥有训练脚本、配置、checkpoint 和独立评估。",
        ),
        (
            "C3 · Closed-Loop Agent",
            "一个真实使用渲染与视觉反馈的 perceive–check–edit–submit 循环，而不是一次生成后直接输出。",
        ),
        (
            "C4 · Visual Evaluation",
            "逐约束检查、错误热力图、编辑 storyboard 与失败案例墙，使模型行为可以被直接观察。",
        ),
        (
            "C5 · Failure Analysis",
            "分析反馈何时有效、何时被 verifier 误判，量化编辑预算和组合分布变化的影响。",
        ),
    ]
    story.append(Spacer(1, 4))
    for title, text in contributions:
        story.append(callout(title, text, TEAL, PAPER))
        story.append(Spacer(1, 5))
    story.append(Spacer(1, 4))
    story.append(p("主张—证据映射", H2))
    story.append(
        data_table(
            ["论文主张", "必须提供的证据"],
            [
                ["闭环优于一次性生成", "主实验：相同测试集与相同生成预算下的对照"],
                ["verifier 的反馈是可检查的", "逐约束指标、校准图、错误热力图与案例"],
                ["编辑策略不是随机修改", "learned reviser 与 random/rule edit 的消融"],
                ["系统在真实预算内可复现", "CPU/GPU 时间、调用次数、checkpoint 与复现日志"],
                ["失败边界有解释", "组合测试、OOD 案例和错误累积分析"],
            ],
            [65 * mm, 110 * mm],
        )
    )

    # 3
    story.append(PageBreak())
    story.append(section_title("03", "任务、DSL 与数据协议"))
    story.append(p("第一版范围冻结", H2))
    story.append(
        data_table(
            ["维度", "冻结范围", "目的"],
            [
                ["图元", "圆形、方形、三角形、五角星", "覆盖不同轮廓与可识别性"],
                ["颜色", "红、蓝、绿、黄", "颜色约束与组合泛化"],
                ["对象数量", "1–4 个", "数量错误与组合复杂度"],
                ["画布", "9×9 离散网格", "简化坐标学习与精确评估"],
                ["空间关系", "left / right / above / below / near", "测试组合语义"],
                ["结构关系", "对象间箭头或连线", "测试跨对象的二阶关系"],
                ["语言", "受控英文模板 + 同义改写", "在可复现范围内保留语言变化"],
                ["最大编辑数", "3", "固定单任务推理预算"],
            ],
            [30 * mm, 72 * mm, 73 * mm],
            first_col_bold=True,
        )
    )
    story.append(p("DSL 与渲染器", H2))
    story.append(
        p(
            "DSL 必须可解析、可执行、可渲染，并且错误可以被归因到具体对象或关系。"
            "渲染器是确定性程序，不参与训练；这保证同一程序始终得到相同图像。"
        )
    )
    story.append(
        Preformatted(
            "ADD circle red 2 4 1\n"
            "ADD square blue 7 4 1\n"
            "CONNECT 0 1 yellow\n"
            "MOVE 0 3 4\n"
            "RECOLOR 1 green",
            CODE,
        )
    )
    story.append(p("数据规模与划分", H2))
    story.append(
        data_table(
            ["Split", "建议规模", "用途", "测试时是否可见目标场景"],
            [
                ["Train", "20k–30k", "三模型训练；生成编辑监督标签", "可见，仅用于训练"],
                ["Validation", "2k–3k", "选模型、阈值、停止策略", "不可见"],
                ["ID Test", "2k–3k", "同分布最终测试", "不可见"],
                ["Compositional", "约 1k", "未见颜色—形状或关系组合", "不可见"],
            ],
            [31 * mm, 32 * mm, 80 * mm, 32 * mm],
            first_col_bold=True,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        callout(
            "防泄漏协议",
            "目标场景只用于生成训练标签和 oracle 上界分析。最终 agent 在推理时只能看到文本要求、"
            "当前 DSL、渲染图像和 verifier 输出，不能访问目标 SVG、测试场景坐标或隐藏评分标签。",
            ORANGE,
            ORANGE_LIGHT,
        )
    )

    # 4
    story.append(PageBreak())
    story.append(section_title("04", "系统架构与三个可训练模型"))
    story.append(Spacer(1, 5))
    story.append(SystemFlow(155 * mm))
    story.append(p("图 1 · CanvasAgent 的 perceive–check–edit–submit 循环", CAPTION))
    story.append(p("4.1 Program Generator", H2))
    story.append(
        p(
            "小型 decoder-only Transformer，从零训练。把绘图要求与程序 token 拼成序列，"
            "使用 teacher forcing 优化 next-token prediction。推理阶段使用 grammar-constrained "
            "decoding，只允许当前 DSL 状态下的合法 token，避免生成不可渲染程序。"
        )
    )
    story.append(p("4.2 Visual Verifier", H2))
    story.append(
        p(
            "文本编码器读取绘图要求，小型 CNN 读取渲染图像，两者通过轻量 cross-attention 融合。"
            "模型输出整体匹配分数与逐约束二分类结果，例如是否存在红色圆形、数量是否为 2、"
            "蓝色对象是否在红色对象右侧。训练数据包含颜色、数量、位置和关系扰动。"
        )
    )
    story.append(p("4.3 Revision Policy", H2))
    story.append(
        p(
            "给定当前 program、描述、verifier 检查与候补 edit，模型输出最值得执行的编辑。"
            "训练时，在训练场景上枚举候选 edit，并按照实际视觉改善打标签，形成 learning-to-rank "
            "数据集。测试时只使用 verifier 的预测，不读取目标场景。"
        )
    )
    story.append(p("4.4 Controller 与停止规则", H2))
    story.append(
        p(
            "每轮只执行一个编辑并重新渲染、重新检查。达到验证集校准的高置信度、预测改善不足、"
            "程序无效或达到 3 次编辑上限时停止。最终提交仍然通过渲染器验证的最佳程序。"
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        data_table(
            ["模型", "建议规模", "训练目标", "独立 checkpoint"],
            [
                ["Program Generator", "约 1–3M 参数", "next-token prediction", "是"],
                ["Visual Verifier", "约 1–4M 参数", "overall + constraint labels", "是"],
                ["Revision Policy", "< 0.5M 参数", "learning-to-rank / BCE", "是"],
            ],
            [44 * mm, 33 * mm, 72 * mm, 26 * mm],
            first_col_bold=True,
        )
    )

    # 5
    story.append(PageBreak())
    story.append(section_title("05", "三人分工与共享责任"))
    story.append(
        p(
            "三名成员都必须拥有独立代码模块、模型训练脚本、配置文件、输出结果和报告章节。"
            "可视化由成员 C 主导，但另外两人必须提交各自模型的解释图与失败案例。"
        )
    )
    division_rows = [
        [
            "<b>成员 A</b><br/>训练任务：Program Generator",
            "DSL、tokenizer、数据生成、constraint decoding、训练与推理；"
            "输出 generator checkpoint、valid-program rate、生成案例。",
            "任务定义、数据设计、生成器章节；贡献样本与训练日志。",
        ],
        [
            "<b>成员 B</b><br/>训练任务：Visual Verifier",
            "正负样本扰动、文本/图像编码、逐约束预测、校准、误差热力图；"
            "输出 verifier checkpoint、AUC/ECE/locality。",
            "verifier 章节、校准图、错误定位分析和失败案例。",
        ],
        [
            "<b>成员 C</b><br/>训练任务：Revision Policy",
            "候选 edit 生成、learning-to-rank 训练、agent controller、HTML gallery；"
            "输出 reviser checkpoint、编辑轨迹和主复现入口。",
            "系统流程、闭环实验、可视化与集成章节。",
        ],
    ]
    story.append(
        data_table(
            ["成员与模型", "代码 / 训练任务", "报告与证据"],
            division_rows,
            [42 * mm, 78 * mm, 55 * mm],
        )
    )
    story.append(p("全员共同完成", H2))
    for text in [
        "冻结 DSL、数据划分、验证集使用规则与最终测试协议。",
        "共同设计 baselines、消融、评价指标和可视化案例选择标准。",
        "交叉运行其他成员的代码，检查 checkpoint、日志和结果是否可复现。",
        "共同完成 Introduction、Related Work、Results、Limitations 和最终 PDF。",
    ]:
        story.append(bullet(text))
    story.append(Spacer(1, 5))
    story.append(
        callout(
            "贡献声明的证据来源",
            "最终 contribution statement 不应只写抽象分工。每位成员需要提供：自己的 commit、"
            "训练配置、checkpoint hash、实验结果文件和负责的报告段落。",
            NAVY,
            colors.HexColor("#ECF1F5"),
        )
    )

    # 6
    story.append(PageBreak())
    story.append(section_title("06", "实验设计与评价"))
    story.append(p("主对照", H2))
    story.append(
        data_table(
            ["编号", "系统", "检验的问题"],
            [
                ["B0", "模板 / 检索式绘图", "简单任务上的规则下界与数据难度"],
                ["B1", "一次性 Transformer", "基础生成能力"],
                ["B2", "生成 5 个候选 + 随机选择", "采样本身是否足够"],
                ["B3", "生成 5 个候选 + verifier 重排序", "verifier 是否提供有效选择信号"],
                ["Ours", "生成 → 检查 → 学习型编辑 → 再检查", "闭环是否超过只重排序"],
                ["Oracle", "目标感知的选择与停止", "闭环误差来自 verifier 还是 reviser 的上界"],
            ],
            [15 * mm, 87 * mm, 73 * mm],
            first_col_bold=True,
        )
    )
    story.append(p("关键消融", H2))
    story.append(
        data_table(
            ["消融", "改动", "希望区分的解释"],
            [
                ["Verifier granularity", "只输出总分，去除逐约束检查", "细粒度反馈是否必要"],
                ["Stopping rule", "固定 3 次编辑 vs 校准停止", "额外编辑是否带来净收益"],
                ["Revision signal", "learned reviser vs random/rule edit", "策略本身是否有效"],
                ["Conditioning", "去 instruction 的生成器", "文本条件是否真的被使用"],
                ["Composition", "ID test vs compositional test", "性能下降是否来自关系泛化"],
            ],
            [38 * mm, 67 * mm, 70 * mm],
            first_col_bold=True,
        )
    )
    story.append(p("评价指标", H2))
    metrics = [
        "<b>程序层：</b>解析成功率、可渲染率、DSL 语法有效率。",
        "<b>视觉约束：</b>对象数量、图元、颜色、位置、空间关系、连接关系逐项准确率。",
        "<b>图像层：</b>像素 IoU、几何距离或目标场景的 raster similarity，仅用于辅助。",
        "<b>Verifier：</b>per-constraint macro-F1、AUC、ECE、saliency localization IoU。",
        "<b>Agent：</b>编辑成功率、错误累积率、停止准确率、平均调用数与耗时。",
        "<b>可视证据：</b>成功案例、失败案例、编辑前后对照和错误类别分布。",
    ]
    for text in metrics:
        story.append(bullet(text))
    story.append(Spacer(1, 4))
    story.append(
        callout(
            "分析原则",
            "每个总指标必须能拆回具体错误类型；每个改善主张必须同时有定量结果和可视化案例。"
            "如果闭环不优于 reranking，也要解释原因，而不是隐藏负结果。",
            ORANGE,
            ORANGE_LIGHT,
        )
    )

    # 7
    story.append(PageBreak())
    story.append(section_title("07", "可视化交付物"))
    story.append(
        p(
            "最终可视化不是单个 GIF，而是一个可重复生成的自包含 HTML gallery。"
            "所有图像、约束检查、编辑轨迹和统计都来自冻结 checkpoint 与固定测试样本。"
        )
    )
    visual_rows = [
        ["输入", "文本要求、解析后的约束列表、初始 DSL"],
        ["初始生成", "P0 程序、渲染 SVG、整体 verifier 分数"],
        ["检查", "逐约束 ✓/×、错误分类、图像 mismatch/attention heatmap"],
        ["编辑", "每轮选择的动作、修改前后对照、verifier 分数变化"],
        ["停止", "停止原因、总调用数、最终提交程序和 final SVG"],
        ["案例墙", "成功、误判、错误累积、OOD 泛化失败"],
    ]
    story.append(
        data_table(
            ["视图", "展示内容"],
            visual_rows,
            [30 * mm, 145 * mm],
            first_col_bold=True,
        )
    )
    story.append(Spacer(1, 7))
    story.append(p("建议的页面布局", H2))
    story.append(
        Preformatted(
            "[ Left panel ]              [ Right panel ]\n"
            "Instruction                 Constraint checklist\n"
            "Initial SVG    ───►         Verifier heatmap\n"
            "Edit 1 / 2 / 3  ───►        Score & decision trace\n"
            "Final SVG                   Stop reason / runtime",
            CODE,
        )
    )
    story.append(p("输出文件", H2))
    for text in [
        "results/gallery/index.html：自包含主页面。",
        "results/gallery/{case_id}.svg：每个案例的初始、中间和最终 SVG。",
        "results/figures/*.png：论文使用的校准图、编辑曲线和错误分布。",
        "results/failure-taxonomy.csv：错误类型、原因与案例编号。",
        "results/main.json：主要实验原始输出，供复现脚本比较。",
    ]:
        story.append(bullet(text))

    # 8
    story.append(PageBreak())
    story.append(section_title("08", "八页论文结构"))
    paper_rows = [
        ["Abstract", "研究问题、三模型系统、主要发现、GitHub 链接", "0.4 页"],
        ["1 Introduction", "一次性生成的失败、闭环 motivation、三个 RQ、贡献", "1.0 页"],
        ["2 Related Work", "视觉程序合成、learned verifier / self-refinement、tool-using agents", "0.7 页"],
        ["3 Benchmark", "DSL、渲染器、语言模板、split、防泄漏协议", "1.1 页"],
        ["4 CanvasAgent", "generator、verifier、reviser、agent loop 和 pseudocode", "1.7 页"],
        ["5 Setup", "模型规格、数据、baselines、指标和计算环境", "0.8 页"],
        ["6 Results", "主实验、校准、编辑预算、消融和统计区间", "1.3 页"],
        ["7 Visual Failure Analysis", "成功/误判/OOD/错误累积的案例图", "0.8 页"],
        ["8 Discussion + Limitations", "合成语言、二维范围、sample efficiency 和未来工作", "0.5 页"],
        ["Reproducibility", "仓库、数据、checkpoint、命令和硬件", "0.3 页"],
    ]
    story.append(
        data_table(
            ["章节", "写作内容", "预算"],
            paper_rows,
            [42 * mm, 115 * mm, 18 * mm],
            first_col_bold=True,
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        callout(
            "摘要必须包含",
            "完整公开 GitHub 链接；一段问题陈述；三个模型的闭环结构；主结果；"
            "以及一个具体的限制或负结果。不要用“取得了显著提升”代替数值和证据。",
            NAVY,
            colors.HexColor("#ECF1F5"),
        )
    )
    story.append(p("Related Work 的组织方式", H2))
    for text in [
        "视觉程序合成与矢量图生成：说明为什么程序表示比纯像素输出更适合可检查反馈。",
        "Test-time verification / self-refinement：说明本项目关注视觉 evidence，而不是文本自我批评。",
        "Tool-using agents：说明 render、verify、edit 是明确的外部动作，且有预算和停止条件。",
        "Evaluation：说明逐约束检查和可视化分析为何比单一图像相似度更接近本任务目标。",
    ]:
        story.append(bullet(text))

    # 9
    story.append(PageBreak())
    story.append(section_title("09", "仓库、复现与提交物"))
    story.append(p("建议目录", H2))
    story.append(
        Preformatted(
            "canvas_agent/\n"
            "  canvasagent/\n"
            "    dsl/  data/  render/  models/  agent/  evaluation/  visualization/\n"
            "  configs/\n"
            "  checkpoints/\n"
            "  scripts/\n"
            "    generate_data.py  train_generator.py  train_verifier.py\n"
            "    train_reviser.py  evaluate.py  build_gallery.py\n"
            "  results/\n"
            "  report/\n"
            "  README.md  REPRODUCE.md  requirements.lock\n"
            "  reproduce.py",
            CODE,
        )
    )
    story.append(p("一键复现入口", H2))
    story.append(
        p(
            "最终仓库必须同时支持“使用 checkpoint 直接复现”和“从零训练”两条路径。"
            "评测者默认不应需要重新训练三个模型。"
        )
    )
    story.append(
        Preformatted(
            "# 使用已提供 checkpoint 复现主要结果与图表\n"
            "python reproduce.py --config configs/final.json --device cpu\n\n"
            "# 从零训练（可选，README 中给出预计时间和硬件）\n"
            "python scripts/generate_data.py --seed 7506\n"
            "python scripts/train_generator.py --config configs/generator.json\n"
            "python scripts/train_verifier.py --config configs/verifier.json\n"
            "python scripts/train_reviser.py --config configs/reviser.json",
            CODE,
        )
    )
    story.append(p("必要的可复现文件", H2))
    reproduce_rows = [
        ["源码", "三个训练脚本、agent loop、renderer、evaluation、visualization"],
        ["配置", "数据种子、模型结构、训练超参数、停止阈值"],
        ["Checkpoint", "generator、verifier、reviser；记录参数数和 SHA-256"],
        ["数据", "确定性数据生成器 + manifest；必要时附压缩小样本"],
        ["结果", "main.json、测试预测、每案例编辑轨迹、主要图表"],
        ["说明", "依赖版本、环境安装、数据生成、复现命令、硬件和预计时间"],
        ["报告", "PDF、LaTeX/Word 源文件、图表源文件和参考文献"],
    ]
    story.append(
        data_table(
            ["类别", "内容"],
            reproduce_rows,
            [28 * mm, 147 * mm],
            first_col_bold=True,
        )
    )

    # 10
    story.append(PageBreak())
    story.append(section_title("10", "六天执行排期"))
    timeline_rows = [
        ["12 月 4 日", "冻结 DSL、语言模板、数据规模、接口和评价协议；建立仓库骨架", "全员"],
        ["12 月 5 日", "数据生成、SVG renderer、generator baseline smoke run", "A 主导；B/C 提供扰动与接口"],
        ["12 月 6 日", "三模型并行训练；完成独立验证脚本和初始 checkpoint", "A / B / C"],
        ["12 月 7 日", "集成 agent loop；跑通首批可视化案例；修复接口问题", "C 主导；全员联调"],
        ["12 月 8 日", "主实验、消融、compositional test；冻结最终配置", "全员按模块负责"],
        ["12 月 9 日", "从干净环境复现；完成 README、图表和论文初稿", "全员分章节"],
        ["12 月 10 日", "完成 8 页 PDF、公开 GitHub、最终复现检查和提交", "全员"],
    ]
    story.append(
        data_table(
            ["日期", "目标", "负责人"],
            timeline_rows,
            [25 * mm, 120 * mm, 30 * mm],
            first_col_bold=True,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        callout(
            "里程碑门槛",
            "12 月 6 日结束时，三个模型必须各自至少有一个可加载 checkpoint；"
            "12 月 7 日结束时，单条案例必须能从文本走到 final SVG 并生成可视化；"
            "12 月 8 日之后不再增加模型类型或场景类型。",
            TEAL,
            TEAL_LIGHT,
        )
    )
    story.append(p("每日协作规则", H2))
    for text in [
        "每天结束前提交一个可运行的 commit，而不是只提交 notebook 截图。",
        "模型输出必须有固定 JSON schema，避免集成时互相解析自然语言。",
        "数据、配置和测试 split 一旦冻结，改动必须记录在 CHANGELOG。",
        "每个人每天至少运行一次其他成员的主入口，尽早发现接口问题。",
    ]:
        story.append(bullet(text))

    # 11
    story.append(PageBreak())
    story.append(section_title("11", "风险控制与范围裁剪"))
    risk_rows = [
        [
            "Generator 产生无效 DSL",
            "语法约束解码；无效程序不得进入最终统计；保留解析失败案例。",
            "A",
        ],
        [
            "Verifier 学到捷径",
            "结构化扰动、平衡约束标签、组合测试、错误定位验证。",
            "B",
        ],
        [
            "闭环不优于 reranking",
            "保留 verifier reranking 作为可成立系统；报告 reviser 失败与原因。",
            "C",
        ],
        [
            "训练不收敛",
            "缩小到 1–3 个对象与四种图元；优先保证可复现而非规模。",
            "全员",
        ],
        [
            "接口集成延误",
            "所有模块只交换 JSON；12 月 4 日冻结 schema。",
            "全员",
        ],
        [
            "报告只在堆指标",
            "每个主要结果配一张视觉案例或错误分类图；限制纯表格页数。",
            "全员",
        ],
    ]
    story.append(
        data_table(
            ["风险", "应对方式", "负责人"],
            risk_rows,
            [42 * mm, 105 * mm, 18 * mm],
            first_col_bold=True,
        )
    )
    story.append(Spacer(1, 8))
    story.append(p("范围裁剪顺序", H2))
    story.append(
        p(
            "若时间不足，按以下顺序裁剪，始终保留完整闭环和三个可训练模块："
        )
    )
    for index, text in enumerate([
        "取消 near 与部分关系组合，只保留 left/right/above/below。",
        "取消多候选 beam search，只保留单程序生成与最多两次编辑。",
        "取消中等以上规模模型，保留更小 checkpoint。",
        "取消复杂 heatmap，保留逐约束检查与对象框级定位。",
        "只保留一个 OOD 测试集，把其他额外分析放进 appendix。",
    ], start=1):
        story.append(numbered(index, text))
    story.append(Spacer(1, 6))
    story.append(
        callout(
            "冻结边界",
            "只做二维几何场景；不做遮挡深度、真实照片、开放域自然语言、图像编辑或大型预训练模型。"
            "这些都不影响本项目回答闭环视觉反馈是否有效。",
            ORANGE,
            ORANGE_LIGHT,
        )
    )

    # Final checklist
    story.append(PageBreak())
    story.append(section_title("12", "启动前必须确认"))
    story.append(p("技术确认", H2))
    for text in [
        "三人均有可运行 PyTorch 环境；至少一台机器有 GPU，CPU fallback 可完成小模型 smoke training。",
        "所有人接受固定 JSON 接口与固定种子；不以 notebook 作为唯一交付物。",
        "所有模型均从随机初始化训练，不使用预训练权重或 MP1–MP3 的代码与数据。",
        "GitHub 仓库最终公开；checkpoint、配置、数据生成器和主要结果可以随仓库交付。",
    ]:
        story.append(bullet(text))
    story.append(p("提交前验收", H2))
    checklist_rows = [
        ["研究问题", "在 Introduction 前两段明确陈述，并与三个 RQ 对应"],
        ["完整性", "生成器、verifier、reviser 均有训练日志、checkpoint 和结果"],
        ["闭环", "至少一条命令可复现从文本到最终 SVG 的完整轨迹"],
        ["可视化", "至少 8 个成功案例和 8 个失败案例进入 gallery"],
        ["消融", "至少两组与核心主张直接相关的 controlled ablations"],
        ["论文", "主文不超过 8 页；摘要含 GitHub 链接；限制与负结果明确"],
        ["复现", "从干净 clone 开始，一条命令生成主要结果与图表"],
        ["提交", "最终文件名、PDF、公开仓库和贡献声明全部核对"],
    ]
    story.append(
        data_table(
            ["检查项", "验收标准"],
            checklist_rows,
            [32 * mm, 143 * mm],
            first_col_bold=True,
        )
    )
    story.append(Spacer(1, 14))
    story.append(
        callout(
            "项目的一句话成功标准",
            "评测者能在几分钟内复现一组图形，并通过可视化界面清楚看到：模型第一稿错在哪里、"
            "如何检查、如何修改，以及哪些错误最终仍然无法修正。",
            NAVY,
            colors.HexColor("#ECF1F5"),
        )
    )
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=0.6, color=GRID))
    story.append(
        p(
            "团队成员、Student ID、最终 GitHub URL 和贡献声明将在提交版补充。",
            CAPTION,
        )
    )

    return story


def main() -> None:
    doc = ProjectDoc(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=48,
        rightMargin=48,
        topMargin=48,
        bottomMargin=48,
        title="CanvasAgent: Project Outline",
        author="DASE7506 Project Team",
        subject="Three-person final project outline",
    )
    # Cover uses one page template; the body switches to the normal template.
    story = build_story()
    # Insert an explicit switch after the cover.
    from reportlab.platypus import NextPageTemplate

    story.insert(
        1,
        NextPageTemplate("Normal"),
    )
    doc.multiBuild(story)
    print(OUTPUT)


if __name__ == "__main__":
    main()
