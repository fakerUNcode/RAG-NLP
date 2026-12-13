"""Generate Gemini Soft Sky-Blue Glow charts and a 9-slide beginner-friendly showcase PPTX.

Design tokens strictly follow project-root `DESIGN.md` (Gemini from VoltAgent/awesome-design-md).
Audience: General / non-NLP listeners (showcase style, low information density, plain analogies).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "deliverables" / "week2_week3_gpu_rtx5080_results.json"
FIG_DIR = REPO_ROOT / "deliverables" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PPT_OUT_WIN = REPO_ROOT / "deliverables" / "ScopeRF-RAG_核心问题与算法机制.pptx"

# --- Exact Gemini Soft Sky-Blue Glow tokens from DESIGN.md ---
HEX_CANVAS = "#F8FAFD"
HEX_BLUE = "#1A73E8"
HEX_SKY = "#4285F4"
HEX_SKY_SOFT = "#A8C7FA"
HEX_TEAL = "#0D9488"
HEX_CORAL = "#D93025"
HEX_AMBER = "#D97706"
HEX_SLATE = "#9AA0A6"
HEX_INK = "#1F2937"
HEX_INK2 = "#5F6368"
HEX_BORDER = "#DCE5F5"

CANVAS = RGBColor(0xF8, 0xFA, 0xFD)
SURFACE = RGBColor(0xFF, 0xFF, 0xFF)
TINT_SKY = RGBColor(0xE8, 0xF0, 0xFE)
TINT_SKY2 = RGBColor(0xEE, 0xF4, 0xFF)
TINT_GLOW = RGBColor(0xDB, 0xEA, 0xFE)
TINT_MINT = RGBColor(0xEC, 0xFD, 0xF5)
TINT_CORAL = RGBColor(0xFE, 0xF2, 0xF2)
TINT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

BLUE = RGBColor(0x1A, 0x73, 0xE8)
SKY = RGBColor(0x42, 0x85, 0xF4)
TEAL = RGBColor(0x0D, 0x94, 0x88)
CORAL = RGBColor(0xD9, 0x30, 0x25)
AMBER = RGBColor(0xD9, 0x77, 0x06)

INK = RGBColor(0x1F, 0x29, 0x37)
INK2 = RGBColor(0x5F, 0x63, 0x68)
MUTED = RGBColor(0x80, 0x86, 0x8B)
BORDER = RGBColor(0xDC, 0xE5, 0xF5)
BORDER_CORAL = RGBColor(0xFA, 0xD2, 0xCF)
BORDER_MINT = RGBColor(0xA7, 0xF3, 0xD0)
BORDER_AMBER = RGBColor(0xFD, 0xE6, 0x8A)

FONT_MAIN = "Microsoft YaHei"
TOTAL_SLIDES = 9


def make_showcase_charts(data: dict) -> tuple[Path, Path]:
    # --- Chart 1 (Slide 7): Chunking Integrity + LegalBench-RAG Proviso/Safe Boost ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.85), dpi=240)
    fig.patch.set_facecolor(HEX_CANVAS)
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")

    ch_rows = {r["name"]: r["metrics"] for r in data["stage_a_legalbench_chunking"]}
    ch_labels = ["按字数硬剪\n(FixedChar)", "普通语义滑窗\n(耗时 11.75s)", "我们的算法\n(耗时 2.47s · 0%串味)"]
    ch_keys = ["FixedChar(360)", "SymSemantic(buf=1,p=80)", "AMRF(LP,aniso=True,ms=True)"]
    integ = [ch_rows[k]["Span_Integrity_Rate"] * 100.0 for k in ch_keys]
    colors1 = [HEX_SLATE, HEX_SKY_SOFT, HEX_BLUE]

    bars1 = ax1.bar(range(3), integ, width=0.50, color=colors1, edgecolor="none", zorder=3)
    for b, v in zip(bars1, integ):
        ax1.text(
            b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=11.5, fontweight="bold",
            color=HEX_BLUE if v > 70 else HEX_INK2,
        )
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(ch_labels, fontsize=9.8, fontweight="bold", color=HEX_INK)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("条款+但书完整保留率 (%)", fontsize=10, color=HEX_INK2, fontweight="bold")
    ax1.set_title("① 入库切分：能否保住完整条款不劈散？", fontsize=11.5, fontweight="bold", color=HEX_INK, pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color=HEX_BORDER, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(HEX_BORDER)
    ax1.spines["bottom"].set_color(HEX_BORDER)

    # Panel 2: Real LegalBench-RAG Compression (Provence ICLR 25 vs Provence + ScopeRF)
    rows = {r["name"]: r["metrics"] for r in data["stage_b_legalbench_compression_r045"]}
    p_base = rows["Provence-ICLR25(r=0.45)"]
    p_ours = rows["Provence+ScopeRF(r=0.45)"]

    metrics_show = [
        ("SCR_Parent_Closure", "父标题留存"),
        ("ESR_Proviso_Survival", "但书例外留存"),
        ("Scope_Safe_Rate", "完全不断章取义"),
    ]
    x2 = np.arange(len(metrics_show))
    w = 0.32
    vals_base = [p_base[k] * 100.0 for k, _ in metrics_show]
    vals_ours = [p_ours[k] * 100.0 for k, _ in metrics_show]

    b_base = ax2.bar(x2 - w / 2, vals_base, width=w, color=HEX_SKY_SOFT, label="国际最新基线 Provence (ICLR 25)", zorder=3)
    b_ours = ax2.bar(x2 + w / 2, vals_ours, width=w, color=HEX_TEAL, label="叠加我们的作用域锁 (Provence+ScopeRF)", zorder=3)
    for b, v in zip(b_base, vals_base):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_INK2)
    for b, v in zip(b_ours, vals_ours):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=HEX_TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in metrics_show], fontsize=10.2, fontweight="bold", color=HEX_INK)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("留存 / 达标率 (%)", fontsize=10, color=HEX_INK2, fontweight="bold")
    ax2.set_title("② 瘦身 56% 后：给国际最新方法加装“作用域锁”", fontsize=11.5, fontweight="bold", color=HEX_INK, pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color=HEX_BORDER, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(HEX_BORDER)
    ax2.spines["bottom"].set_color(HEX_BORDER)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.8)

    fig.tight_layout(w_pad=2.8)
    fig1 = FIG_DIR / "fig_showcase_chunking.png"
    fig.savefig(fig1, bbox_inches="tight", facecolor=HEX_CANVAS)
    plt.close(fig)

    # --- Chart 2 (Slide 8): End-to-End Qwen3-4B Accuracy & Polarity-Flip Rate ---
    pfr_rows = {r["name"]: r for r in data["stage_c_contractnli_pfr_audit"]}
    items = [
        ("不压缩全文\n(142ms)", "NoCompression"),
        ("按生僻度删\n(88ms)", "AbsEntropy-Qwen0.5B(r=0.45)"),
        ("普通互信息\n(86ms)", "IsolatedMI-Qwen0.5B(r=0.45)"),
        ("ScopeRF-MIC\n(85ms · 快1.69×)", "ScopeRF-MIC-Qwen0.5B(r=0.45)"),
    ]
    accs = [pfr_rows[k]["NLI_Accuracy"] * 100.0 for _, k in items]
    flips = [pfr_rows[k]["Polarity_Flip_Rate"] * 100.0 for _, k in items]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=240)
    fig.patch.set_facecolor(HEX_CANVAS)
    ax.set_facecolor("#FFFFFF")

    x = np.arange(len(items))
    w = 0.34
    b_acc = ax.bar(x - w / 2, accs, width=w, color=HEX_BLUE, label="AI 问答判断准确率 (%) ↑ 越高越好", zorder=3)
    b_pfr = ax.bar(x + w / 2, flips, width=w, color=HEX_CORAL, alpha=0.88, label="压缩致“答反”概率 (%) ↓ 越低越好", zorder=3)

    for b, v in zip(b_acc, accs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_BLUE)
    for b, v in zip(b_pfr, flips):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_CORAL)

    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in items], fontsize=9.2, fontweight="bold", color=HEX_INK)
    ax.set_ylim(0, 82)
    ax.set_ylabel("百分比 (%)", fontsize=10, fontweight="bold", color=HEX_INK2)
    ax.set_title("端到端真实合同问答（Qwen3-4B · 瘦身约 58%）", fontsize=11.2, fontweight="bold", color=HEX_INK, pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color=HEX_BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HEX_BORDER)
    ax.spines["bottom"].set_color(HEX_BORDER)
    ax.legend(frameon=False, loc="upper left", fontsize=9.0)

    fig.tight_layout()
    fig2 = FIG_DIR / "fig_showcase_end2end.png"
    fig.savefig(fig2, bbox_inches="tight", facecolor=HEX_CANVAS)
    plt.close(fig)
    return fig1, fig2


def make_formula_cards() -> tuple[Path, Path]:
    """Render publication-grade Matplotlib mathtext formula blocks with explicit NLP object legends."""
    # --- Formula 1 (Slide 5): AMRF Boundary Energy + MAD Threshold ---
    fig, ax = plt.subplots(figsize=(6.4, 2.55), dpi=280)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.axis("off")

    ax.text(
        0.02, 0.93, "处理对象：单元 i = 合同里的 1 句话/条文行；e_i = 该句的 768 维语义向量",
        fontsize=9.2, fontweight="bold", color=HEX_BLUE, va="top", ha="left",
    )
    ax.text(
        0.50, 0.62,
        r"$E(i) = \lambda\, D_{\mathrm{fine}}(i) + (1-\lambda)\, D_{\mathrm{macro}}(i) + \gamma\, S_{\mathrm{onset}}(i{+}1) - \eta\, S_{\mathrm{bind}}(i, i{+}1)$",
        fontsize=11.9, color=HEX_INK, va="center", ha="center",
    )
    ax.text(
        0.50, 0.40,
        "相邻 1 句 / 3 句余弦距离 (1 − cos)        新标题加分 (+)        但书胶水扣分 (−)",
        fontsize=8.6, color=HEX_INK2, va="center", ha="center",
    )
    ax.axhline(0.29, xmin=0.04, xmax=0.96, color=HEX_BORDER, linewidth=1.0)
    ax.text(
        0.50, 0.14,
        r"$\tau = \max\left(E_{\mathrm{floor}},\;\; \mathrm{median}(E) + k \cdot 1.4826 \cdot \mathrm{MAD}(E)\right)$",
        fontsize=11.8, color=HEX_TEAL, va="center", ha="center",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    f1 = FIG_DIR / "fig_formula_amrf.png"
    fig.savefig(f1, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Formula 2 (Slide 6): ScopeRF-MIC Joint MI + Scope-Closed Submodular Knapsack ---
    fig, ax = plt.subplots(figsize=(6.4, 2.65), dpi=280)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.axis("off")

    ax.text(
        0.02, 0.94, "处理对象：Q = 用户提问；u = 候选句；S = 已留句集合；B = 保留字数上限(45%)",
        fontsize=8.9, fontweight="bold", color=HEX_BLUE, va="top", ha="left",
    )
    ax.text(
        0.50, 0.68,
        r"$I_{\mathrm{RF}}(Q; u) = (1-w)\, I(Q; u) + w\, I(Q;\; \mathrm{parent}(u) \cup u)$",
        fontsize=11.8, color=HEX_INK, va="center", ha="center",
    )
    ax.text(
        0.50, 0.49,
        r"其中  $I(Q; x) = \max(0,\; H(Q) - H(Q \mid x))$  （不看资料的困惑度 − 看完 x 后剩余困惑度）",
        fontsize=9.1, color=HEX_INK2, va="center", ha="center",
    )
    ax.axhline(0.37, xmin=0.04, xmax=0.96, color=HEX_BORDER, linewidth=1.0)
    ax.text(
        0.02, 0.30, "预算 B 内的图闭包约束背包贪心（按词重叠扣分 + 整束打包）：",
        fontsize=9.5, fontweight="bold", color=HEX_TEAL, va="top", ha="left",
    )
    ax.text(
        0.50, 0.11,
        r"$\mathrm{Utility}(u \mid S) = \frac{I_{\mathrm{RF}}(Q; u) - \beta\,\mathrm{Jaccard}(u, S)}{\mathrm{len}(u)^{0.15}}, \quad u \in S \Rightarrow \mathcal{A}_{\mathrm{scope}}(u) \subseteq S$",
        fontsize=11.3, color=HEX_INK, va="center", ha="center",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    f2 = FIG_DIR / "fig_formula_scoperf.png"
    fig.savefig(f2, facecolor="#FFFFFF")
    plt.close(fig)
    return f1, f2


# --- Gemini Visual Primitives ---
def _set_bg(slide, color: RGBColor = CANVAS) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_glow_orb(slide, left: float, top: float, size: float, color: RGBColor = TINT_SKY) -> None:
    orb = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left), Inches(top), Inches(size), Inches(size))
    orb.fill.solid()
    orb.fill.fore_color.rgb = color
    orb.line.fill.background()
    orb.shadow.inherit = False


def _add_pill(slide, left: float, top: float, width: float, height: float, text: str,
              fill_rgb=TINT_SKY, text_rgb=BLUE, font_size: float = 11.5, bold: bool = True):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = 0.48
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = text
    p.font.name = FONT_MAIN
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = text_rgb
    return sh


def _add_card(slide, left: float, top: float, width: float, height: float,
              fill_rgb=SURFACE, border_rgb=BORDER, border_pt: float = 1.1, radius: float = 0.08):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb
    sh.line.width = Pt(border_pt)
    sh.shadow.inherit = False
    return sh


def _add_header(slide, tag: str, headline: str, page_num: int) -> None:
    # Subtle Gemini top-right ambient glow
    _add_glow_orb(slide, 11.4, -0.9, 2.8, TINT_SKY2)

    # Pill tag
    _add_pill(slide, 0.65, 0.34, 2.65, 0.36, tag, fill_rgb=TINT_SKY, text_rgb=BLUE, font_size=10.5)

    # Plain-language takeaway headline
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.78), Inches(12.0), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = headline
    p.font.name = FONT_MAIN
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = INK

    # Soft hairline divider
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.44), Inches(12.03), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = BORDER
    div.line.fill.background()

    # Clean footer
    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.05), Inches(9.0), Inches(0.3))
    pf = ft.text_frame.paragraphs[0]
    pf.text = "ScopeRF-RAG · 让 AI 读懂复杂合同的逻辑边界"
    pf.font.name = FONT_MAIN
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(0.88), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / {TOTAL_SLIDES}"
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(9.5)
    pp.font.bold = True
    pp.font.color.rgb = MUTED


def _add_card_text(slide, left: float, top: float, width: float, height: float,
                   title: str, lines: list[str], title_rgb=INK, body_size: float = 14.0,
                   title_size: float = 16.5, bullet: bool = True, space_after: float = 10.0):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = title_rgb
    p0.space_after = Pt(space_after)

    for ln in lines:
        p = tf.add_paragraph()
        p.text = f"•  {ln}" if bullet else ln
        p.font.name = FONT_MAIN
        p.font.size = Pt(body_size)
        p.font.color.rgb = INK2
        p.space_after = Pt(space_after - 1.5)
    return tb


def build_showcase_ppt(data: dict, fig1: Path, fig2: Path, f_amrf: Path, f_scoperf: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # Slide 1: Cover (Gemini Soft Sky-Blue Glow — Airy & Friendly)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, CANVAS)
    _add_glow_orb(s1, 9.2, -1.2, 5.2, TINT_SKY)
    _add_glow_orb(s1, 10.6, 3.6, 4.0, TINT_GLOW)
    _add_glow_orb(s1, -1.0, 5.4, 3.2, TINT_SKY2)

    _add_pill(s1, 0.9, 1.35, 3.9, 0.44, "ScopeRF-RAG · 专题展示与原理解析", fill_rgb=TINT_SKY, text_rgb=BLUE, font_size=12.5)

    tb_h = s1.shapes.add_textbox(Inches(0.9), Inches(2.05), Inches(10.8), Inches(1.5))
    tf_h = tb_h.text_frame
    tf_h.word_wrap = True
    p_h = tf_h.paragraphs[0]
    p_h.text = "让 AI 读合同不再「断章取义」"
    p_h.font.name = FONT_MAIN
    p_h.font.size = Pt(44)
    p_h.font.bold = True
    p_h.font.color.rgb = INK

    p_sub = tf_h.add_paragraph()
    p_sub.text = "从向量切分入库出发，守住每一条“但是……除外”"
    p_sub.font.name = FONT_MAIN
    p_sub.font.size = Pt(21)
    p_sub.font.color.rgb = BLUE
    p_sub.space_before = Pt(14)

    # Bottom 3 clean showcase pillars
    pillars = [
        ("01  基础与痛点", "为什么必须切分向量？\n合同场景为何会答反？"),
        ("02  算法与成效", "入库贴附签 + 压缩上锁\n真实 GPU 实测收益"),
        ("03  反思与思考", "诚实面对一次翻车边界\n迈向高可靠通用底座"),
    ]
    for i, (k, v) in enumerate(pillars):
        x = 0.9 + i * 3.95
        _add_card(s1, x, 4.75, 3.65, 1.55, fill_rgb=SURFACE, border_rgb=BORDER)
        _add_card_text(s1, x + 0.25, 4.95, 3.2, 1.2, k, [v], title_rgb=BLUE, title_size=15, body_size=13.5, bullet=False, space_after=6)

    # ==================================================================
    # Slide 2: Why Chunking & Vector Ingestion? (Zero NLP Barrier)
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, CANVAS)
    _add_header(s2, "01 · 为什么需要切分向量", "AI 读长文档，为什么不能整本直接塞进去？", 2)

    # Left column: 2 everyday-analogy reason cards
    _add_card(s2, 0.65, 1.78, 5.75, 2.30, fill_rgb=SURFACE, border_rgb=BORDER)
    _add_pill(s2, 0.92, 2.02, 2.15, 0.36, "原因一 · 信息被稀释", fill_rgb=TINT_CORAL, text_rgb=CORAL, font_size=11)
    _add_card_text(
        s2, 0.92, 2.50, 5.20, 1.45,
        "整本打包 = 把一桌菜塞进同一个榨汁机",
        ["检索时要把文字变成固定长度的“数字坐标”（向量）。", "整本合同揉成一个坐标，查具体一条时什么味都不突出。"],
        title_rgb=INK, title_size=16, body_size=13.8, space_after=8,
    )

    _add_card(s2, 0.65, 4.35, 5.75, 2.30, fill_rgb=SURFACE, border_rgb=BORDER)
    _add_pill(s2, 0.92, 4.58, 2.15, 0.36, "原因二 · 算力与遗忘", fill_rgb=TINT_AMBER, text_rgb=AMBER, font_size=11)
    _add_card_text(
        s2, 0.92, 5.06, 5.20, 1.45,
        "文本太长 = AI 读得慢，还容易「忘掉中间」",
        ["大模型读长文，字数翻倍计算量成倍飙升。", "篇幅一长容易只记住开头结尾，漏掉夹在中间的关键条款。"],
        title_rgb=INK, title_size=16, body_size=13.8, space_after=8,
    )

    # Right column: Visual 3-step Library Card flow
    _add_card(s2, 6.75, 1.78, 5.93, 4.87, fill_rgb=TINT_SKY2, border_rgb=BORDER)
    tb2 = s2.shapes.add_textbox(Inches(7.05), Inches(2.00), Inches(5.3), Inches(0.45))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = "所以业界怎么做？—— 图书“索引卡片”三步法"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(16.5)
    p2.font.bold = True
    p2.font.color.rgb = BLUE

    flow_steps = [
        ("① 切分成卡", "把厚合同拆成一张张主题单一的小卡片", SURFACE, BLUE),
        ("② 贴上坐标", "把每张卡的意思变成数字坐标（向量）存进柜子", SURFACE, SKY),
        ("③ 按图索骥", "用户提问时，秒级捞出最相关的几张卡片给 AI 看", TINT_MINT, TEAL),
    ]
    for idx, (st, desc, bgc, col) in enumerate(flow_steps):
        y = 2.65 + idx * 1.32
        _add_card(s2, 7.05, y, 5.33, 0.96, fill_rgb=bgc, border_rgb=BORDER, radius=0.14)
        _add_pill(s2, 7.22, y + 0.25, 1.45, 0.44, st, fill_rgb=TINT_SKY if idx < 2 else TINT_MINT, text_rgb=col, font_size=12)
        tbd = s2.shapes.add_textbox(Inches(8.80), Inches(y + 0.16), Inches(3.42), Inches(0.68))
        tfd = tbd.text_frame
        tfd.word_wrap = True
        pd = tfd.paragraphs[0]
        pd.text = desc
        pd.font.name = FONT_MAIN
        pd.font.size = Pt(13.5)
        pd.font.color.rgb = INK
        if idx < 2:
            arr = s2.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(9.55), Inches(y + 1.00), Inches(0.32), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = SKY
            arr.line.fill.background()

    # ==================================================================
    # Slide 3: What Breaks in Legal Contracts? (Concrete Example)
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, CANVAS)
    _add_header(s3, "02 · 当前场景的切分痛点", "法律合同最怕什么？—— 传统切法劈开了「主句」与「但是」", 3)

    # Top realistic contract card
    _add_card(s3, 0.65, 1.72, 12.03, 1.72, fill_rgb=SURFACE, border_rgb=BLUE, border_pt=1.3)
    _add_pill(s3, 0.92, 1.92, 2.30, 0.34, "真实合同 · 第四条 提前解约", fill_rgb=TINT_SKY, text_rgb=BLUE, font_size=11)

    t_c1 = s3.shapes.add_textbox(Inches(0.92), Inches(2.38), Inches(11.4), Inches(0.95))
    tf_c1 = t_c1.text_frame
    tf_c1.word_wrap = True
    pc1 = tf_c1.paragraphs[0]
    pc1.text = "主条款：任何一方提前 60 天书面通知，均可无故解除本协议。"
    pc1.font.name = FONT_MAIN
    pc1.font.size = Pt(15.5)
    pc1.font.color.rgb = INK

    pc2 = tf_c1.add_paragraph()
    pc2.text = "反转但书：但是，在协议生效后的前 12 个月锁定期内，任何一方均【不得】行使解约权。"
    pc2.font.name = FONT_MAIN
    pc2.font.size = Pt(15.5)
    pc2.font.bold = True
    pc2.font.color.rgb = CORAL
    pc2.space_before = Pt(8)

    # Bottom 3 clean cards showing failure chain
    fail_cards = [
        ("坑一 · 按字数硬剪", "字数一满就下刀，刚好把主条款和“但是”剪进两张互不相识的卡片。", TINT_AMBER, BORDER_AMBER, AMBER),
        ("坑二 · 普通语义滑窗", "前后三句混在一起算向量，像两道菜汤汁混进一碗，新条款开头被上一条“串味”。", TINT_SKY2, BORDER, BLUE),
        ("结果 · 静默断章取义", "用户问“第 6 个月能否解约”，AI 只看到主句，自信答“可以！”——结论彻底反了。", TINT_CORAL, BORDER_CORAL, CORAL),
    ]
    for i, (ftitle, fbody, bgc, bdr, col) in enumerate(fail_cards):
        x = 0.65 + i * 4.10
        _add_card(s3, x, 3.82, 3.82, 2.80, fill_rgb=bgc, border_rgb=bdr)
        _add_card_text(s3, x + 0.25, 4.12, 3.32, 2.30, ftitle, [fbody], title_rgb=col, title_size=17, body_size=14.5, bullet=False, space_after=14)
        if i < 2:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.87), Inches(5.04), Inches(0.18), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    # ==================================================================
    # Slide 4: Our Big Idea in One Picture
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, CANVAS)
    _add_header(s4, "03 · 核心思路总览", "ScopeRF-RAG：入库贴「关系附签」，压缩顺着「钢丝」打包", 4)

    stages = [
        ("第一步 · 入库切分", "不串味、不劈散", "遇到新条款标题果断切开；\n遇到“但是/除外”涂胶水粘牢。", SURFACE, BLUE),
        ("核心桥梁 · 关系附签", "存下两根隐形钢丝", "① 谁是我的标题老大\n② 哪句但书限制着我", TINT_SKY, BLUE),
        ("第二步 · 问答瘦身", "删废话、锁核心", "帮 AI 省掉 55% 无关文字；\n只要选中主句，必打包带走但书。", TINT_MINT, TEAL),
    ]
    for i, (st, sub, desc, bgc, col) in enumerate(stages):
        x = 0.65 + i * 4.15
        _add_card(s4, x, 1.88, 3.72, 3.70, fill_rgb=bgc, border_rgb=col, border_pt=1.3)
        _add_pill(s4, x + 0.25, 2.15, 2.15, 0.38, st, fill_rgb=TINT_SKY2 if i != 2 else SURFACE, text_rgb=col, font_size=11.5)
        _add_card_text(s4, x + 0.25, 2.75, 3.22, 2.55, sub, [desc], title_rgb=INK, title_size=18.5, body_size=14.5, bullet=False, space_after=12)
        if i < 2:
            arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.80), Inches(3.55), Inches(0.28), Inches(0.42))
            arr.fill.solid()
            arr.fill.fore_color.rgb = BLUE
            arr.line.fill.background()

    # Bottom takeaway strip
    _add_pill(
        s4, 0.65, 5.95, 12.03, 0.72,
        "核心理念：过去“入库切分”和“问答压缩”各干各的；我们用一张「作用域关系网」把两头打通。",
        fill_rgb=TINT_SKY2, text_rgb=INK, font_size=14.5, bold=True,
    )

    # ==================================================================
    # Slide 5: Algorithm 1 — AMRF Formula & CS Mechanisms
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, CANVAS)
    _add_header(s5, "04 · 核心算法一 · AMRF 切分", "算法一：用「边界能量公式 + 鲁棒红线」精准切分，复杂度降至 O(N)", 5)

    # Left Card: Clean LaTeX Formula + Decision Rule
    _add_card(s5, 0.65, 1.72, 6.28, 4.98, fill_rgb=SURFACE, border_rgb=BORDER)
    _add_pill(s5, 0.90, 1.94, 2.55, 0.34, "核心公式 · 边界打分与阈值", fill_rgb=TINT_SKY, text_rgb=BLUE, font_size=11)
    s5.shapes.add_picture(str(f_amrf), Inches(0.82), Inches(2.40), width=Inches(5.94))

    _add_card(s5, 0.90, 4.94, 5.78, 1.54, fill_rgb=TINT_SKY2, border_rgb=BORDER)
    _add_card_text(
        s5, 1.12, 5.05, 5.36, 1.35,
        "代入合同真实数值（假设整篇红线 τ = 0.42）",
        [
            "新条款（4.1→4.2 标题）：0.48 + 0.41 = 0.89 > 0.42 → 切开",
            "但书（主句→12月禁止）：0.36 − 0.47 = −0.11 < 0.42 → 粘牢并写 ScopeEdge"
        ],
        title_rgb=BLUE, title_size=13.2, body_size=11.8, space_after=6,
    )

    # Right 3 CS-Friendly Mechanism Cards (Single-line crisp headings + explicit NLP objects)
    r_items = [
        ("1. 非重叠定向窗口（对象：相邻 1 句 / 3 句）",
         "左向量只聚前 1 句/3 句，右向量只聚后 1 句/3 句——离中心 1 句和 3 句都考虑到；遇章节标题硬截断，消除跨条串味。", BLUE),
        ("2. 结构偏置 + MAD 红线（对象：标题/但书/清单）",
         "识别 Section/第X条 标题行加分（S_onset=1.0），识别“但是/除外”但书句扣分（S_bind=1.35）；MAD 抗极值，同质清单不乱切。", TEAL),
        ("3. 延迟池化 Late-Pooling（对象：单句向量 e_j）",
         "每句话只过一次模型得 768 维向量 e_j，窗口向量按距离衰减（1.0 / 0.65 / 0.42）内存累加，复杂度 O(N) 提速 4.76×。", SKY),
    ]
    for i, (rt, rb, col) in enumerate(r_items):
        y = 1.72 + i * 1.72
        _add_card(s5, 7.15, y, 5.53, 1.54, fill_rgb=SURFACE, border_rgb=BORDER)
        _add_card_text(s5, 7.38, y + 0.18, 5.10, 1.24, rt, [rb], title_rgb=col, title_size=13.8, body_size=12.2, bullet=False, space_after=6)

    # ==================================================================
    # Slide 6: Algorithm 2 — ScopeRF-MIC Formula & Submodular Closure
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, CANVAS)
    _add_header(s6, "05 · 核心算法二 · ScopeRF 压缩", "算法二：条件互信息量化“解惑度” + 作用域闭合背包贪心", 6)

    # Left Card: Clean LaTeX Formula + Concrete Numerical Example
    _add_card(s6, 0.65, 1.72, 6.28, 4.98, fill_rgb=SURFACE, border_rgb=BORDER)
    _add_pill(s6, 0.90, 1.94, 2.75, 0.34, "核心公式 · 互信息与闭合约束", fill_rgb=TINT_SKY, text_rgb=BLUE, font_size=11)
    s6.shapes.add_picture(str(f_scoperf), Inches(0.82), Inches(2.38), width=Inches(5.94))

    _add_card(s6, 0.90, 4.96, 5.78, 1.52, fill_rgb=TINT_MINT, border_rgb=BORDER_MINT)
    _add_card_text(
        s6, 1.12, 5.07, 5.36, 1.32,
        "代入小模型实测数值（Qwen2.5-0.5B 算熵差）",
        [
            "无关生僻句：绝对熵 6.1 bits，但解惑量仅 0.05 bits → 剔除",
            "“12月内禁止”但书：单算 0.61 bits，拼上父标题升至 1.39 bits → 保留"
        ],
        title_rgb=TEAL, title_size=13.2, body_size=11.8, space_after=6,
    )

    # Right 3 CS-Friendly Mechanism Cards (Single-line crisp headings + explicit NLP objects)
    s6_items = [
        ("1. 父锚点联合算分（对象：父标题 + 候选句）",
         "把无主短句（“12个月内不得解约”）和父标题（“第四条 提前解约”）拼在一起算 I_RF，补全主语，防短但书被误杀。", BLUE),
        ("2. 图闭包背包贪心（对象：词集合 + 原子束）",
         "每轮挑 Utility 最高句，用词交并比 Jaccard 给重复句扣分；选中主句即沿 ScopeEdge 把 {标题,主句,但书} 整束扣预算 B（2000→900字）。", TEAL),
        ("3. 抽象打分接口（对象：每句保留概率 p∈[0,1]）",
         "将 I_RF 替换为 ICLR 2025 剪枝器 Provence 给每句话打的保留概率，零训练套用原子束背包，仅多花 +1.9 ms。", SKY),
    ]
    for i, (rt, rb, col) in enumerate(s6_items):
        y = 1.72 + i * 1.72
        _add_card(s6, 7.15, y, 5.53, 1.54, fill_rgb=SURFACE, border_rgb=BORDER)
        _add_card_text(s6, 7.38, y + 0.18, 5.10, 1.24, rt, [rb], title_rgb=col, title_size=13.8, body_size=12.2, bullet=False, space_after=6)

    # ==================================================================
    # Slide 7: Results 1 — Chunking Speed & LegalBench-RAG Proviso Boost
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, CANVAS)
    _add_header(s7, "06 · 实测成效（一）", "真实合同实测：入库快 4.76 倍、串味归零、但书留存直接翻倍", 7)

    # Top 4 hero KPI cards (clean, scannable)
    kpis = [
        ("4.76×", "入库切分提速", "2.47s vs 11.75s", BLUE, TINT_SKY2),
        ("0.0%", "跨条款串味率", "告别边界污染", TEAL, TINT_MINT),
        ("2.0×", "但书留存翻倍", "40.0% → 80.0%", TEAL, TINT_MINT),
        ("4.0×", "不断章取义率", "7.1% → 28.6%", BLUE, TINT_SKY2),
    ]
    for i, (num, label, sub, col, bgc) in enumerate(kpis):
        x = 0.65 + i * 3.08
        _add_card(s7, x, 1.62, 2.80, 1.26, fill_rgb=bgc, border_rgb=BORDER)
        tbk = s7.shapes.add_textbox(Inches(x + 0.16), Inches(1.68), Inches(2.48), Inches(1.12))
        tfk = tbk.text_frame
        tfk.word_wrap = True
        p_n = tfk.paragraphs[0]
        p_n.text = num
        p_n.font.name = "Consolas"
        p_n.font.size = Pt(28)
        p_n.font.bold = True
        p_n.font.color.rgb = col
        p_l = tfk.add_paragraph()
        p_l.text = f"{label}  ·  {sub}"
        p_l.font.name = FONT_MAIN
        p_l.font.size = Pt(11)
        p_l.font.color.rgb = INK2
        p_l.space_before = Pt(2)

    s7.shapes.add_picture(str(fig1), Inches(0.65), Inches(3.05), width=Inches(12.03))

    # ==================================================================
    # Slide 8: Results 2 — End-to-End Accuracy, Speedup & Real Rescue Case
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, CANVAS)
    _add_header(s8, "07 · 实测成效（二）", "端到端问答：删去近 6 成文字后更准、更快，成功拦下真实误判", 8)

    s8.shapes.add_picture(str(fig2), Inches(0.60), Inches(1.78), width=Inches(6.85))

    # Right: Real rescued case card (easy to understand!)
    _add_card(s8, 7.68, 1.78, 5.00, 4.90, fill_rgb=SURFACE, border_rgb=BORDER)
    _add_pill(s8, 7.95, 2.02, 3.15, 0.36, "真实合同抢救案例 · 保密协议", fill_rgb=TINT_MINT, text_rgb=TEAL, font_size=11)

    _add_card_text(
        s8, 7.95, 2.52, 4.48, 1.05,
        "问题：能否把保密信息共享给第三方顾问？",
        ["真实合同规定：必须严格保密，禁止对外共享。"],
        title_rgb=INK, title_size=14.5, body_size=13.2, bullet=False, space_after=6,
    )

    _add_card(s8, 7.95, 3.65, 4.46, 1.25, fill_rgb=TINT_CORAL, border_rgb=BORDER_CORAL)
    _add_card_text(
        s8, 8.15, 3.78, 4.10, 1.02,
        "传统孤立压缩 · 误删限定语",
        ["大模型看完残缺文本，答成「允许共享」！"],
        title_rgb=CORAL, title_size=13.8, body_size=13, bullet=False, space_after=4,
    )

    _add_card(s8, 7.95, 5.10, 4.46, 1.32, fill_rgb=TINT_MINT, border_rgb=BORDER_MINT)
    _add_card_text(
        s8, 8.15, 5.22, 4.10, 1.08,
        "ScopeRF-RAG · 原子锁住限定范围",
        ["大模型准确判为「禁止共享」，同时耗时减少 41%（提速 1.69×）。"],
        title_rgb=TEAL, title_size=13.8, body_size=13, bullet=False, space_after=4,
    )

    # ==================================================================
    # Slide 9: Reflections & Future Thinking (Honest & Inspiring)
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, CANVAS)
    _add_header(s9, "08 · 反思与未来思考", "反思一次真实的「反效果」，以及这套思路还能走多远？", 9)

    # Left Card: Honest Reflection
    _add_card(s9, 0.65, 1.78, 5.82, 4.88, fill_rgb=TINT_CORAL, border_rgb=BORDER_CORAL)
    _add_pill(s9, 0.92, 2.04, 2.45, 0.38, "反思 · 我们踩到的真实边界", fill_rgb=SURFACE, text_rgb=CORAL, font_size=11.5)
    _add_card_text(
        s9, 0.92, 2.62, 5.28, 3.80,
        "保护机制如果“无脑加分”，反而会被噪音利用",
        [
            "实测发现：在混入大量无关条款的强干扰测试中，外挂模式给“但书”加了固定奖励分，反而把干扰段里的“但是”抬高了（答反率升至 17.9%）。",
            "核心教训：任何规则保护都要绑定「相关性门槛」——只锁住真正相关条款里的但书，不能见“但是”就给高分。"
        ],
        title_rgb=CORAL, title_size=16.5, body_size=14.2, space_after=14,
    )

    # Right Card: Broader Thinking
    _add_card(s9, 6.82, 1.78, 5.86, 4.88, fill_rgb=TINT_SKY2, border_rgb=BORDER)
    _add_pill(s9, 7.10, 2.04, 2.45, 0.38, "思考 · 下一步的演进方向", fill_rgb=SURFACE, text_rgb=BLUE, font_size=11.5)
    _add_card_text(
        s9, 7.10, 2.62, 5.30, 3.80,
        "从法律合同出发，走向通用的高可靠知识库",
        [
            "算法演进：把固定加分升级为“置信度动态门控”，在抗噪音和保但书之间取得平衡。",
            "跨界延伸：医疗指南（孕妇/过敏禁忌）、金融风控、运维手册，本质都是「主干规则 + 例外条件」，这套框架可直接复用。",
            "一点感悟：AI 落地严肃行业，拼的不只是模型多大，更是知识入库时有没有守住逻辑边界。"
        ],
        title_rgb=BLUE, title_size=16.5, body_size=14.2, space_after=12,
    )

    PPT_OUT_WIN.parent.mkdir(parents=True, exist_ok=True)
    try:
        prs.save(str(PPT_OUT_WIN))
        print(f"Saved Gemini showcase PPTX to: {PPT_OUT_WIN}")
    except PermissionError:
        alt = PPT_OUT_WIN.with_name(PPT_OUT_WIN.stem + "_更新版.pptx")
        prs.save(str(alt))
        print(f"Target PPTX is open in PowerPoint; saved updated deck to: {alt}")


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    fig1, fig2 = make_showcase_charts(data)
    f_amrf, f_scoperf = make_formula_cards()
    build_showcase_ppt(data, fig1, fig2, f_amrf, f_scoperf)


if __name__ == "__main__":
    main()
