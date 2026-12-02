"""Generate publication-quality charts and a mechanism-first 8-slide PPTX for ScopeRF-RAG."""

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

# Configure Chinese-compatible font on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RESULTS_JSON = Path(r"\\wsl.localhost\Ubuntu-24.04\home\alibaba\projects\ScopeRF-RAG\outputs\week2_week3_gpu_rtx5080_results.json")
FIG_DIR = Path(r"d:\workspace\RAG-NLP\deliverables\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
PPT_OUT_WIN = Path(r"d:\workspace\RAG-NLP\deliverables\ScopeRF-RAG_核心问题与算法机制.pptx")
PPT_OUT_WSL = Path(r"\\wsl.localhost\Ubuntu-24.04\home\alibaba\projects\ScopeRF-RAG\deliverables\ScopeRF-RAG_核心问题与算法机制.pptx")
PPT_OUT_WSL.parent.mkdir(parents=True, exist_ok=True)


def make_charts(data: dict) -> tuple[Path, Path]:
    # --- Chart 1: Real LegalBench-RAG GPU Compression @ r=0.45 ---
    rows = {r["name"]: r["metrics"] for r in data["stage_b_legalbench_compression_r045"]}
    methods = [
        ("IsolatedMI\n(Qwen0.5B)", "IsolatedMI-Qwen0.5B(r=0.45)", "#94A3B8"),
        ("ScopeRF-MIC\n(Qwen0.5B)", "ScopeRF-MIC-Qwen0.5B(r=0.45)", "#0F766E"),
        ("Provence\n(ICLR 2025)", "Provence-ICLR25(r=0.45)", "#F59E0B"),
        ("Provence +\nScopeRF", "Provence+ScopeRF(r=0.45)", "#1D4ED8"),
    ]
    metric_keys = [
        ("Evidence_Retention", "证据留存\nEvidRet"),
        ("SCR_Parent_Closure", "父条款闭合\nSCR"),
        ("ESR_Proviso_Survival", "但书留存\nESR"),
        ("Scope_Safe_Rate", "作用域安全\nScope-Safe"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=220)
    x = np.arange(len(metric_keys))
    width = 0.19
    for idx, (label, key, color) in enumerate(methods):
        vals = [rows[key][mk] * 100.0 for mk, _ in metric_keys]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width=width, label=label, color=color, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([ml for _, ml in metric_keys], fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_ylabel("留存/达标率 (%)", fontsize=10, fontweight="bold", color="#334155")
    ax.set_ylim(0, 96)
    ax.set_title("真实 LegalBench-RAG GPU 压缩对比（保留预算 r=45%，RTX 5080）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8)
    fig.tight_layout()
    fig1 = FIG_DIR / "fig1_legalbench_gpu_compression.png"
    fig.savefig(fig1, bbox_inches="tight")
    plt.close(fig)

    # --- Chart 2: Left = Chunking Integrity & Latency | Right = ContractNLI Qwen3-4B PFR & Accuracy ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=220)

    ch_rows = {r["name"]: r["metrics"] for r in data["stage_a_legalbench_chunking"]}
    ch_names = ["FixedChar\n(360)", "SymSemantic\n(buf=1,p=80)", "AMRF (LP)\n(Ours)"]
    ch_keys = ["FixedChar(360)", "SymSemantic(buf=1,p=80)", "AMRF(LP,aniso=True,ms=True)"]
    integ = [ch_rows[k]["Span_Integrity_Rate"] * 100.0 for k in ch_keys]
    f1s = [ch_rows[k]["Boundary_F1"] * 100.0 for k in ch_keys]
    x1 = np.arange(len(ch_names))
    b1 = ax1.bar(x1 - 0.18, integ, width=0.34, color="#1D4ED8", label="跨度完整率 (%)")
    b2 = ax1.bar(x1 + 0.18, f1s, width=0.34, color="#0F766E", label="边界严格 F1 (%)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ch_names, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, 95)
    ax1.set_title("Stage A：BGE-base 切分质量（AMRF 耗时 2.47s vs 11.75s）", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    pfr_rows = {r["name"]: r for r in data["stage_c_contractnli_pfr_audit"]}
    p_items = [
        ("NoComp\n(142ms)", "NoCompression"),
        ("AbsEnt\n(88ms)", "AbsEntropy-Qwen0.5B(r=0.45)"),
        ("IsoMI\n(86ms)", "IsolatedMI-Qwen0.5B(r=0.45)"),
        ("ScopeRF\n(85ms)", "ScopeRF-MIC-Qwen0.5B(r=0.45)"),
        ("Provence\n(84ms)", "Provence-ICLR25(r=0.45)"),
    ]
    accs = [pfr_rows[k]["NLI_Accuracy"] * 100.0 for _, k in p_items]
    pfrs = [pfr_rows[k]["Polarity_Flip_Rate"] * 100.0 for _, k in p_items]
    x2 = np.arange(len(p_items))
    b3 = ax2.bar(x2 - 0.18, accs, width=0.34, color="#2563EB", label="Qwen3-4B 准确率 (%) ↑")
    b4 = ax2.bar(x2 + 0.18, pfrs, width=0.34, color="#DC2626", label="极性反转率 PFR (%) ↓")
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for n, _ in p_items], fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 82)
    ax2.set_title("Stage C：ContractNLI 端到端 Qwen3-4B 精度与 PFR 审计", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    fig2 = FIG_DIR / "fig2_chunking_and_pfr.png"
    fig.savefig(fig2, bbox_inches="tight")
    plt.close(fig)
    return fig1, fig2


# --- Slide styling helpers (Clean academic studio palette) ---
NAVY = RGBColor(15, 23, 42)       # #0F172A
BLUE = RGBColor(29, 78, 216)      # #1D4ED8
TEAL = RGBColor(15, 118, 110)     # #0F766E
RED = RGBColor(185, 28, 28)       # #B91C1C
AMBER = RGBColor(180, 83, 9)      # #B45309
SLATE = RGBColor(51, 65, 85)      # #334155
MUTED = RGBColor(100, 116, 139)   # #64748B
BG_LIGHT = RGBColor(248, 250, 252) # #F8FAFC
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(226, 232, 240)
SOFT_BLUE = RGBColor(239, 246, 255)
SOFT_RED = RGBColor(254, 242, 242)
SOFT_TEAL = RGBColor(240, 253, 250)
FONT_MAIN = "Microsoft YaHei"


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, tag: str, title: str, page_num: int) -> None:
    # Top thin accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Category pill
    tb_tag = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(4.5), Inches(0.32))
    p = tb_tag.text_frame.paragraphs[0]
    p.text = tag.upper()
    p.font.name = FONT_MAIN
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = BLUE

    # Takeaway claim title
    tb_title = slide.shapes.add_textbox(Inches(0.6), Inches(0.56), Inches(11.6), Inches(0.65))
    p2 = tb_title.text_frame.paragraphs[0]
    p2.text = title
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.24), Inches(12.133), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.133), Inches(0.3))
    pf = ft.text_frame.paragraphs[0]
    pf.text = f"ScopeRF-RAG · Mechanism & Algorithm Presentation"
    pf.font.name = FONT_MAIN
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(12.0), Inches(7.05), Inches(0.75), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / 8"
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(9.5)
    pp.font.bold = True
    pp.font.color.rgb = MUTED


def _add_card(slide, left, top, width, height, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.color.rgb = border_rgb
    shape.line.width = Pt(1.0)
    if accent_rgb is not None:
        acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.12), Inches(0.07), Inches(height - 0.24))
        acc.fill.solid()
        acc.fill.fore_color.rgb = accent_rgb
        acc.line.fill.background()
    return shape


def _add_bullets(slide, left, top, width, height, title: str, bullets: list[str], title_color=NAVY, font_size=13.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(15.5)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(6)
    return tb


def build_ppt(data: dict, fig1: Path, fig2: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # Slide 1: Cover (Mechanism-First, Crisp)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = BLUE
    stripe.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(11.4), Inches(1.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "ScopeRF-RAG"
    p.font.name = FONT_MAIN
    p.font.size = Pt(52)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)

    p2 = tf.add_paragraph()
    p2.text = "面向高约束法律合规 RAG 的作用域保真局部感受野切分与压缩机制"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(23)
    p2.font.bold = True
    p2.font.color.rgb = RGBColor(147, 197, 253)
    p2.space_before = Pt(12)

    tb_sub = s1.shapes.add_textbox(Inches(1.0), Inches(3.85), Inches(10.8), Inches(1.4))
    tfs = tb_sub.text_frame
    tfs.word_wrap = True
    ps = tfs.paragraphs[0]
    ps.text = "核心命题：如何用统一的“局部感受野作用域图”消除高压缩率下的静默作用域破坏（Silent Scope-Breaking）"
    ps.font.name = FONT_MAIN
    ps.font.size = Pt(16.5)
    ps.font.color.rgb = RGBColor(226, 232, 240)

    # 3 mechanism pills
    pill_specs = [
        ("切分机制", "AMRF 各向异性多尺度局部感受野"),
        ("压缩机制", "ScopeRF-MIC 双向作用域闭合"),
        ("实证硬件", "RTX 5080 16GB · LegalBench-RAG / ContractNLI"),
    ]
    for i, (k, v) in enumerate(pill_specs):
        x = 1.0 + i * 3.85
        box = _add_card(s1, x, 5.25, 3.6, 1.05, fill_rgb=RGBColor(30, 41, 59), border_rgb=RGBColor(51, 65, 85))
        tb_p = s1.shapes.add_textbox(Inches(x + 0.18), Inches(5.38), Inches(3.25), Inches(0.85))
        tfp = tb_p.text_frame
        tfp.word_wrap = True
        pk = tfp.paragraphs[0]
        pk.text = k
        pk.font.name = FONT_MAIN
        pk.font.size = Pt(11.5)
        pk.font.bold = True
        pk.font.color.rgb = RGBColor(96, 165, 250)
        pv = tfp.add_paragraph()
        pv.text = v
        pv.font.name = FONT_MAIN
        pv.font.size = Pt(13)
        pv.font.color.rgb = RGBColor(241, 245, 249)
        pv.space_before = Pt(4)

    # ==================================================================
    # Slide 2: Core Problem — Silent Scope-Breaking (Concrete Failure Case)
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, BG_LIGHT)
    _add_header(s2, "01 · CORE PROBLEM", "核心痛点：切分与压缩脱节引发“静默作用域破坏（Silent Scope-Breaking）”", 2)

    _add_card(s2, 0.6, 1.5, 5.85, 5.2, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=RED)
    _add_bullets(
        s2, 0.88, 1.72, 5.35, 4.8,
        "为什么 2024–2026 主流 RAG 机制在法律条款上失效？",
        [
            "切分侧反噬：对称滑窗语义切分（SymSemantic）涂抹条款边界，或将主干条款与但书（Provided, however / 但……除外）强行劈开。",
            "压缩侧失明：现有剪枝器（LLMLingua-2、IsolatedMI、Provence ICLR 2025）按单句相关性打分，丢失入库期条款层级与但书依赖。",
            "致命后果：保留“主权利/义务句”，却误删“父条款头”或“但书例外句”——回答流畅但法律真值极性完全反转！"
        ],
        title_color=RED,
        font_size=13.5,
    )

    # Concrete Failure Case Card on Right
    _add_card(s2, 6.75, 1.5, 5.98, 2.45, fill_rgb=SOFT_RED, border_rgb=RGBColor(254, 202, 202))
    _add_bullets(
        s2, 7.0, 1.65, 5.5, 2.2,
        "❌ 失败实例：无作用域闭合压缩（Section 4.1 提前解约）",
        [
            "用户问：生效后第 6 个月能否提前 60 天通知无故解约？",
            "被保留主句：Either Party may terminate ... 60 calendar days notice.",
            "被误删但书：Provided, however, NOT during 12-month Lock-in Period.",
            "下游 LLM 结论错误反转：允许解约（实际为绝对禁止！）"
        ],
        title_color=RED,
        font_size=12.5,
    )

    _add_card(s2, 6.75, 4.15, 5.98, 2.55, fill_rgb=SOFT_TEAL, border_rgb=RGBColor(153, 246, 228))
    _add_bullets(
        s2, 7.0, 4.32, 5.5, 2.2,
        "✅ 实测暴露的量化断层（LegalBench-RAG GPU 实测）",
        [
            "固定切分 FixedChar(360)：条款跨度完整率仅 11.9%，边界 F1 仅 5.8%。",
            "Provence (ICLR 2025) 单独压缩 55%：父条款闭合率 SCR 跌至 39.3%，但书留存率 ESR 跌至 40.0%，Scope-Safe 仅 7.1%。",
            "核心启示：切分与压缩必须共享显式的“作用域局部感受野”。"
        ],
        title_color=TEAL,
        font_size=12.5,
    )

    # ==================================================================
    # Slide 3: Unified Abstraction — Scope Receptive Field Graph
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, BG_LIGHT)
    _add_header(s3, "02 · KEY INSIGHT", "核心立意：以统一“作用域局部感受野图”打通切分与压缩两个孤岛", 3)

    # Three connected visual stages
    stage_cards = [
        ("阶段一 · 入库期切分\nAMRF-Chunker", BLUE, SOFT_BLUE,
         ["非对称左右感受野门控", "微/宏双尺度定向余弦对比", "O(N) Late-Pooling 单次编码", "无监督抽提 ScopeEdge 依赖边"]),
        ("统一桥梁 · 显式作用域图\nReceptiveFieldMetadata", TEAL, SOFT_TEAL,
         ["parent_of：上位条款头 → 正文", "proviso_of：主条款 ↔ 但书/例外", "随 Chunk 一起进入向量索引", "零额外训练，跨模型通用"]),
        ("阶段二 · 推理期压缩\nScopeRF-MIC / Plug-in", NAVY, CARD_BG,
         ["感受野联合条件互信息 I_RF(Q;u)", "原子双向闭合束 A_scope(u)", "子模冗余惩罚 + 约束词保护", "可直接包装 Provence (ICLR 25)"]),
    ]
    for i, (st_title, col, bg_c, items) in enumerate(stage_cards):
        x = 0.6 + i * 4.18
        _add_card(s3, x, 1.65, 3.78, 3.85, fill_rgb=bg_c, border_rgb=col)
        _add_bullets(s3, x + 0.2, 1.85, 3.4, 3.45, st_title, items, title_color=col, font_size=13.2)
        if i < 2:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.84), Inches(3.35), Inches(0.28), Inches(0.42))
            arr.fill.solid()
            arr.fill.fore_color.rgb = col
            arr.line.fill.background()

    # Bottom core distinction strip
    _add_card(s3, 0.6, 5.78, 12.13, 1.02, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=BLUE)
    tb3 = s3.shapes.add_textbox(Inches(0.85), Inches(5.9), Inches(11.7), Inches(0.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "与国际前沿的正交定位：Late Chunking 解决“切分→向量”，Provence (ICLR 2025) 解决“重排→剪枝”，而 ScopeRF-RAG 首次打通“切分期作用域结构 → 压缩期作用域闭合约束”，且可免训练直接叠加在 Provence 之上。"
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(13.5)
    p3.font.bold = True
    p3.font.color.rgb = NAVY

    # ==================================================================
    # Slide 4: Mechanism 1 — AMRF-Chunker
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, BG_LIGHT)
    _add_header(s4, "03 · ALGORITHM MECHANISM I", "算法一：各向异性多尺度局部感受野切分（AMRF-Chunker）", 4)

    _add_card(s4, 0.6, 1.5, 6.2, 5.2, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=BLUE)
    _add_bullets(
        s4, 0.88, 1.68, 5.7, 4.85,
        "四大核心算子（彻底替代对称滑窗 + 80% 死分位数）",
        [
            "1. 各向异性门控感受野：遇新条款起始（ARTICLE / Section / 第X条）硬切断左门控防跨界涂抹；遇但书/续接词强开左向绑定（S_bind = 1.35）。",
            "2. 双尺度非重叠对比：在边界 (i | i+1) 两侧分别计算微尺度 (r=1) 与宏尺度 (r=3) 定向散度，避免对称窗口共享句子造成的信号钝化。",
            "3. 鲁棒边界能量与 MAD 阈值：\n    E(i) = λ·D_fine(i) + (1-λ)·D_macro(i) + γ·S_onset(i+1) - η·S_bind(i,i+1)\n    τ = max(E_floor, median(E) + k · 1.4826 · MAD(E))",
            "4. O(N) Late-Pooling 单次编码：每个原子句仅编码 1 次，在向量空间按衰减权重 w = α^step 池化定向感受野，提速 4.76x！"
        ],
        title_color=BLUE,
        font_size=12.8,
    )

    # Visual contrast diagram on right
    _add_card(s4, 7.05, 1.5, 5.68, 2.45, fill_rgb=SOFT_RED, border_rgb=RGBColor(254, 202, 202))
    _add_bullets(
        s4, 7.28, 1.66, 5.25, 2.15,
        "传统对称滑窗 SymSemantic(buf=1) 的机制缺陷",
        [
            "窗口 W_i = [i-1, i, i+1] 与 W_{i+1} = [i, i+1, i+2] 共享 2 句，跨越新标题时左右互染（跨界污染 3.9%）。",
            "每个窗口拼接重编码：LegalBench-RAG 耗时 11.75s，且强制切在 80% 分位导致同构清单被乱切。"
        ],
        title_color=RED,
        font_size=12.5,
    )

    _add_card(s4, 7.05, 4.15, 5.68, 2.55, fill_rgb=SOFT_BLUE, border_rgb=RGBColor(191, 219, 254))
    _add_bullets(
        s4, 7.28, 4.32, 5.25, 2.25,
        "AMRF(LP) 输出的显式作用域图（供阶段二直接使用）",
        [
            "无监督提取 144 条真实法律但书依赖边（proviso_of）。",
            "BGE-base 实测：耗时 2.47s（快 4.76x），跨界污染 0.0%，条款跨度完整率 79.8%（FixedChar 仅 11.9%）。",
            "每个 Chunk 自带 section_path、parent_header 与 scope_edges。"
        ],
        title_color=BLUE,
        font_size=12.5,
    )

    # ==================================================================
    # Slide 5: Mechanism 2 — ScopeRF-MIC
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, BG_LIGHT)
    _add_header(s5, "04 · ALGORITHM MECHANISM II", "算法二：双向作用域闭合的条件互信息压缩（ScopeRF-MIC）", 5)

    _add_card(s5, 0.6, 1.5, 6.25, 5.2, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=TEAL)
    _add_bullets(
        s5, 0.88, 1.68, 5.75, 4.85,
        "从“孤立删句”升级为“作用域闭合子模优化”",
        [
            "1. 感受野联合条件互信息（破解单句主语缺失）：\n    I(Q; u) = H(Q) - H(Q | u)  （由 Qwen2.5-0.5B 计算真实 Token 熵差）\n    I_RF(Q; u) = (1-λ)·I(Q; u) + λ·I(Q; anchor(u) ∪ u)",
            "2. 双向原子闭包束 A_scope(u)（根治静默作用域破坏）：\n    • 选中主条款 u → 强制原子拉入父条款头 parent(u) + 绑定但书 proviso(u)\n    • 选中但书 v → 反向拉入其修饰的主条款 + 父条款头",
            "3. 预算内子模贪心去冗余：\n    Utility(u | S) = [Gain(u) - β·Jaccard(u, S)] / len(u)^0.15\n    保持原文篇章顺序重构输出，不打乱法律推理流。"
        ],
        title_color=TEAL,
        font_size=12.6,
    )

    _add_card(s5, 7.1, 1.5, 5.63, 2.5, fill_rgb=SOFT_TEAL, border_rgb=RGBColor(153, 246, 228))
    _add_bullets(
        s5, 7.35, 1.66, 5.2, 2.2,
        "核心优势：可作为 ICLR 2025 Provence 的免训练外挂层",
        [
            "将底层单句打分接口抽象为 SentencePrunerScorer。",
            "直接接入 naver/provence-reranker-debertav3-v1 输出的 Token 保留概率，套上 A_scope(u) 闭合解码，额外耗时仅 +1.9 ms！"
        ],
        title_color=TEAL,
        font_size=12.5,
    )

    _add_card(s5, 7.1, 4.2, 5.63, 2.5, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=AMBER)
    _add_bullets(
        s5, 7.35, 4.35, 5.2, 2.2,
        "信息论视角对比：为什么不用绝对熵 H(u)？",
        [
            "绝对熵只衡量“意外度”，会保留无关生僻法律术语（证据留存跌至 23.1%）。",
            "条件互信息 I(Q; u) 衡量“给定 u 后，问题 Q 消除了多少不确定性”，实测域内 MI 显著高于超纲问题 OOD（3.67 vs 1.09 bits）。"
        ],
        title_color=AMBER,
        font_size=12.5,
    )

    # ==================================================================
    # Slide 6: Main GPU Evidence 1 (Real LegalBench-RAG)
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, BG_LIGHT)
    _add_header(s6, "05 · GPU EXPERIMENTAL EVIDENCE I", "RTX 5080 实证：Provence+ScopeRF 将但书留存翻倍、作用域安全翻 4 倍", 6)

    s6.shapes.add_picture(str(fig1), Inches(0.55), Inches(1.48), width=Inches(7.75))

    _add_card(s6, 8.5, 1.52, 4.25, 5.15, fill_rgb=CARD_BG, border_rgb=BORDER, accent_rgb=BLUE)
    _add_bullets(
        s6, 8.75, 1.72, 3.8, 4.8,
        "真实 LegalBench-RAG 关键发现\n（r=45%，压缩 56% 文本）",
        [
            "正交叠加 ICLR 2025 Provence：\n  • EvidRet：35.1% → 42.3% (+7.2%)\n  • 父闭合 SCR：39.3% → 71.4% (+32.1%)\n  • 但书留存 ESR：40.0% → 80.0% (2.0x)\n  • Scope-Safe：7.1% → 28.6% (4.0x)",
            "独立 SLM 路线（Qwen2.5-0.5B）：\n  • 相对 IsolatedMI，SCR 从 21.4% → 71.4%，Scope-Safe 从 0.0% → 14.3%。",
            "双语法律沙盒（r=30%~60%）：\n  • Provence 单独压缩 Safe 仅 23.1%，叠加 ScopeRF 后全预算达 100.0%。",
            "单卡 16GB 极低显存：Stage B 峰值仅 2.11 GB。"
        ],
        title_color=BLUE,
        font_size=12.0,
    )

    # ==================================================================
    # Slide 7: Main GPU Evidence 2 (End-to-End Qwen3-4B PFR + Honest Boundary)
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, BG_LIGHT)
    _add_header(s7, "06 · GPU EXPERIMENTAL EVIDENCE II", "端到端 Qwen3-4B 审计：降噪提速 1.69x、降低极性反转，并定位算法边界", 7)

    s7.shapes.add_picture(str(fig2), Inches(0.55), Inches(1.42), width=Inches(12.2))

    # Bottom two crisp boxes: Rescued Case Study + Honest Boundary
    _add_card(s7, 0.55, 5.55, 6.0, 1.32, fill_rgb=SOFT_TEAL, border_rgb=RGBColor(153, 246, 228))
    _add_bullets(
        s7, 0.75, 5.63, 5.65, 1.18,
        "真实抢救案例（ContractNLI cnli_036 / cnli_037）",
        [
            "IsolatedMI 删去严格保密限定语，致 Qwen3-4B 将“禁止向第三方共享/复制”误判为允许（entailment）；ScopeRF-MIC 完整保留限定作用域，正确判定 contradiction。"
        ],
        title_color=TEAL,
        font_size=11.3,
    )

    _add_card(s7, 6.75, 5.55, 6.0, 1.32, fill_rgb=SOFT_RED, border_rgb=RGBColor(254, 202, 202))
    _add_bullets(
        s7, 6.95, 5.63, 5.65, 1.18,
        "诚实剖析负结果与算法边界（下一阶段核心优化点）",
        [
            "强干扰多文档 NLI 上 Provence+ScopeRF 的 PFR 升至 17.9%（vs Provence 7.1%）：固定加性偏置 (+0.18/+0.14) 过度抬升了干扰段但书分数，下一步改用“置信度门控乘性加权”。"
        ],
        title_color=RED,
        font_size=11.3,
    )

    # ==================================================================
    # Slide 8: Summary & Trajectory
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, NAVY)
    _add_header(s8, "07 · TAKEAWAYS & ROADMAP", "机制总结与 Phase 2 通用顶会论文演进方向", 8)
    # Adjust title color on dark slide
    for sh in s8.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                if p.font.size == Pt(24):
                    p.font.color.rgb = RGBColor(255, 255, 255)

    takeaways = [
        ("01 · 机制闭环成立", "统一“局部感受野作用域图”消除了入库切分与推理压缩之间的结构断层，AMRF(LP) 实现 0% 跨界污染与 4.76x 编码提速。"),
        ("02 · 正交增效显著", "ScopeRF 可免训练叠加在 ICLR 2025 Provence 之上，在真实 LegalBench-RAG 将但书留存 ESR 翻倍（40%→80%）、Scope-Safe 翻 4 倍。"),
        ("03 · Phase 2 演进抓手", "1) 将固定加性偏置升级为置信度门控闭包，消除强干扰 NLI 误拉；2) 泛化至临床指南（MIRAGE）与金融财报（FinanceBench），冲刺 ACL / EMNLP / SIGIR。"),
    ]
    for i, (t, body) in enumerate(takeaways):
        y = 1.65 + i * 1.62
        _add_card(s8, 0.85, y, 11.6, 1.38, fill_rgb=RGBColor(30, 41, 59), border_rgb=RGBColor(71, 85, 105), accent_rgb=BLUE if i < 2 else TEAL)
        tb8 = s8.shapes.add_textbox(Inches(1.15), Inches(y + 0.16), Inches(11.1), Inches(1.08))
        tf8 = tb8.text_frame
        tf8.word_wrap = True
        p_t = tf8.paragraphs[0]
        p_t.text = t
        p_t.font.name = FONT_MAIN
        p_t.font.size = Pt(16)
        p_t.font.bold = True
        p_t.font.color.rgb = RGBColor(147, 197, 253) if i < 2 else RGBColor(94, 234, 212)
        p_b = tf8.add_paragraph()
        p_b.text = body
        p_b.font.name = FONT_MAIN
        p_b.font.size = Pt(14)
        p_b.font.color.rgb = RGBColor(226, 232, 240)
        p_b.space_before = Pt(6)

    PPT_OUT_WIN.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPT_OUT_WIN))
    prs.save(str(PPT_OUT_WSL))
    print(f"Saved PPTX to:\n  {PPT_OUT_WIN}\n  {PPT_OUT_WSL}")


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    fig1, fig2 = make_charts(data)
    build_ppt(data, fig1, fig2)


if __name__ == "__main__":
    main()
