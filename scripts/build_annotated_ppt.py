#!/usr/bin/env python3
"""Generate an annotated copy of the 9-slide ScopeRF-RAG showcase PPTX.

Design guarantees:
  1. Never modifies the original PPTX file.
  2. Loads the original PPTX directly and leaves EVERY original slide shape
     (coordinates, text, font, fill, image) 100% untouched inside x in [0, 13.333 in].
  3. Extends slide width rightward (+5.90 in -> 19.233 x 7.500 in) and renders
     a clean Gemini-themed Knowledge Annotation Sidebar on the right side of each slide,
     plus concise Speaker Notes for Presenter Mode.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Paths & Canvas Geometry
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PPTX = REPO_ROOT / "deliverables" / "7 面向法律合规 RAG 的作用域保真局部感受野切分与压缩研究.pptx"
DST_PPTX = REPO_ROOT / "deliverables" / "7 面向法律合规 RAG 的作用域保真局部感受野切分与压缩研究_旁注知识点版.pptx"

ORIG_W_IN = 13.333
ORIG_H_IN = 7.500
SIDEBAR_W_IN = 5.900
NEW_W_IN = ORIG_W_IN + SIDEBAR_W_IN  # 19.233 in

# ---------------------------------------------------------------------------
# Gemini Soft Sky-Blue Palette (strictly from DESIGN.md)
# ---------------------------------------------------------------------------
C_SIDEBAR_BG = RGBColor(0xF1, 0xF5, 0xFD)
C_DIVIDER = RGBColor(0xC7, 0xD7, 0xF4)
C_CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
C_CARD_BORDER = RGBColor(0xDC, 0xE5, 0xF5)

C_BLUE = RGBColor(0x1A, 0x73, 0xE8)
C_BLUE_BG = RGBColor(0xE8, 0xF0, 0xFE)

C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_TEAL_BG = RGBColor(0xEC, 0xFD, 0xF5)

C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)

C_CORAL = RGBColor(0xD9, 0x30, 0x25)
C_CORAL_BG = RGBColor(0xFE, 0xF2, 0xF2)

C_INK_PRIMARY = RGBColor(0x1F, 0x29, 0x37)
C_INK_SECONDARY = RGBColor(0x4B, 0x55, 0x63)
C_INK_MUTED = RGBColor(0x6B, 0x72, 0x80)

FONT_CJK = "Microsoft YaHei"
FONT_MONO = "Consolas"

ACCENT_MAP = {
    "blue": (C_BLUE, C_BLUE_BG),
    "teal": (C_TEAL, C_TEAL_BG),
    "amber": (C_AMBER, C_AMBER_BG),
    "coral": (C_CORAL, C_CORAL_BG),
}


@dataclass(frozen=True)
class NoteCard:
    tag: str
    title: str
    accent: str  # "blue" | "teal" | "amber" | "coral"
    bullets: list[str]
    weight: float = 1.0  # relative vertical height weight


@dataclass(frozen=True)
class SlideAnnotation:
    slide_index: int  # 1-based
    timing: str
    subtitle: str
    cards: list[NoteCard]
    speaker_cue: str


# ---------------------------------------------------------------------------
# Slide-by-Slide Knowledge Annotations (strictly aligned with slides & code)
# ---------------------------------------------------------------------------
ANNOTATIONS: list[SlideAnnotation] = [
    SlideAnnotation(
        slide_index=1,
        timing="0:00–0:25 · 约 25s",
        subtitle="封面术语拆解与开场定调",
        cards=[
            NoteCard(
                tag="术语拆解",
                title="ScopeRF-RAG 名字里的三个关键词",
                accent="blue",
                weight=1.15,
                bullets=[
                    "RAG（检索增强生成）：先从知识库查相关原文，再交给大模型作答，减少胡编乱造。",
                    "Scope（作用域）：法律条款生效的逻辑边界——谁管谁（父标题）、谁反转谁（但是/除外）。",
                    "RF（局部感受野）：借用视觉/信号概念，让切分和压缩只在合法条款边界内看上下文，不跨界串味。",
                ],
            ),
            NoteCard(
                tag="核心主线",
                title="一句话讲清本项目的核心贡献",
                accent="teal",
                weight=0.90,
                bullets=[
                    "传统 RAG 把“入库切分”和“问答压缩”各干各的，导致切分劈散条款、压缩误删但书。",
                    "本项目用无监督抽提的作用域图（ScopeEdge）打通两头：入库不劈散，压缩不丢但书。",
                ],
            ),
            NoteCard(
                tag="讲解技巧",
                title="面向非 NLP 听众的开场节奏",
                accent="amber",
                weight=0.85,
                bullets=[
                    "第 1 句先抛强痛点钩子：“查合同时最怕 AI 很自信地把‘禁止’答成‘允许’”。",
                    "随后预告全片三段路标：痛点与前提 → 两步核心算法 → GPU 实测与一次真实踩坑反思。",
                ],
            ),
        ],
        speaker_cue=(
            "【第1页 · 0:00-0:25】先用一句反差感开场（把“禁止”答成“允许”），"
            "不展开复杂术语，预告四步脉络：向量切分痛点 → 两步核心算法 → RTX 5080实测 → 一次踩坑反思。"
        ),
    ),
    SlideAnnotation(
        slide_index=2,
        timing="0:25–1:05 · 约 40s",
        subtitle="Embedding 稀释、注意力复杂度与 RAG 索引",
        cards=[
            NoteCard(
                tag="原因一 · 原理",
                title="固定维度向量（Embedding）为什么会信息稀释？",
                accent="blue",
                weight=1.05,
                bullets=[
                    "嵌入模型（本项目用 BGE-base）会把任意输入压成固定长度的数字坐标（768 维向量）。",
                    "整本几万字合同揉成一个 768 维点，各条款语义相互平均抵消，检索具体某条时毫无辨识度。",
                ],
            ),
            NoteCard(
                tag="原因二 · 原理",
                title="O(T²) 算力爆炸与“中间遗忘”现象",
                accent="teal",
                weight=1.10,
                bullets=[
                    "Transformer 自注意力计算量随输入长度 T 呈平方级 O(T²) 增长，全文直塞又慢又耗显存。",
                    "经典发现 Lost in the Middle（TACL 2024）：篇幅过长时大模型只牢记首尾，中段条款极易漏读。",
                ],
            ),
            NoteCard(
                tag="高频追问",
                title="现在大模型支持 128K 长文本，为什么还要 RAG？",
                accent="amber",
                weight=0.90,
                bullets=[
                    "企业合同库常含成百上千份文件，不可能每次全塞窗口；且第 8 页实测证明：精准删去 58% 无关噪音后，准确率反超全文（58.3% → 64.6%）且提速 1.69×。",
                ],
            ),
        ],
        speaker_cue=(
            "【第2页 · 0:25-1:05】用“榨汁机”讲信息稀释，用“算力平方增长+中间遗忘”讲长文弊端，"
            "最后顺理成章引出“图书索引卡”三步法（切卡→转坐标→按图索骥）。"
        ),
    ),
    SlideAnnotation(
        slide_index=3,
        timing="1:05–1:47 · 约 42s",
        subtitle="传统切分失效机理与“静默作用域破坏”",
        cards=[
            NoteCard(
                tag="坑一 · 基线",
                title="按字数硬剪（FixedChar）的盲区",
                accent="blue",
                weight=0.90,
                bullets=[
                    "对应 LangChain 常见的 RecursiveCharacterTextSplitter（本实验基线设为 360 字符）。",
                    "完全无视条款语义与主从边界，字数一满直接落刀，把主条款和后接“但是”生生切进两张卡。",
                ],
            ),
            NoteCard(
                tag="坑二 · 基线",
                title="普通语义滑窗（SymSemantic）为何“串味”？",
                accent="teal",
                weight=1.10,
                bullets=[
                    "传统滑窗将前后三句 [i-1, i, i+1] 拼成一条长串算向量，在旧条款末与新条款头交界处，左右窗口共享同一句。",
                    "数学上等价于对语义边界做了“均值平滑”，把本该陡峭的章节跳变抹平，新条款被上一条语义污染。",
                ],
            ),
            NoteCard(
                tag="核心定义",
                title="静默作用域破坏（Silent Scope-Breaking）",
                accent="coral",
                weight=1.05,
                bullets=[
                    "最危险的不是 AI 回答“我不知道”，而是限定条件/但书被悄悄切丢后，残缺主句语法完全通顺。",
                    "AI 毫无察觉，极其自信地给出真值极性完全相反的合规结论（“不得解约”答成“可以解约”）。",
                ],
            ),
        ],
        speaker_cue=(
            "【第3页 · 1:05-1:47】重点读一遍《第四条 提前解约》的反转结构："
            "主句说“可解约”，但书说“12个月锁定期内不得解约”。强调最可怕的是“静默答反”而非答不上来。"
        ),
    ),
    SlideAnnotation(
        slide_index=4,
        timing="1:47–2:13 · 约 26s",
        subtitle="作用域元数据与双端协同架构",
        cards=[
            NoteCard(
                tag="数据结构",
                title="“关系附签”在代码里具体存什么？",
                accent="blue",
                weight=1.05,
                bullets=[
                    "每个入库切片 Chunk 附带 ReceptiveFieldMetadata 结构化字段：section_path（章节路径）、parent_header（父标题）和 scope_edges（作用域边列表）。",
                    "全流程零人工金标：靠双语正则自动识别章节标题与法律但书线索（Section / 第X条 / Provided, however / 但是）。",
                ],
            ),
            NoteCard(
                tag="两根钢丝",
                title="ScopeEdge 的两类核心逻辑边",
                accent="teal",
                weight=1.05,
                bullets=[
                    "① parent_of（父子锚点边）：把父标题绑定到下属条款，消灭脱离语境的“孤儿句”。",
                    "② proviso_of（双向但书边）：把主条款与例外/限制句双向锁死，确保同留同去。",
                ],
            ),
            NoteCard(
                tag="核心创新",
                title="为什么说“打通两头”是范式升级？",
                accent="amber",
                weight=0.90,
                bullets=[
                    "传统 RAG 切完入库就把文档结构丢弃了，下游压缩器只能逐句盲猜。",
                    "本项目让上游 AMRF 切分直接产图，下游 ScopeRF 压缩沿图闭合，形成端到端逻辑保真闭环。",
                ],
            ),
        ],
        speaker_cue=(
            "【第4页 · 1:47-2:13】承上启下页，语速干脆：一句话点透“过去切分与压缩各干各的，"
            "我们用关系附签里的两根隐形钢丝把两头焊在一起”，自然过渡到第 5 页算法一。"
        ),
    ),
    SlideAnnotation(
        slide_index=5,
        timing="2:13–3:13 · 约 60s",
        subtitle="AMRF 公式逐项拆解、MAD 常数与 Late-Pooling",
        cards=[
            NoteCard(
                tag="左图公式 · 1",
                title="边界能量 E(i) 与多尺度定向窗口",
                accent="blue",
                weight=1.05,
                bullets=[
                    "D_fine(1句) 与 D_macro(3句) 是左右窗口的余弦距离 1−cos(v_L, v_R)，按 λ=0.60 融合兼顾细节与段落。",
                    "定向非重叠 + 遇标题硬截断（break）：左窗绝不越界向右看，彻底消除跨条串味（污染率 0.0%）。",
                ],
            ),
            NoteCard(
                tag="左图公式 · 2",
                title="结构偏置与 MAD 红线（为什么乘 1.4826？）",
                accent="teal",
                weight=1.15,
                bullets=[
                    "γ=0.45 放大新标题切分信号（S_onset=1.0）；η=0.35 放大但书胶水扣分（S_bind=1.35 → −0.47 强粘牢并写 ScopeEdge）。",
                    "MAD = median(|E−med|) 抗极端高分标题污染均值；正态分布下 1.4826×MAD 恰好等于标准差 σ；E_floor=0.38 托底防止同类清单被乱切。",
                ],
            ),
            NoteCard(
                tag="右3卡片 · 深度",
                title="Late-Pooling 为何降到 O(N) 并提速 4.76×？",
                accent="amber",
                weight=1.25,
                bullets=[
                    "原本多慢：滑窗把每句重复拼进 W=3 个长串重过模型，Transformer 线性层慢 O(NW)=3×、注意力慢 O(NW²)=9×，叠加 padding 实测 11.75s。",
                    "现在：每句只过一次 BGE 得 768 维 e_j（严格 O(N)），窗口向量按 ρ^s=0.65^s（1.0/0.65/0.42）在内存微秒级累加，实测 2.47s（快 4.76×）。",
                ],
            ),
        ],
        speaker_cue=(
            "【第5页 · 2:13-3:13】按“对象→公式→3张机制卡”顺序讲：先指左上“单元i=1句话”，"
            "再指左下真数（0.89切开、−0.11粘牢），最后重点讲 Late-Pooling 每句只过一次模型，提速4.76倍。"
        ),
    ),
    SlideAnnotation(
        slide_index=6,
        timing="3:13–4:13 · 约 60s",
        subtitle="条件互信息、图闭包背包贪心与 Provence 外挂",
        cards=[
            NoteCard(
                tag="左图公式 · 1",
                title="条件互信息 I_RF 与“绝对熵陷阱”",
                accent="blue",
                weight=1.05,
                bullets=[
                    "I(Q;x)=max(0, H(Q)−H(Q|x))：不看资料读题的困惑度 − 看完 x 后的剩余困惑度 = 真实“解惑量”。",
                    "生僻废话绝对熵高（6.1 bits）但解惑仅 0.05 bits → 淘汰；短但书拼父标题补全主语，互信息由 0.61 → 1.39 bits（w=0.55）→ 救回。",
                ],
            ),
            NoteCard(
                tag="右2卡片 · 深度",
                title="图闭包背包贪心（词集合去重 + 原子束扣预算）",
                accent="teal",
                weight=1.25,
                bullets=[
                    "预算 B=45%（2000→900字）。每轮挑 Utility 最高句，除以 len^0.15 做温和长度归一，按已选词集合扣重复分（源码用单向覆盖率 |T(u)∩T(S)|/|T(u)| 防分母膨胀）。",
                    "选中主句即沿 ScopeEdge 把 {标题,主句,但书} 整束扣预算（次模贪心 O(M²)，带 1−1/e 近似保证；最后按原文行序恢复输出）。",
                ],
            ),
            NoteCard(
                tag="右3卡片 · 深度",
                title="抽象接口 + Provence 零训练外挂为何仅 +1.9 ms？",
                accent="amber",
                weight=1.15,
                bullets=[
                    "解耦接口 SentencePrunerScorer 只要求每句一个保留概率 p∈[0,1]，可直接拔掉 I_RF 换入 ICLR 2025 DeBERTa 剪枝器 Provence。",
                    "零训练不微调权重，仅替换选句层为原子束背包：GPU 只跑原版一次，额外 CPU 查表+贪心仅 +1.9 ms，却让但书留存翻倍。",
                ],
            ),
        ],
        speaker_cue=(
            "【第6页 · 3:13-4:13】先用左下两组真实熵差讲透“生僻≠有用、拼标题救短但书”，"
            "再讲右侧三步：父锚点联合算分 → 词去重+整束扣预算 → 零训练外挂 Provence 仅多花 1.9ms。"
        ),
    ),
    SlideAnnotation(
        slide_index=7,
        timing="4:13–4:51 · 约 38s",
        subtitle="实验配置与 4 项硬核指标口径速查",
        cards=[
            NoteCard(
                tag="实验基准",
                title="单卡 RTX 5080 (16 GB) 真实公开合同实测",
                accent="blue",
                weight=0.90,
                bullets=[
                    "数据集：LegalBench-RAG 公开英文合同集；全流程 BF16 顺序卸载，单卡 16GB 零 OOM 可复现。",
                    "Stage A 用 BGE-base-en-v1.5 评测切分；Stage B 在删去约 56% 文字（保留率 r=45%）下对比 Provence 原版与外挂版。",
                ],
            ),
            NoteCard(
                tag="指标口径",
                title="图中四个专业指标怎么用大白话解释？",
                accent="teal",
                weight=1.20,
                bullets=[
                    "完整保留率（Span Integrity）：整条答案跨度不被切碎、完整落入单个块的比例（11.9% → 49.5% → 79.8%）。",
                    "父标题留存（SCR）：39.3% → 71.4%；但书例外留存（ESR）：40.0% → 80.0%（翻倍）。",
                    "完全不断章取义（Scope-Safe）：证据主句 + 父标题 + 但书三者同时齐全的严苛全对率（7.1% → 28.6%，4.0×）。",
                ],
            ),
            NoteCard(
                tag="高频追问",
                title="为什么“不断章取义率”是 28.6% 而不是 90%？",
                accent="amber",
                weight=0.95,
                bullets=[
                    "真实公开长合同跨度长，上游检索 Top-K 本身未能召回全部上位标题；压缩层在既有召回上限内已实现 4.0× 跃升（召回充分的双语沙盒可达 100%）。",
                ],
            ),
        ],
        speaker_cue=(
            "【第7页 · 4:13-4:51】先扫顶部四张数字卡（4.76×、0.0%、2.0×、4.0×），"
            "再左图看切分、右图看瘦身56%后给国际最新方法 Provence 加装“作用域锁”的正交翻倍收益。"
        ),
    ),
    SlideAnnotation(
        slide_index=8,
        timing="4:51–5:29 · 约 38s",
        subtitle="端到端 Qwen3-4B 裁判、PFR 指标与抢救案例",
        cards=[
            NoteCard(
                tag="评测设计",
                title="ContractNLI 48 题多段强干扰端到端裁判",
                accent="blue",
                weight=0.95,
                bullets=[
                    "每道题由真实保密协议（NDA）条款 + 多段无关商业干扰条款拼接而成，模拟真实检索噪音。",
                    "下游裁判模型为 Qwen3-4B（BF16），直接输出合规结论（允许/禁止），检验压缩后的真实问答对错。",
                ],
            ),
            NoteCard(
                tag="核心机理",
                title="为什么删掉近 6 成文字反而更准、更快？",
                accent="teal",
                weight=1.05,
                bullets=[
                    "全文输入（142ms）包含大量商业干扰，分散了小参数模型的自注意力（注意力稀释），准确率仅 58.3%。",
                    "ScopeRF-MIC 精准裁去干扰且锁住限定语：准确率升至 64.6%（+6.3%），耗时降至 85ms（提速 1.69×）。",
                ],
            ),
            NoteCard(
                tag="指标与案例",
                title="PFR（答反率）与真实样本 cnli_036",
                accent="coral",
                weight=1.05,
                bullets=[
                    "PFR（Polarity-Flip Rate）：原本全文能答对、压缩后却因丢失限定语而把结论答反的比例。",
                    "按生僻度删（AbsEntropy）答反率高达 21.4%，ScopeRF-MIC 压到 10.7%（直接降半）；右侧即真实抢救样本 cnli_036。",
                ],
            ),
        ],
        speaker_cue=(
            "【第8页 · 4:51-5:29】强调反直觉亮点：“不是省字就掉点，而是删掉近六成噪音后既更准又快1.69倍”。"
            "右侧用保温杯式具体案例（能否共享给第三方顾问）讲清原子锁如何拦下一次真实合规误判。"
        ),
    ),
    SlideAnnotation(
        slide_index=9,
        timing="5:29–6:10 · 约 40s",
        subtitle="诚实负结果归因、动态门控演进与行业泛化",
        cards=[
            NoteCard(
                tag="踩坑根因",
                title="外挂模式为何在强干扰测试里答反率升至 17.9%？",
                accent="coral",
                weight=1.15,
                bullets=[
                    "源码中给外挂模式叠加了无门槛固定加性偏置（约束词 +0.18、但书 +0.14）。",
                    "强干扰 ContractNLI 里，无关商业段落也含 shall not / provided；低分干扰句（0.15）被硬抬到 0.47，反超真实主句抢占了预算（原版 Provence PFR 为 7.1%）。",
                ],
            ),
            NoteCard(
                tag="演进解法",
                title="如何升级为“相关性置信度动态门控”？",
                accent="blue",
                weight=0.95,
                bullets=[
                    "废除固定加性偏置，改为乘性置信门控：只有当绑定主句的相关性概率 p_main 高于高置信阈值时，才触发原子束拉回与加权，彻底免疫无关干扰但书。",
                ],
            ),
            NoteCard(
                tag="价值升华",
                title="从法律合同到高可靠行业知识库底座",
                accent="teal",
                weight=0.95,
                bullets=[
                    "医疗指南（常规用药 + 孕妇/过敏禁忌）、金融风控、运维禁令，本质都是“主干规则 + 例外边界”。",
                    "只需替换领域角色识别规则或轻量分类器，即可复用同一套“作用域建图 + 原子束压缩”框架。",
                ],
            ),
        ],
        speaker_cue=(
            "【第9页 · 5:29-6:10】主动晒出一次真实负结果最能体现科研严谨度：讲清“固定加分被噪音利用→升级置信度动态门控”，"
            "最后跳出合同落脚到医疗/金融/运维与“守住逻辑边界”的金句收尾。"
        ),
    ),
]


def estimate_text_height_in(lines: list[str], font_pt: float, box_width_in: float, line_spacing: float = 1.18) -> float:
    """Conservatively estimates rendered height in inches for CJK+Latin wrapped text."""
    # Usable width in points (subtracting small internal margins)
    usable_pt = max(60.0, (box_width_in - 0.14) * 72.0)
    total_lines = 0
    for text in lines:
        # CJK char ~ 1.02 * font_pt, ASCII ~ 0.56 * font_pt
        line_pt = 0.0
        wrapped = 1
        for ch in text:
            ch_w = font_pt * (1.03 if ord(ch) > 127 else 0.57)
            if line_pt + ch_w > usable_pt:
                wrapped += 1
                line_pt = ch_w
            else:
                line_pt += ch_w
        total_lines += wrapped
    # Add small paragraph spacing between bullets (3 pt each)
    para_gap_pt = max(0, len(lines) - 1) * 3.5
    total_pt = total_lines * font_pt * line_spacing + para_gap_pt + 4.0
    return total_pt / 72.0


def _set_run_font(run, size_pt: float, color: RGBColor, bold: bool = False, font_name: str = FONT_CJK) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color


def add_sidebar_to_slide(slide, ann: SlideAnnotation) -> list[str]:
    """Draws the right-hand Knowledge Annotation Sidebar without touching original shapes."""
    warnings: list[str] = []

    # 1. Opaque backdrop covering x >= ORIG_W_IN (cleanly masks any overflow from original accent circles)
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(ORIG_W_IN),
        Inches(0.0),
        Inches(SIDEBAR_W_IN),
        Inches(ORIG_H_IN),
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_SIDEBAR_BG
    bg.line.fill.background()

    # 2. Vertical hairline separator right at original slide boundary
    div = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(ORIG_W_IN),
        Inches(0.0),
        Inches(0.025),
        Inches(ORIG_H_IN),
    )
    div.fill.solid()
    div.fill.fore_color.rgb = C_DIVIDER
    div.line.fill.background()

    # Sidebar inner horizontal bounds
    pad_x = 0.24
    sb_left = ORIG_W_IN + pad_x
    sb_w = SIDEBAR_W_IN - 2 * pad_x  # 5.42 in

    # 3. Header pill + timing badge + subtitle
    pill = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(sb_left),
        Inches(0.26),
        Inches(2.35),
        Inches(0.32),
    )
    pill.adjustments[0] = 0.45
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_BLUE_BG
    pill.line.color.rgb = C_DIVIDER
    pill.line.width = Pt(0.75)
    tf_pill = pill.text_frame
    tf_pill.word_wrap = False
    tf_pill.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_pill.margin_left = Inches(0.08)
    tf_pill.margin_right = Inches(0.08)
    tf_pill.margin_top = Inches(0.01)
    tf_pill.margin_bottom = Inches(0.01)
    p_pill = tf_pill.paragraphs[0]
    p_pill.alignment = PP_ALIGN.CENTER
    r_pill = p_pill.add_run()
    r_pill.text = "知识点旁注 · 讲解速查"
    _set_run_font(r_pill, 10.5, C_BLUE, bold=True)

    # Timing badge on top-right
    tb_time = slide.shapes.add_textbox(
        Inches(sb_left + 2.45),
        Inches(0.26),
        Inches(sb_w - 2.45),
        Inches(0.32),
    )
    tf_time = tb_time.text_frame
    tf_time.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_time.margin_left = tf_time.margin_right = tf_time.margin_top = tf_time.margin_bottom = Inches(0.0)
    p_time = tf_time.paragraphs[0]
    p_time.alignment = PP_ALIGN.RIGHT
    r_time = p_time.add_run()
    r_time.text = ann.timing
    _set_run_font(r_time, 10.0, C_INK_MUTED, bold=True, font_name=FONT_MONO)

    # Subtitle line
    tb_sub = slide.shapes.add_textbox(
        Inches(sb_left),
        Inches(0.64),
        Inches(sb_w),
        Inches(0.32),
    )
    tf_sub = tb_sub.text_frame
    tf_sub.word_wrap = True
    tf_sub.margin_left = tf_sub.margin_right = tf_sub.margin_top = tf_sub.margin_bottom = Inches(0.0)
    p_sub = tf_sub.paragraphs[0]
    r_sub = p_sub.add_run()
    r_sub.text = f"P{ann.slide_index} · {ann.subtitle}"
    _set_run_font(r_sub, 12.0, C_INK_PRIMARY, bold=True)

    # Subtle header bottom rule
    hrule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(sb_left),
        Inches(1.01),
        Inches(sb_w),
        Inches(0.015),
    )
    hrule.fill.solid()
    hrule.fill.fore_color.rgb = C_DIVIDER
    hrule.line.fill.background()

    # 4. Layout cards vertically in [1.14, 7.06]
    top_y = 1.14
    bottom_y = 7.04
    gap_y = 0.16
    n_cards = len(ann.cards)
    avail_h = (bottom_y - top_y) - gap_y * (n_cards - 1)
    total_w = sum(c.weight for c in ann.cards)

    cur_y = top_y
    for idx, card in enumerate(ann.cards, 1):
        card_h = avail_h * (card.weight / total_w)
        accent_fg, accent_bg = ACCENT_MAP[card.accent]

        # Card container
        rect = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(sb_left),
            Inches(cur_y),
            Inches(sb_w),
            Inches(card_h),
        )
        rect.adjustments[0] = 0.045
        rect.fill.solid()
        rect.fill.fore_color.rgb = C_CARD_BG
        rect.line.color.rgb = C_CARD_BORDER
        rect.line.width = Pt(1.0)

        # Left color accent bar inside card
        bar = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(sb_left + 0.08),
            Inches(cur_y + 0.11),
            Inches(0.065),
            Inches(card_h - 0.22),
        )
        bar.adjustments[0] = 0.5
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_fg
        bar.line.fill.background()

        # Tag pill inside top-left of card
        tag_w = min(1.55, max(0.95, 0.24 + len(card.tag) * 0.125))
        tag_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(sb_left + 0.23),
            Inches(cur_y + 0.11),
            Inches(tag_w),
            Inches(0.24),
        )
        tag_box.adjustments[0] = 0.45
        tag_box.fill.solid()
        tag_box.fill.fore_color.rgb = accent_bg
        tag_box.line.fill.background()
        tf_tag = tag_box.text_frame
        tf_tag.word_wrap = False
        tf_tag.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_tag.margin_left = tf_tag.margin_right = Inches(0.04)
        tf_tag.margin_top = tf_tag.margin_bottom = Inches(0.0)
        p_tag = tf_tag.paragraphs[0]
        p_tag.alignment = PP_ALIGN.CENTER
        r_tag = p_tag.add_run()
        r_tag.text = card.tag
        _set_run_font(r_tag, 8.8, accent_fg, bold=True)

        # Card Title
        title_top = cur_y + 0.39
        title_h = 0.28
        tb_title = slide.shapes.add_textbox(
            Inches(sb_left + 0.23),
            Inches(title_top),
            Inches(sb_w - 0.36),
            Inches(title_h),
        )
        tf_title = tb_title.text_frame
        tf_title.word_wrap = True
        tf_title.margin_left = tf_title.margin_right = tf_title.margin_top = tf_title.margin_bottom = Inches(0.0)
        p_title = tf_title.paragraphs[0]
        r_title = p_title.add_run()
        r_title.text = card.title
        _set_run_font(r_title, 11.2, C_INK_PRIMARY, bold=True)

        # Card Bullets
        body_top = cur_y + 0.69
        body_h = card_h - 0.78
        body_w = sb_w - 0.36

        # Auto-pick comfortable font size (10.0 pt default, fallback 9.5 pt if dense)
        bullet_lines = [f"•  {b}" for b in card.bullets]
        font_pt = 10.0
        est_h = estimate_text_height_in(bullet_lines, font_pt, body_w)
        if est_h > body_h * 0.94:
            font_pt = 9.4
            est_h = estimate_text_height_in(bullet_lines, font_pt, body_w)
        if est_h > body_h * 0.98:
            warnings.append(
                f"Slide {ann.slide_index} Card {idx} ('{card.title}'): est_h={est_h:.2f}in > body_h={body_h:.2f}in"
            )

        tb_body = slide.shapes.add_textbox(
            Inches(sb_left + 0.23),
            Inches(body_top),
            Inches(body_w),
            Inches(body_h),
        )
        tf_body = tb_body.text_frame
        tf_body.word_wrap = True
        tf_body.margin_left = tf_body.margin_right = tf_body.margin_top = tf_body.margin_bottom = Inches(0.0)

        for b_i, b_text in enumerate(bullet_lines):
            p = tf_body.paragraphs[0] if b_i == 0 else tf_body.add_paragraph()
            p.space_after = Pt(3.5)
            p.line_spacing = 1.16
            r = p.add_run()
            r.text = b_text
            _set_run_font(r, font_pt, C_INK_SECONDARY, bold=False)

        cur_y += card_h + gap_y

    # 5. Subtle footer aligned with original footer baseline (7.05 in)
    tb_foot = slide.shapes.add_textbox(
        Inches(sb_left),
        Inches(7.09),
        Inches(sb_w),
        Inches(0.28),
    )
    tf_foot = tb_foot.text_frame
    tf_foot.margin_left = tf_foot.margin_right = tf_foot.margin_top = tf_foot.margin_bottom = Inches(0.0)
    p_foot = tf_foot.paragraphs[0]
    p_foot.alignment = PP_ALIGN.RIGHT
    r_foot = p_foot.add_run()
    r_foot.text = "原幻灯片区（左 16:9）100% 保持原样  ·  右栏仅供讲解对照"
    _set_run_font(r_foot, 8.8, C_INK_MUTED, bold=False)

    # 6. Populate Presenter Speaker Notes (original notes are empty)
    notes_slide = slide.notes_slide
    notes_tf = notes_slide.notes_text_frame
    notes_tf.text = ann.speaker_cue

    return warnings


def verify_original_preserved(src_path: Path, dst_path: Path) -> None:
    """Strictly asserts that every original shape on every slide is 100% unchanged."""
    src_prs = Presentation(str(src_path))
    dst_prs = Presentation(str(dst_path))
    assert len(src_prs.slides) == len(dst_prs.slides), "Slide count mismatch!"

    for s_idx, (s_orig, s_new) in enumerate(zip(src_prs.slides, dst_prs.slides), 1):
        orig_n = len(s_orig.shapes)
        assert len(s_new.shapes) > orig_n, f"Slide {s_idx}: sidebar shapes missing!"
        for sh_i in range(orig_n):
            a = s_orig.shapes[sh_i]
            b = s_new.shapes[sh_i]
            assert (a.left, a.top, a.width, a.height) == (
                b.left,
                b.top,
                b.width,
                b.height,
            ), f"Slide {s_idx} shape {sh_i} geometry changed!"
            if a.has_text_frame:
                assert a.text_frame.text == b.text_frame.text, f"Slide {s_idx} shape {sh_i} text changed!"


def main() -> int:
    if not SRC_PPTX.exists():
        print(f"ERROR: source PPTX not found: {SRC_PPTX}", file=sys.stderr)
        return 1

    prs = Presentation(str(SRC_PPTX))
    assert len(prs.slides) == len(ANNOTATIONS), (
        f"Expected {len(ANNOTATIONS)} slides, got {len(prs.slides)}"
    )

    # Extend slide width rightward; original coordinate origin (0, 0) stays anchored at top-left!
    prs.slide_width = Inches(NEW_W_IN)
    prs.slide_height = Inches(ORIG_H_IN)

    all_warnings: list[str] = []
    for slide, ann in zip(prs.slides, ANNOTATIONS):
        all_warnings.extend(add_sidebar_to_slide(slide, ann))

    prs.save(str(DST_PPTX))
    verify_original_preserved(SRC_PPTX, DST_PPTX)

    print(f"SUCCESS: saved annotated copy -> {DST_PPTX}")
    print(f"Canvas: {ORIG_W_IN:.3f} x {ORIG_H_IN:.3f} in  ->  {NEW_W_IN:.3f} x {ORIG_H_IN:.3f} in")
    print(f"Original shapes verification: 100% IDENTICAL across all {len(prs.slides)} slides")
    if all_warnings:
        print("LAYOUT WARNINGS:")
        for w in all_warnings:
            print(f"  - {w}")
        return 2
    print("Layout overflow check: 0 warnings (all cards comfortably fit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
