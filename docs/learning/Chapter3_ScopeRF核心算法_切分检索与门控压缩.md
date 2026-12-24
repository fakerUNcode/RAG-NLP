# Chapter 3：ScopeRF 核心算法——切分、检索与保序门控压缩

> **文档说明**：本章是分阶段学习系列的第三阶段（核心算法篇）。承接 [Chapter 2](Chapter2_问题定义与条件作用域图建模.md) 建好的条件作用域图，本章严格对照仓库 `v2.2` 源码，用**四问讲透公式法 + 对比数值手算 + 全参数总表**，彻底拆解三大核心模块——各向异性多尺度切分器 `AMRFChunker`、父锚点增强混合检索器 `HybridRRFRetriever`，以及保序置信度门控闭包压缩器 `ScopeRFMICompressor v2.2`。

## 术语对照

| 缩写 | 英文全称 | 中文译名 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成 |
| SSB | Silent Scope-Breaking | 静默作用域破坏 |
| CSG | Conditional Scope Graph | 条件作用域图 |
| AMRF | Anisotropic Multi-Scale Receptive Field | 各向异性多尺度局部感受野 |
| MAD | Median Absolute Deviation | 中位数绝对偏差 |
| BM25 | Best Matching 25 | 词频-逆文档频率稀疏检索算法 |
| IDF | Inverse Document Frequency | 逆文档频率 |
| RRF | Reciprocal Rank Fusion | 倒数秩融合 |
| SLM | Small Language Model | 小语言模型 |
| NLL | Negative Log-Likelihood | 负对数似然 |
| MI | Mutual Information | 互信息 |
| SCR | Scope-Closure Rate | 作用域闭合率（父条款锚点留存率） |

---

## 一、 全局主线定位：我们在解决什么问题？本章三大算子如何协作？

- **课题总目标（终极问题）**：在严格控制上下文预算（例如只保留 45% 字符）的前提下，让高约束规范文档的 RAG（Retrieval-Augmented Generation，检索增强生成）同时做到“切得准、搜得全、压得狠、结论绝不翻转”。
- **承接上一阶段的产出（我们手上已经有什么？）**：[Chapter 2](Chapter2_问题定义与条件作用域图建模.md) 已经教会我们如何用 `ScopeGraphParser` 在零金标前提下预测每句的连续角色概率（$P_{\text{onset}}, P_{\text{qual}}, P_{\text{bind}}$）并组装文档级 CSG（Conditional Scope Graph，条件作用域图）。
- **本章核心方法思想（一条贯通三模块的工程主线）**：
  1. **切分器 `AMRFChunker`**：把单句编码一次，用非重叠双尺度定向感受野 + 连续概率边界能量 + 抗极值阈值切开条款，避免标题串味与但书劈断；
  2. **检索器 `HybridRRFRetriever`**：给每个文本块注入父锚点上下文，融合稠密向量与 BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）排名，同时揭示短标题块会拉偏稀疏分数的数学根因；
  3. **压缩器 `ScopeRFMICompressor v2.2`**：把小模型 MI（Mutual Information，互信息）与外部概率剪枝器统一到香农比特尺度，施以凸锐化与**自适应置信度门控**，通过**保序原子闭包选择**守住父标题、但书与 1-hop 跨块引用——彻底修复旧版加性偏置噪声劫持与冗余惩罚误伤两大缺陷。
- **本章完成后推进到哪里（启下）**：学完本章，你能亲手算出整条流水线的每一个中间数字；下一步进入 [Chapter 4](Chapter4_评测体系_四层实证与上手复现.md)，用四层实测证据检验这些设计到底带来了多大增益、又在哪些边界需要坦诚踩刹车。

---

## 二、 模块一：`AMRFChunker`（各向异性多尺度局部感受野切分）

给定文档的 $N$ 个无标注原子单元 $(u_0, u_1, \dots, u_{N-1})$，先用编码器把每句**仅编码 1 次**并做 $L_2$ 单位化，得到单位句向量 $\mathbf{e}_j \in \mathbb{R}^d$（$\|\mathbf{e}_j\|_2 = 1$）；同时调用 `ScopeGraphParser` 拿到每句的概率预测（见 Chapter 2）。随后对每条相邻切缝 $(i \mid i+1)$ 执行三步计算。

### 2.1 第一步：$O(N)$ 延迟池化（`Late-Pooling`）与非重叠定向余弦散度

传统对称滑窗把 `u_{i-1} + u_i + u_{i+1}` 拼起来反复编码，既慢又会在新标题处发生跨界串味。AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）改为在候选切缝 $(i \mid i+1)$ **左右两侧严格隔离地**用内存加权累加复用单句向量：

$$
\tilde{\mathbf{v}}_L^{(r_L)}(i) = \mathbf{e}_i + \sum_{s=1}^{s_L^*(i)} \rho^s \mathbf{e}_{i-s}, \qquad \mathbf{v}_L^{(r_L)}(i) = \frac{\tilde{\mathbf{v}}_L^{(r_L)}(i)}{\|\tilde{\mathbf{v}}_L^{(r_L)}(i)\|_2}
$$

$$
\tilde{\mathbf{v}}_R^{(r_R)}(i+1) = \mathbf{e}_{i+1} + \sum_{s=1}^{s_R^*(i+1)} \rho^s \mathbf{e}_{i+1+s}, \qquad \mathbf{v}_R^{(r_R)}(i+1) = \frac{\tilde{\mathbf{v}}_R^{(r_R)}(i+1)}{\|\tilde{\mathbf{v}}_R^{(r_R)}(i+1)\|_2}
$$

$$
D_r(i) = 1 - \mathbf{v}_L^{(r_L)}(i) \cdot \mathbf{v}_R^{(r_R)}(i+1) \in [0, 2]
$$

**各向异性门控硬截断规则**：

- **左侧回看**（从 $i$ 往左走到 $j = i - s$）：一旦越界或发现右侧紧邻单元 $u_{j+1}$ 是锚点标题（`scope_anchor_major` / `scope_anchor_local` 或 $P_{\text{onset}} \ge 0.55$），立刻停止累加，绝不跨标题向左偷看旧条款！
- **右侧前看**（从 $i+1$ 往右走到 $j = i + 1 + s$）：一旦越界或触及单元 $u_j$ 本身是锚点标题，立刻停止累加，绝不把下一条新标题吸进当前条款！
- **非对称微/宏双尺度半径**：微尺度默认 $r_{\text{fine}} = 1$；但当左锚点 $u_i$ 本身是限定句（`qualifier` 或 $P_{\text{qual}} \ge 0.45$）或续接句时，**左微尺度非对称扩为 $r_{\text{fine}, L} = 2$**（多回看一句以锚定主条款），右侧保持 $r_{\text{fine}, R} = 1$。宏尺度左右半径均为 $r_{\text{macro}} = 3$（同样受上述门控截断）。

### 2.2 第二步：连续概率边界能量 $E(i)$ 与抗极值 MAD 动态阈值

有了严格隔离的微尺度散度 $D_{\text{fine}}(i)$ 与宏尺度散度 $D_{\text{macro}}(i)$，v2.2 直接融合解析器输出的连续概率，告别硬编码跳变阶梯：

$$
E(i) = \lambda D_{\text{fine}}(i) + (1 - \lambda) D_{\text{macro}}(i) + \gamma S_{\text{onset}}(i+1) - \eta S_{\text{bind}}(i, i+1)
$$

$$
\text{MAD}(E) = \text{median}\Big(\big|E - \text{median}(E)\big|\Big), \qquad \tau = \max\Big(E_{\text{floor}}, \; \text{median}(E) + k \cdot 1.4826 \cdot \text{MAD}(E)\Big)
$$

其中（对照 `src/scoperf/chunking/amrf_chunker.py` 默认配置）：

- 起始信号 $S_{\text{onset}}(i+1)$：一般为 $P_{\text{onset}}(i+1)$；若恰好是**一级章标题紧跟二级小标题**（`major -> local`），主动折减为 $0.15 \cdot P_{\text{onset}}(i+1)$，避免把章标题孤立成一行空块！
- 粘连信号 $S_{\text{bind}}(i, i+1)$：$P_{\text{bind}}(i+1) + 0.35 \cdot P_{\text{qual}}(i+1)$（若前后连续两句均为 `continuation` 则保底取 `1.0`）。
- 常数 $1.4826$ 源自标准正态分布的上四分位点 $1 / \Phi^{-1}(0.75) \approx 1 / 0.67449 \approx 1.4826$，作用是把 MAD（Median Absolute Deviation，中位数绝对偏差）换算到与标准差同一量纲。
- **切分与弹性上限规则**：若 $u_{i+1}$ 触发硬章节起始（`major`，或非紧跟 `major` 的 `local`），或者“$E(i) > \tau$ 且 $(i, i+1)$ 非受保护原子对（限定句/连续续行）”，就在 $(i \mid i+1)$ 下刀。单块字符上限 $L_{\max} = 900$，遇受保护限定句或连续代码时自动弹性放宽至 $1.6 \cdot L_{\max} = 1440$，防止纯卡字数砍断尾部但书。

### 2.3 阶段一全参数计算、物理量与作用总表

| 参数符号（源码名） | 默认值与计算方式 | 描述的物理/统计量 | 作用与极端失效后果 |
| --- | --- | --- | --- |
| $\rho$（`decay`） | `0.65`，距锚点 $s$ 步权重 $\rho^s$ | 空间距离指数衰减系数 $(0,1)$ | 越靠近切缝的句子话语权越大；$\rho \to 1$ 稀释边界锐度，$\rho \to 0$ 退化为单句盲比 |
| $r_{\text{fine}}, r_{\text{macro}}$ | `1`（限定左扩 `2`）与 `3` | 微/宏单侧感受野最大句数 | 兼顾局部突变敏锐度与段落级抗抖动 |
| $\lambda$（`lambda_fine`） | `0.60` | 微/宏散度凸组合权重 $[0,1]$ | 设 `1.0` 易在过渡句误切，设 `0.0` 则边界定位变钝 |
| $\gamma$（`gamma_struct`） | `0.45` | 结构起始概率放大权重 | 推高新章节能量，确保词汇相近的相邻条款也能干净切开 |
| $\eta$（`eta_bind`） | `0.42` | 结构粘连概率扣减权重 | 抵消但书/禁忌反义词引起的虚假高散度；设 `0` 则精准劈断但书 |
| $k$（`mad_k`） | `1.15` | 高于中位数几倍鲁棒标准差 | 控制切分粒度；过大（如 `5.0`）粘成巨块，过小（如 `0.2`）过度碎片化 |
| $E_{\text{floor}}$（`energy_floor`） | `0.38` | 自适应切分红线安全地板 | 保护同构列表不被微小噪声硬切出伪断点 |
| $L_{\max}$（`max_chunk_chars`） | `900`（保护时弹性 `1440`） | 单块最大字符容量（字符） | 防止无标题长段撑爆嵌入窗口，同时护住尾部但书 |

> **四问讲透（为什么 MAD（Median Absolute Deviation，中位数绝对偏差）阈值 + 负号粘连项是黄金搭档？）**：

1. **为什么这么设计，如果不这么做会怎样？（反面推演）**：但书和禁忌句虽然在法律效力上死死隶属前一句，却因为频繁出现“不得、除外、禁止、严禁”而导致余弦散度 $D_{\text{fine}}$ 虚高——如果去掉粘连项的减号（$\eta = 0$），语义切分器就会专门盯着反义但书下刀，人为制造 SSB（Silent Scope-Breaking，静默作用域破坏）。而如果沿用 Chapter 1 的 80% 固定分位数，遇到通篇平坦的费率表时，哪怕所有切缝能量都在 `0.05–0.15`，也照样硬劈出 20% 假断点。
2. **它到底解决了什么问题？**：一次编码（复杂度 $O(N)$）同时根除“标题跨界串味”“但书拦腰劈断”与“同构清单乱切”三大顽疾。
3. **生活类比**：传统 80% 分位数像死板的裁纸机，哪怕送进一张支票也要硬剪两刀；AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）像老练的法务助理——见新章号干脆翻页，见“但是……除外”掏出回形针别在同一页，遇到整页平整表格则整页保留。
4. **三级完整数值手算**（从 2D 单位向量一直算到切缝裁决）：
   - **手算 A（2D 单位向量 `Late-Pooling` 验证标题零串味）**：设旧条款正文 $\mathbf{e}_0=(1.0, 0.0)$、旧条款尾句 $\mathbf{e}_1=(0.8, 0.6)$、新条款标题 `Section 4.2` $\mathbf{e}_2=(0.0, 1.0)$、新条款正文 $\mathbf{e}_3=(-0.6, 0.8)$，取 $r_{\text{fine}}=1, \rho=0.65$：
     - 考察切缝 $(1 \mid 2)$：左侧 $\tilde{\mathbf{v}}_L = \mathbf{e}_1 + 0.65\mathbf{e}_0 = (1.45, 0.60)$，模长 `1.5692`，归一化得 $\mathbf{v}_L = (0.9240, 0.3824)$；右侧 $\tilde{\mathbf{v}}_R = \mathbf{e}_2 + 0.65\mathbf{e}_3 = (-0.39, 1.52)$，归一化得 $\mathbf{v}_R = (-0.2485, 0.9686)$；微尺度散度 $D_{\text{fine}}(1) = 1 - (0.9240\times(-0.2485) + 0.3824\times 0.9686) = \mathbf{0.8593}$（鲜明跃迁）。
     - 考察旧条款内部切缝 $(0 \mid 1)$：右锚点 $u_1$ 试图右看 $u_2$，因 $u_2$ 为标题锚点立刻触发**硬截断**（$s_R^*(1)=0$），直接返回 $\mathbf{v}_R = \mathbf{e}_1$，新标题零渗入旧条款！
   - **手算 B（5 条切缝能量算 MAD（Median Absolute Deviation，中位数绝对偏差）红线）**：设 $E = [-0.14, \; 0.12, \; 0.18, \; 0.24, \; 0.89]$：排好序中位数 `0.18`（高值 `0.89` 拉不动它）；绝对偏差 $|E - 0.18| = [0.32, 0.06, 0.00, 0.06, 0.71]$，排序取中位数得 $\text{MAD} = 0.06$；$\hat{\sigma}_{\text{MAD}} = 1.4826 \times 0.06 = 0.0890$；红线 $\tau = \max(0.38, \; 0.18 + 1.15 \times 0.0890) = \max(0.38, 0.2823) = \mathbf{0.38}$。若长合同波动更大（如 $\text{MAD}=0.10, \text{median}=0.35$），则自动抬升为 $\max(0.38, \; 0.35 + 1.15 \times 0.1483) = \mathbf{0.5205}$。
   - **手算 C（三类典型切缝能量对比）**（设文档红线 $\tau = 0.42$，默认 $\lambda=0.60, \gamma=0.45, \eta=0.42$）：

| 对比场景 | 输入参数值 | 逐项代入计算过程 | 最终 $E(i)$ | 与 $\tau = 0.42$ 对比与裁决 |
| --- | --- | --- | ---: | --- |
| 场景 A（换节：`4.1` 尾 → `4.2` 标题） | $D_{\text{fine}}=0.50, D_{\text{macro}}=0.45, S_{\text{onset}}=0.92, S_{\text{bind}}=0.02$ | $0.60\times 0.50 + 0.40\times 0.45 + 0.45\times 0.92 - 0.42\times 0.02$ | `0.8856` | `0.8856 > 0.42` → **精准切开** |
| 场景 B（主句 → 锁定期但书/禁忌症） | $D_{\text{fine}}=0.40, D_{\text{macro}}=0.30, S_{\text{onset}}=0.03, S_{\text{bind}}=1.18$ | $0.60\times 0.40 + 0.40\times 0.30 + 0.45\times 0.03 - 0.42\times 1.18$ | `-0.1221` | `-0.1221 < 0.42` → **牢牢粘连并建边** |
| 场景 C（同构规则/费率清单相邻行） | $D_{\text{fine}}=0.10, D_{\text{macro}}=0.075, S_{\text{onset}}=0, S_{\text{bind}}=0.50$ | $0.60\times 0.10 + 0.40\times 0.075 + 0 - 0.42\times 0.50$ | `-0.1200` | `-0.1200 < 0.38` → **拒绝伪断点** |

---

## 三、 模块二：`HybridRRFRetriever`（父锚点增强与双路混合检索）

切分完成后，每个文本块 $c$ 都带着父条款头 $p$（`rf_meta.parent_header`）进入检索引擎。如果直接索引正文，一旦正文里没重复写出标题（如“提前 60 天可解约”未写“Section 4.1 Termination”），检索就可能漏召。因此本模块在 [Chapter 1](Chapter1_从零理解RAG底层原理与进阶方法.md) 的 RRF（Reciprocal Rank Fusion，倒数秩融合）基础上增加**父锚点上下文注入**：若 $p$ 非空且不在 $c$ 正文中，先拼为 $\tilde{c} = p \oplus \text{换行} \oplus c$ 再建索引，最后融合稠密内积与 BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）两路排名：

$$
\text{IDF}(t) = \ln\!\left(\frac{N_{\text{doc}} - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right), \qquad s_{\text{BM25}}(Q, \tilde{c}) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{\text{tf}(t, \tilde{c}) \cdot (k_1 + 1)}{\text{tf}(t, \tilde{c}) + k_1 \cdot \Big(1 - b + b \cdot \frac{|\tilde{c}|}{\text{avgdl}}\Big)}
$$

$$
s_{\text{RRF}}(c) = \frac{1}{k_{\text{RRF}} + \text{rank}_{\text{dense}}(c)} + \mathbb{I}\big[s_{\text{BM25}}(Q, \tilde{c}) > 0\big] \cdot \frac{1}{k_{\text{RRF}} + \text{rank}_{\text{BM25}}(c)}
$$

其中默认 `k1 = 1.5`、`b = 0.75`、`k_rrf = 60`、`recall_k = 20`、`top_k = 5`。

> **隐藏坑点手算（为什么 BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）会反常偏爱极短残片？）**：设全库 $N_{\text{doc}} = 100$ 块、平均块长 `avgdl = 80` 词元，专词 `"lock-in"` 的文档频数 `df = 4`，算得 IDF（Inverse Document Frequency，逆文档频率）$= \ln\!\big(\frac{96.5}{4.5} + 1\big) \approx 3.1110$。

| 候选块 | 块长 $|\tilde{c}|$ 与词频 `tf` | 长度缩放分母项 | 最终 BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）得分 | 隐患启示 |
| --- | --- | --- | ---: | --- |
| 完整条款块 A | `80` 词元，出现 `2` 次 | $1.5 \times (0.25 + 0.75 \times \frac{80}{80}) = 1.50$ | $3.1110 \times \frac{5.0}{3.50} = \mathbf{4.4443}$ | 信息完整却屈居第二 |
| 极短残片标题块 B | `16` 词元，仅出现 `1` 次 | $1.5 \times (0.25 + 0.75 \times \frac{16}{80}) = 0.60$ | $3.1110 \times \frac{2.5}{1.60} = \mathbf{4.8610}$ | 极短残片反超完整条款，解释了 Phase 1 稀疏召回偏差 |

---

## 四、 模块三：`ScopeRFMICompressor v2.2`（保序置信度门控闭包压缩）

召回 Top-$K$ 文本块后，展开为有序候选原子句集合 $U$，总字符预算为 $B = \max(80, \lfloor r \cdot L_{\text{raw}} \rfloor)$（默认保留比例 $r = 0.45$）。本模块是整个项目经历 `v1 → v2.0 → v2.2` 三轮迭代、最见科研功力的核心章节！

### 4.1 两种打分后端的统一信息论比特尺度

1. **独立 SLM（Small Language Model，小语言模型）模式（感受野联合条件互信息）**：
   先用轻量自回归模型（如 `Qwen2.5-0.5B`）以 `bits`（比特，即 NLL（Negative Log-Likelihood，负对数似然）除以 $\ln 2$）为单位算出单句条件 MI（Mutual Information，互信息）$I(Q; u)$；再从 `parent_of` 边取出父标题 $\text{anchor}(u)$，把 `"{anchor(u)}\n{u}"` 拼接后共算联合 MI（Mutual Information，互信息），弥补短但书缺主语的盲区：

$$
I(Q; x) = \max\Big(0, \; H(Q) - H(Q \mid x)\Big), \qquad I_{\text{RF}}(Q; u) = (1 - w_{\text{rf}}) I(Q; u) + w_{\text{rf}} I\big(Q; \text{anchor}(u) \cup u\big)
$$

2. **免训练外挂外部剪枝器模式（`Provence` / `EXIT`）**：
   外部神经剪枝器输出句级保留概率 $p_{\text{ext}}(u) \in [0, 1]$。v2.2 不再把它直接拿去和比特混用，而是映射为**香农留存自信息**并施以**凸锐化**：

$$
w(u) = \Big(b(u)\Big)^{\gamma_{\text{sharp}}}, \qquad b(u) = \begin{cases} I_{\text{RF}}(Q; u), & \text{SLM 互信息后端} \\ -\log_2\!\Big(1 - \min\big(p_{\text{ext}}(u), 1 - \varepsilon\big)\Big), & \text{外部概率剪枝器后端} \end{cases}
$$

其中截断常数 $\varepsilon = 0.02$，凸锐化指数 $\gamma_{\text{sharp}} = 2.0$（`score_sharpening = 2.0`）。

> **易混辨析（为什么“绝对熵高”绝不等于“该保留”？）**：

| 概念 | 记号 | 物理含义 | 生活类比 |
| --- | :---: | --- | --- |
| 绝对熵 | $H(u)$ | 句子自身多生僻/出人意料 | 课本里最冷僻却根本不考的古诗 |
| 条件熵 | $H(Q \mid u)$ | 读完 $u$ 后对问题 $Q$ **还剩多少**困惑 | 翻完参考法条后心里残余的疑惑 |
| 孤立 MI（Mutual Information，互信息） | $I(Q; u)$ | 仅凭单句消除的疑惑（易低估短但书） | 只撕下法条中间半句话带进考场 |
| 感受野联合 MI（Mutual Information，互信息） | $I_{\text{RF}}(Q; u)$ | 连同父标题一起算的解题增益 | 连带章节标题整条评估价值 |

### 4.2 核心演进：自适应置信度门控如何修复 `v1` 的强干扰负结果？

在早期 Phase 1（`v1`）实测中，我们发现了一个极其诚实的负结果：把 `v1` 套在 `Provence` 上跑强干扰 `ContractNLI` 时，准确率反而从 `64.6%` 掉到了 `60.4%`！**法医级根因**是 `v1` 写了两条**无门槛固定加性偏置**：遇到约束词就 `+0.18`、遇到但书就 `+0.14`（合计 `+0.32`），只要原分 `> 0.05` 就触发！结果无关干扰段里含 `shall not` 的废话从 `0.15` 被硬抬成 `0.47`，反客为主挤掉了真实证据。

`v2.2` 彻底废弃了固定加性偏置（默认全设为 `0.0`），改用**自适应相关性置信度门控**——只有足够可信的种子句才有资格展开作用域闭包束，低分干扰句永远保持单句 `{u}`：

$$
\tau_{\text{rel}} = \max\Big(\tau_{\text{abs}}, \; \tau_{\text{frac}} \cdot \max_{v \in U} s_0(v)\Big), \qquad g(u) = \mathbb{I}\big[s_0(u) \ge \tau_{\text{rel}}\big]
$$

$$
\mathcal{B}(u; S) = \begin{cases} \Big(\{u\} \cup \{\text{parent}(u)\} \cup \text{qualifiers}(u) \cup \{\text{main}(u)\} \cup \text{xref}_{1\text{-hop}}(u)\Big) \setminus S, & g(u) = 1 \\ \{u\}, & g(u) = 0 \end{cases}
$$

并配套**三级预算优雅降级**：若整束 $\mathcal{B}(u; S)$ 塞进剩余预算 $B - C_{\text{used}}$：
- **Tier 0**：整束放得下，直接整束原子并入；
- **Tier 1**：放不下且含跨块引用时，先退掉可选的 1-hop 跨块引用 `refers_to`（每种子句默认最多带 `max_cross_ref_units = 2` 个引用单元），保住块内父子与但书；
- **Tier 2**：若仍放不下且未开严格限定锁（`strict_qualifier_closure=False`），再回退为仅保留“本句 + 父锚点”，避免整条高分主干直接出局。

### 4.3 `v2.2` 关键突破：保序原子闭包选择与零退化定理

从 `v2.0` 到 `v2.2`，团队又做了两项关键的法医级修补（详见 [Chapter 4](Chapter4_评测体系_四层实证与上手复现.md) 消融实证）：

1. **默认关闭误伤性词汇冗余惩罚（`redundancy_penalty = 0.0`）**：在法律合同里，同一主题的两条黄金证据句往往高频共享核心术语（如 `"Confidential Information"`）。旧版默认 `0.25` 的词面 Jaccard 惩罚会误扣第二条黄金句的分数，反而让零词重叠的跑题条款溜进上下文。
2. **保序原子闭包选择（默认 `ranking_preserving = True`）vs 双路预算子模贪心**：
   - **默认保序模式**：严格按基础效用权重 $w(u)$ 从高到低遍历；仅当种子句通过置信度门控且存在作用域边时才原子拉入闭包束。这带来一条极其漂亮的数学性质——**零退化定理**：**当输入文档不存在任何作用域依赖边时（例如开放域维基百科事实问答），选择结果在数学上与上游强排序器严格一致，绝不倒退！**
   - **消融可选的双路预算子模贪心（Khuller-Moss-Naor 1999）**：对比“平滑密度路” $\Delta F(B \mid S) / (\text{cost}(B) + 80 \cdot |B|)$（`density_length_floor = 80` 防止极短废话刷分）与“纯增益路” $\Delta F(B \mid S)$，取总目标 $F(S)$ 更高者，消除长闭包束在单路密度贪心里的长度歧视。

### 4.4 阶段二全参数计算、物理量与作用总表

| 参数符号（源码名） | v2.2 默认值（对比 v1 旧值） | 描述的量与范围 | 作用与极端失效后果 |
| --- | --- | --- | --- |
| $r$（`budget_ratio`） | `0.45`（底线 `80` 字符） | 目标字符保留比例 $(0,1]$ | 锁死输出长度与下游大模型加速比 |
| $w_{\text{rf}}$（`rf_joint_weight`） | `0.55` | 父锚点联合 MI（Mutual Information，互信息）融合权重 $[0,1]$ | 设 `0` 会让短但书因缺主语被低估淘汰 |
| $\varepsilon$ / $\gamma_{\text{sharp}}$（`score_sharpening`） | `0.02` / `2.0` | 概率截断与凸锐化指数 | 拉开高置信证据与低分碎句的权重差距，防止短碎句堆积刷分 |
| $\tau_{\text{abs}}, \tau_{\text{frac}}$ | 外部 `0.25`（MI（Mutual Information，互信息） `0.05`）/ `0.45` | 自适应置信门控底线与相对比例 | 关门控且用旧加性偏置会触发强干扰劫持 |
| `constraint_bonus` / `proviso_bonus` | **`0.0 / 0.0`**（v1 旧：`0.18 / 0.14`） | 已废弃的固定加性奖励 | 置 `0` 彻底消灭噪声但书虚高越线 |
| `redundancy_penalty` | **`0.0`**（v1 旧：`0.25`） | 词面重叠惩罚系数 | 置 `0` 防止误伤同术语的第二条黄金条款 |
| `density_length_floor` | `80.0` | 双路子模平滑长度地板（字符） | 抑制几十字符的短标题刷高性价比分母 |
| `max_cross_ref_units` | `2` | 单个种子句最多拉入的跨块引用单元数 | 防止一条引用链雪崩式吃光全部预算 |
| `ranking_preserving` | **`True`** | 是否启用保序原子闭包选择 | 无作用域边时保证数学零退化 |

> **四问讲透（用三组对比手算彻底看穿 v2.2 压缩机制）**：

1. **手算 A：SLM（Small Language Model，小语言模型）4 词元全链路算互信息**
   - 设问题 $Q$ 含 4 个待预测词元：无资料时模型预测概率 $(2^{-4}, 2^{-3}, 2^{-5}, 2^{-4})$，平均负对数似然 $H(Q) = (4+3+5+4)/4 = \mathbf{4.00\text{ bits}}$。
   - 只给孤立但书（不含 `"terminate"`），4 词元负对数仅降至 $(3,3,4,3)$，$H(Q \mid u) = \mathbf{3.25\text{ bits}}$，孤立互信息仅 $I(Q; u) = \mathbf{0.75\text{ bits}}$。
   - 拼上父标题 `"Section 4.1 Termination for Convenience"` 后，4 词元负对数骤降至 $(2,2,2,2)$，$H(Q \mid \text{anchor}\cup u) = \mathbf{2.00\text{ bits}}$，联合互信息跃升至 $\mathbf{2.00\text{ bits}}$！
   - 融合得 $I_{\text{RF}} = 0.45 \times 0.75 + 0.55 \times 2.00 = \mathbf{1.4375\text{ bits}}$，凸锐化（$\gamma_{\text{sharp}}=2.0$）后得 $w = 1.4375^2 = \mathbf{2.0664}$，远高于低分干扰句（如 $0.25^2 = 0.0625$）！
2. **手算 B：强干扰场景下 `v1` 旧加性偏置 vs `v2.2` 香农门控与凸锐化对比**（设主句概率 $p=0.58$、无关干扰但书 $p=0.21$，自适应门限 $\tau_{\text{rel}} = \max(0.25, 0.45 \times 0.58) = \mathbf{0.261}$）：

| 候选句 | 原始概率 $p$ | `v1` 旧加性偏置得分 | `v2.2` 香农留存自信息 $b(u)$ | `v2.2` 凸锐化权重 $w=b^2$ | 门控与闭包行为 |
| --- | ---: | ---: | ---: | ---: | --- |
| 目标主条款句 | `0.58` | `0.58`（未触发加分） | $-\log_2(0.42) = \mathbf{1.252\text{ bits}}$ | **`1.567`** | $0.58 \ge 0.261$ → **开门**，整束带回父标题+真实但书 |
| 无关干扰但书句 | `0.21` | `0.21 + 0.32 = 0.53`（险些反杀！） | $-\log_2(0.79) = 0.340\text{ bits}$ | `0.116`（差距扩大到 **`13.5×`**！） | $0.21 < 0.261$ → **关门**，退化为单句绝不劫持预算 |

3. **手算 C：为什么凸锐化能防“短碎句堆砌”？**
   - 设 1 条高置信黄金长句 $p = 0.90$（$b = -\log_2(0.10) = 3.322\text{ bits}$） vs 3 条低分短碎句各 $p = 0.50$（各 $b = 1.000\text{ bits}$）。
   - 若无凸锐化（$\gamma_{\text{sharp}} = 1.0$）：3 条碎句之和 `3.000` 逼近黄金句 `3.322`；若 `p = 0.45` 攒到 4 条就反超了。
   - 启用凸锐化（$\gamma_{\text{sharp}} = 2.0$）后：黄金句权重 $3.322^2 = \mathbf{11.035}$，而 3 条低分碎句总权重仅 $3 \times 1.000^2 = \mathbf{3.000}$——高置信主证据牢牢碾压碎片！

> **生活类比**：`v2.2` 像“急诊药箱打包”——只有确诊核心病症（过了置信度门控 $\tau_{\text{rel}}$）才整盒带走主药 + 禁忌警示卡 + 相关附件说明；路人甲无关药盒哪怕包装上印着“警告”二字也绝不拆箱占用急救包空间。

---

## 五、 启下桥梁与源码导航索引

至此，从切分、检索到保序置信度门控压缩的每一条公式和每一处迭代动机都已彻底打通。接下来请进入最后一章 [Chapter 4：评测体系、四层实证与上手复现](Chapter4_评测体系_四层实证与上手复现.md)，看看这些机制在真实公开法律基准、跨领域压力集以及单卡 RTX 5080（16 GB）上的真实答卷——包括我们主动揪出的负结果与适用边界！

### 源码导航索引

| 本章核心模块 | 对应仓库源码文件 | 重点阅读位置 |
| --- | --- | --- |
| `AMRFChunker` 定向多尺度切分与 MAD（Median Absolute Deviation，中位数绝对偏差）阈值 | [chunking/amrf_chunker.py](../../src/scoperf/chunking/amrf_chunker.py) | `_compute_directional_rf_vector`、`chunk_with_graph`、`_finalize_chunks_and_graph` |
| `HybridRRFRetriever` 父头增强与 RRF（Reciprocal Rank Fusion，倒数秩融合）融合 | [retrieval/hybrid_rrf.py](../../src/scoperf/retrieval/hybrid_rrf.py) | `index`、`search`（父标题拼接 + 稠密/BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）倒数秩融合） |
| 离线 TF-IDF-SVD、BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）与 N-gram 打分器 | [backends/local_offline.py](../../src/scoperf/backends/local_offline.py) | `LocalTfidfSvdEmbedder`、`BM25Index`、`InterpolatedNgramScorer` |
| `ScopeRFMICompressor v2.2` 压缩器 | [compression/scope_rf_mic.py](../../src/scoperf/compression/scope_rf_mic.py) | `_compute_confidence_gate`、`_unit_utility_weights`、`_closure_bundle`、`_run_ranking_preserving_pass`、`_run_greedy_pass` |
| 压缩基线与候选单元图映射 | [compression/baselines.py](../../src/scoperf/compression/baselines.py) | `extract_candidate_units`、`AbsoluteEntropyCompressor`、`IsolatedMICompressor`、`ExternalPrunerBaseline` |
