# ScopeRF-RAG 零基础原理、抽象算法思想与 RTX 5080 实证学习文档

> 本文档面向希望从零透彻掌握 **作用域保真统一局部感受野框架（`ScopeRF-RAG`）** 的科研初学者与工程读者，严格遵循 `tech-orator` 的“主题主线贯穿、公式四问讲透、实验因果归因、文档演说与源码注释分离、100% 通用兼容 Markdown”准则。文中所有实测数据均严格采自 **NVIDIA GeForce RTX 5080 Laptop GPU（16 GB 显存）** 实测归档 [`week2_week3_gpu_rtx5080_results.json`](../deliverables/week2_week3_gpu_rtx5080_results.json)。

## 术语对照

| 缩写 / 术语 | 英文全称 | 中文译名 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成 |
| LLM | Large Language Model | 大语言模型 |
| SLM | Small Language Model | 小语言模型 |
| AMRF | Anisotropic Multi-Scale Receptive Field | 各向异性多尺度局部感受野 |
| MI | Mutual Information | 互信息 |
| MAD | Median Absolute Deviation | 中位数绝对偏差 |
| RRF | Reciprocal Rank Fusion | 倒数秩融合 |
| SCR | Scope-Closure Rate | 作用域闭合率（父条款锚点留存率） |
| ESR | Exception Survival Rate | 但书与例外条款留存率 |
| PFR | Polarity-Flip Rate | 压缩致真值极性反转率 |
| NLI | Natural Language Inference | 自然语言推理 |
| BM25 | Best Matching 25 | 词频-逆文档频率稀疏检索算法 |
| IDF | Inverse Document Frequency | 逆文档频率 |
| NLL | Negative Log-Likelihood | 负对数似然 |
| OOD | Out-of-Domain | 超纲或域外查询 |
| VRAM | Video Random Access Memory | 显卡显存 |
| BF16 | Brain Floating Point 16-bit | 脑浮点 16 位精度 |
| SOTA | State of the Art | 当前国际最先进水平 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统 |
| SSB | Silent Scope-Breaking | 静默作用域破坏 |

---

## 一、 全局主线定位：我们在解决什么问题？本阶段用什么方法解决？

在翻开任何一条数学公式之前，先用最通俗的“开卷考试”类比建立全局心智模型——**大模型做法律合同问答本质上分四步：把厚合同撕成小卡片（切分）→ 按考题翻找相关卡片（检索）→ 划重点删废话省字数（压缩）→ 看重点写结论（生成）**。下文所有公式与实验，都紧扣这条唯一主线：

- **课题总目标（终极问题）**：在商业合同、保密协议与合规法规这类**强结构、强约束规范性文本**的 RAG（Retrieval-Augmented Generation，检索增强生成）问答中，既要大幅压缩上下文长度（裁去 55%–70% 冗余字符以提速降噪），又要严守法律条款的逻辑真值不被篡改。
- **承接上一阶段的卡点（为什么必须做这一步）**：传统 RAG（Retrieval-Augmented Generation，检索增强生成）把“入库期切分”和“推理期压缩”当成两个互不通信的孤岛。结果在真实法律文档上频繁触发 **SSB（Silent Scope-Breaking，静默作用域破坏）**——也就是保留了语法通顺的主干权利句，却悄悄删掉了上位条款头或紧随其后的但书例外（如 `Provided, however` / `Except` / `但……除外`），导致下游 LLM（Large Language Model，大语言模型）自信地给出**真值完全相反**的合规结论。
- **本阶段的核心方法思想（一句话讲透策略）**：用一张显式、无监督抽提的**局部感受野作用域图**把切分和压缩缝合成统一闭环——入库期通过 AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）切分器无污染地切开条款并记录“父子管辖边”和“主句—但书绑定边”；推理期通过 `ScopeRF-MIC` 压缩器（或免训练外挂在 ICLR 2025 的 `Provence` 剪枝器上），在严格字符预算内把“主句 + 父条款头 + 绑定但书”作为不可拆分的原子束整体保留。
- **本阶段完成后，主线推进到哪里（启下）**：本阶段已在单卡 RTX 5080 上跑通真实公开基准 `LegalBench-RAG` 与 `ContractNLI` 的全链路验证，既拿到了但书留存翻倍、作用域安全翻 4 倍的正向实证，也诚实定位了外挂概率型剪枝器时的“固定加性偏置反噬”负结果边界，为下一阶段升级“置信度门控乘性加权”并泛化至医疗/金融领域铺平了道路。

---

## 二、 核心问题剖析与方法全景定位

为了回答“为什么直接堆砌 2024–2026 年的 SOTA（State of the Art，当前国际最先进水平）切分与压缩组件依然会在法律合同上翻车”，我们先用**方法全景定位卡**把新旧方案的底层分歧一次性摆在桌面上。

> **方法全景定位**：`ScopeRF-RAG` 是一套由“入库期作用域构图（`AMRFChunker`）+ 推理期作用域闭合压缩（`ScopeRFMICompressor`）”协作组成的端到端闭环，而非孤立调参补丁。

- **针对的科学痛点（Why）**：
  - **切分侧的结构涂抹与死分位数盲切**：对称滑窗语义切分将前后相邻句拼在一起编码，相邻窗口共享两句话；遇到新条款标题（如 `Section 4.2`）时，上一条尾部语义跨界渗入新标题（宛如把两道菜的汤汁倒进同一个碗里品尝），导致边界跳变被抹平；同时强行按 80% 百分位数一刀切，在同构列表上凭空制造伪断点，甚至把但书从主句身旁硬生生劈开。
  - **压缩侧的局部短视**：无论是依靠轻量 SLM（Small Language Model，小语言模型）逐句算分的孤立 MI（Mutual Information，互信息）剪枝，还是 ICLR 2025 提出的联合重排剪枝器 `Provence`，它们都只能看到孤立的单句相关性，完全不知道哪句是决定真值极性的但书或父标题。在 55% 压缩压力下，极易保留“允许提前 60 天通知解约”的主句、删掉“但 12 个月锁定期内禁止解约”的但书，直接诱发 SSB（Silent Scope-Breaking，静默作用域破坏）。
- **相对基线的核心增量（Delta）**：

| 核心设计维度 | 传统 SOTA（State of the Art，当前国际最先进水平）基线做法 | `ScopeRF-RAG` 核心做法 | 带来的统计与语言学改变 |
| --- | --- | --- | --- |
| 切分感知与边界判定 | 对称滑窗拼接重编码 + 固定 80% 百分位数切分 | 非对称门控 + 微/宏双尺度非重叠定向对比 + MAD（Median Absolute Deviation，中位数绝对偏差）鲁棒阈值 | 彻底消除标题处跨界污染（降至 `0.0%`），单次编码提速 `4.76×` |
| 切分与压缩的信息桥梁 | 无显式结构传递，切完即丢弃层级与但书依赖 | 无监督产出 `ReceptiveFieldMetadata` 与 `ScopeEdge`（`parent_of`、`proviso_of`）并随文本块进入索引 | 零额外训练即可让下游压缩器“看见”完整法律作用域图 |
| 压缩打分与筛选决策 | 绝对熵或孤立单句打分，逐句贪心塞满预算 | 感受野联合条件 MI（Mutual Information，互信息）评估 + 双向原子闭包束 + 子模去冗余 | 同等字符预算下守住父标题与但书，也可免训练外挂在 `Provence` 上 |
| 风险保护与诚实边界 | 缺乏极性反转专项诊断，只看字面重叠度 | 新增 SCR（Scope-Closure Rate，作用域闭合率）、ESR（Exception Survival Rate，但书与例外条款留存率）与 PFR（Polarity-Flip Rate，压缩致真值极性反转率）审计 | 既能定量衡量抢救效果，也能精准暴露强干扰场景下的外挂偏置风险 |

- **已知代价与适用边界（Trade-off & Boundary）**：当文档具备显式层级标题（如 `ARTICLE`、`Section`、`第X条`）与例外/否定约束（如 `Provided, however`、`Except`、`但……除外`）时，作用域闭合带来成倍增益；但在强干扰多文档 NLI（Natural Language Inference，自然语言推理）中，对外挂概率型剪枝器直接叠加固定加性偏置会误抬干扰段里的但书分数（详见第四章 4.3 节负结果剖析与第五章门控改进方案）。

---

## 三、 核心算法机制、参数精确计算与四问讲透公式法

承接上一章的“两阶段断层”痛点，本章把 `ScopeRF-RAG` 整条流水线拆为四大核心计算模块——**阶段一（入库期切分与构图）→ 衔接阶段（锚点注入与双路混合检索）→ 阶段二（推理期作用域闭合压缩）→ 评测与裁判指标**。对每一个算法参数，我们都不止步于概念描述，而是逐一交代**精确计算式（怎么算）**、**描述的物理/统计量与取值范围（描述了什么量）**、**在算法中的具体作用及极端反噬后果（有什么作用）**，并用完整手算步骤让零基础读者亲手算通整条链路。

### 3.1 阶段一：AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）切分与鲁棒阈值

给定一篇原始文档，先按自然句/行拆成 $N$ 个**完全无标注的原始文本单元** $(u_0, u_1, \dots, u_{N-1})$。入库切分的核心决策是：对每一条相邻单元之间的候选切缝 $(i \mid i+1)$（$i = 0, 1, \dots, N-2$），判断应该“切开”还是“粘连”，并同步抽出显式作用域图。整个计算分为**五步递进算子（从第零步角色推断到第四步阈值裁决）**：

#### 第零步：零金标在线角色推断 $\text{role}(u_j)$（角色不是事先给定的，而是怎么算出来的？）

很多读者初次看到下文公式里的 $\text{role}(u_j)$ 时，会误以为“我们事先已经拿到了人工标注的章节和但书标签”。**事实恰恰相反**：切分器入口 `AMRFChunker.chunk()` 只接收纯字符串列表，**运行期间绝对不接触任何数据集金标**（评测集的金标角色仅在离线算 `Span_Integrity_Rate` / `Contamination_Rate` 时作为标准答案对照）。

在真正进入向量计算前，算法会对每一句原始文本 $u_j$ 在线执行一个**严格按优先级从上到下匹配的 6 级瀑布分类器**（`infer_unsupervised_role`，纯双语表面结构与话语标记正则，单句耗时微秒级，先命中哪一级就直接返回该角色）：

| 优先级 | 推断角色 `role` | 判定依据（行首表面格式与双语话语标记规则） | 典型真实句例 | 为什么划分这一类 & 优先级为何排在此处 |
| :---: | --- | --- | --- | --- |
| **1** | `h1`（一级章标题） | 命中 Markdown `#`/`##`、中文大序号（`一、`、`第X章`）、英文 `ARTICLE I/1`，或 `4–56` 字符全大写短标题行 | `ARTICLE IV. TERMINATION`、`第三章 数据合规`、`CONFIDENTIALITY` | 最高管辖作用域起点；必须排在 `item_header` 之前，防止 `## 4.1 保密义务` 被误判为普通子条款 |
| **2** | `item_header`（子条款头） | 命中多级数字编号（`4.1 `、`2.3.1. ` 后接中英文首字）、`Section 4.1`、`Clause 3.2`、`第X条`/`第X条之一` | `Section 4.1 Termination for Convenience`、`第十条 违约责任` | 独立法律条款的起点；必须排在 `proviso` 之前，否则标题如 `第8条 除外责任` 会被误当成第 7 条的但书粘连在一起 |
| **3** | `proviso`（但书/例外句） | 命中行首强例外/否定转折标记：`Provided, however`、`Provided that`、`Except as/for/that`、`Unless otherwise/prior`、`Notwithstanding`、`Subject to Section/Clause`、`但是，`、`但……除外/不得/不适用`、`除非/除另有约定`、`例外情形：` | `Provided, however, neither party may terminate during the 12-month Lock-in Period.` | 决定法律真值极性的反转开关；必须先于 `body` 拦截，否则它表面上像普通正文会被语义散度一刀切碎 |
| **4** | `code_block`（代码行） | 命中代码语法前缀（`def `/`class `/`import `/`if `/`for `/`return`、4 空格以上缩进、变量赋值 `x = ...`、`#` 注释等） | `    return max(0.0, h_q - h_q_given_c)` | 兼容技术手册与代码规范文档，避免把一段函数体拦腰截断 |
| **5** | `rule`（同构规则行） | 命中固定键值对规则行（如早期尺码/洗护规范中的 `身高：170...`） | `身高：170cm 体重：65kg 建议尺码：L` | 识别高度同构的参数表行，通过弱粘连防止表格被切成单行碎片 |
| **6** | `body`（普通正文） | 上述 5 类规则全部未命中时的默认兜底归类 | `Either party may terminate this Agreement upon 60 days' prior written notice.` | 承载主要权利义务陈述的常规条款正文 |

在 6 级初筛之外，算法还配套了**两项关键补充机制**与**作用域边自动连线**：

- **句中但书二次补扫（`is_proviso_text`）**：很多真实合同会把但书藏在长句后半段（行首没触发第 3 级，初筛暂时标成 `body`）。因此在后续计算粘连信号 $S_{\text{bind}}$、构建作用域边以及阶段二压缩标记时，会对整句内部再扫描一次强但书子串（如 `provided, however`、`except as expressly provided`、`unless otherwise`、`但是.*?除外`、`不适用本条`），一旦命中即自动晋升为 `proviso`。
- **辅助续接标记（`is_continuation`）**：独立于 6 类 `role` 之外，若句子以 `（一）`、`(a)`、`- `、`其中`、`注意`、`此外`、`如果`、`否则` 等续接词开头，会被记为续接句（用于后续触发左感受野扩张 $r_{\text{fine}, L} = 2$ 与粘连信号 $S_{\text{bind}} = 0.85$）。
- **如何从 `role` 零监督长出作用域图（`parent_of` 与 `proviso_of` 边）**：切分定型时，算法从头到尾只需做一次线性扫描，维护三个指针——当前最近的一级章标题 `cur_h1`、当前条款头 `local_header`、以及当前最近的主干正文句 `last_operative`。每读到非标题句就自动连一条 `local_header -> 当前句` 的 `parent_of` 边；每读到 `proviso` 就自动连一条 `last_operative -> 当前但书` 的 `proviso_of` 边（且不覆盖 `last_operative`，以便同一主句后面连着两条但书时都能正确挂回该主句）。
- **诚实边界**：v0.1 采用纯双语正则推断 `role`，换来了**零训练成本、微秒级速度与 100% 可解释性**，但代价是遇到“无编号隐式小标题”或“不含经典但书词的意译例外句（如 `The foregoing right does not apply when...`）”时会出现漏检——这正是第五章第 2 条提出在下一阶段升级为“轻量句级语义角色分类器”的直接原因。

#### 第一步：单句编码与各向异性 `Late-Pooling`（延迟池化）定向感受野向量

完成角色推断后，再用稠密向量编码器对每个原子句仅编码 **1 次**，得到经 $L_2$ 单位化（模长为 1）的句向量 $\mathbf{e}_j \in \mathbb{R}^d$（$\|\mathbf{e}_j\|_2 = 1$）。

随后，在候选切缝 $(i \mid i+1)$ 的**左右两侧严格不重叠地**分别合成左侧感受野向量 $\mathbf{v}_L^{(r_L)}(i)$ 与右侧感受野向量 $\mathbf{v}_R^{(r_R)}(i+1)$：

$$
\tilde{\mathbf{v}}_L^{(r_L)}(i) = \mathbf{e}_i + \sum_{s=1}^{s_L^*(i)} \rho^s \mathbf{e}_{i-s}, \qquad \mathbf{v}_L^{(r_L)}(i) = \frac{\tilde{\mathbf{v}}_L^{(r_L)}(i)}{\|\tilde{\mathbf{v}}_L^{(r_L)}(i)\|_2}
$$

$$
\tilde{\mathbf{v}}_R^{(r_R)}(i+1) = \mathbf{e}_{i+1} + \sum_{s=1}^{s_R^*(i+1)} \rho^s \mathbf{e}_{i+1+s}, \qquad \mathbf{v}_R^{(r_R)}(i+1) = \frac{\tilde{\mathbf{v}}_R^{(r_R)}(i+1)}{\|\tilde{\mathbf{v}}_R^{(r_R)}(i+1)\|_2}
$$

其中，**有效采样步长 $s_L^*(i) \le r_L$ 与 $s_R^*(i+1) \le r_R$ 由各向异性门控硬截断规则实时算出**：

- **左侧回看门控（从锚点 $i$ 往左第 $s$ 步走到 $j = i - s$）**：一旦越界（$j < 0$）或发现紧邻右侧单元 $\text{role}(u_{j+1}) \in \{\text{h1}, \text{item\_header}\}$（说明 $u_{j+1}$ 本身已经是新条款标题，$u_j$ 属于上一条旧条款），立刻停止累加，绝不跨标题向左采样。
- **右侧前看门控（从锚点 $i+1$ 往右第 $s$ 步走到 $j = i + 1 + s$）**：一旦越界（$j \ge N$）或发现当前触及单元 $\text{role}(u_j) \in \{\text{h1}, \text{item\_header}\}$（说明碰到了下一条新条款标题），立刻停止累加，绝不把下一条新标题吸进当前条款。
- **微/宏双尺度半径取值**：微尺度默认半径 $r_{\text{fine}} = 1$；但当左锚点 $u_i$ 本身是但书或续接句时，**左微尺度半径动态非对称扩张为 $r_{\text{fine}, L} = 2$**（让但书多向左回看 1 句以牢牢锚定主条款），右侧保持 $r_{\text{fine}, R} = 1$。宏尺度左右半径均为 $r_{\text{macro}} = 3$（同样受上述标题门控截断）。

#### 第二步：微/宏双尺度定向余弦散度

有了严格左右隔离、且已 $L_2$ 单位化的定向感受野向量，直接计算左右两侧的方向差异——**余弦散度**：

$$
D_{\text{fine}}(i) = 1 - \cos\!\left(\mathbf{v}_L^{(r_{\text{fine}, L})}(i), \; \mathbf{v}_R^{(r_{\text{fine}, R})}(i+1)\right) = 1 - \frac{\mathbf{v}_L^{(r_{\text{fine}, L})}(i) \cdot \mathbf{v}_R^{(r_{\text{fine}, R})}(i+1)}{\|\mathbf{v}_L^{(r_{\text{fine}, L})}(i)\|_2 \, \|\mathbf{v}_R^{(r_{\text{fine}, R})}(i+1)\|_2}
$$

$$
D_{\text{macro}}(i) = 1 - \cos\!\left(\mathbf{v}_L^{(r_{\text{macro}})}(i), \; \mathbf{v}_R^{(r_{\text{macro}})}(i+1)\right)
$$

因两侧向量已单位化，点积即余弦相似度 $\cos(\cdot, \cdot) \in [-1, 1]$，故 $D_{\text{fine}}(i), D_{\text{macro}}(i) \in [0, 2]$（`0` 表示语义完全一致，`1` 表示正交无关，`2` 表示语义完全相反）。

#### 第三步：无监督结构起始信号与粘连胶水信号

仅靠语义散度无法区分“因新章节导致的语义跳变”与“因但书反义词导致的语义跳变”，因此引入两项无监督分段函数信号：

$$
S_{\text{onset}}(i+1) = \begin{cases} 1.00, & \text{role}(u_{i+1}) = \text{h1} \text{（一级章标题，如 ARTICLE / 第X章）} \\ 0.90, & \text{role}(u_{i+1}) = \text{item\_header} \text{ 且 } \text{role}(u_i) \neq \text{h1} \text{（独立子条款头）} \\ 0.15, & \text{role}(u_{i+1}) = \text{item\_header} \text{ 且 } \text{role}(u_i) = \text{h1} \text{（紧跟章标题的首条）} \\ 0, & \text{其余正文或普通单元} \end{cases}
$$

$$
S_{\text{bind}}(i, i+1) = \begin{cases} 1.35, & \text{role}(u_{i+1}) = \text{proviso} \text{ 或 } u_{i+1} \text{ 含句中强但书触发词} \\ 1.20, & \text{role}(u_i) = \text{code\_block} \text{ 且 } \text{role}(u_{i+1}) = \text{code\_block} \\ 0.95, & \text{role}(u_i) \in \{\text{item\_header}, \text{body}\} \text{ 且 } \text{role}(u_{i+1}) = \text{code\_block} \\ 0.85, & u_{i+1} \text{ 匹配续接模式（如 （一）、(a)、其中、注意 等）} \\ 0.50, & \text{role}(u_i) = \text{rule} \text{ 且 } \text{role}(u_{i+1}) = \text{rule} \text{（连续同构规则行）} \\ 0, & \text{其余情形} \end{cases}
$$

#### 第四步：边界能量、MAD（Median Absolute Deviation，中位数绝对偏差）动态红线与长度保护裁决

将语义散度与结构信号合成每条切缝的**边界能量** $E(i)$，并在整篇文档的 $N-1$ 个边界能量上计算抗异常值干扰的**动态切分红线** $\tau$：

$$
E(i) = \lambda D_{\text{fine}}(i) + (1 - \lambda) D_{\text{macro}}(i) + \gamma S_{\text{onset}}(i+1) - \eta S_{\text{bind}}(i, i+1)
$$

$$
\text{MAD}(E) = \text{median}\Big(\big|E - \text{median}(E)\big|\Big), \qquad \hat{\sigma}_{\text{MAD}} = 1.4826 \cdot \text{MAD}(E)
$$

$$
\tau = \max\Big(E_{\text{floor}}, \; \text{median}(E) + k \cdot \hat{\sigma}_{\text{MAD}}\Big)
$$

其中一致化常数 $1.4826$ 并非拍脑袋拍出来的经验数，而是由标准正态分布 $\mathcal{N}(0, \sigma^2)$ 严格推导而来：正态变量落在 $[-0.6745\sigma, +0.6745\sigma]$ 内的概率恰好为 $50\%$（即上四分位点 $\Phi^{-1}(0.75) \approx 0.67449$），故 $\text{MAD} \approx 0.67449\,\sigma$，反解即得 $\hat{\sigma}_{\text{MAD}} = \frac{1}{\Phi^{-1}(0.75)}\text{MAD} \approx 1.4826\,\text{MAD}$。

最终下刀切分与超长兜底遵循两条硬规则：

- **切分触发条件**：当且仅当“$u_{i+1}$ 触发硬章节起始（`h1`，或非紧跟 `h1` 的 `item_header`）”**或**“$E(i) > \tau$ 且 $(i, i+1)$ 不属于受保护原子对（连续代码块或 $u_{i+1}$ 为但书）”时，在 $(i \mid i+1)$ 处切开。
- **弹性上限切块规则**：单个切块默认字符上限为 $L_{\max} = 900$ 字符；但当下一句恰好是受保护的但书或连续代码块时，字符上限自动弹性放宽至 $1.6 \cdot L_{\max} = 1440$ 字符，避免单纯为了卡字数把但书从主句旁硬生生截断。

#### 阶段一全参数计算、物理量与作用总表

| 参数符号（源码名） | 怎么算（精确计算式 / 判定规则） | 描述了什么量（取值范围与单位） | 在算法中的作用与极端失效后果 |
| --- | --- | --- | --- |
| $\text{role}(u_j)$（`roles[j]`） | 零金标 6 级优先级双语正则瀑布匹配（`h1` → `item_header` → `proviso` → `code_block` → `rule` → `body`），辅以句中但书二次补扫 | 原子句的话语结构角色类别（6 选 1 离散标签，无量纲） | 驱动标题门控硬截断、$S_{\text{onset}}/S_{\text{bind}}$ 赋值以及 `parent_of`/`proviso_of` 作用域边自动连线；若漏判无编号标题或隐式但书则会削弱保护覆盖率 |
| $\mathbf{e}_j$（`unit_vecs[j]`） | 编码器对单句 $u_j$ 编码一次并做 $L_2$ 归一化：$\mathbf{z}_j / \|\mathbf{z}_j\|_2$ | 单位超球面上的单句语义方向向量（$d$ 维无量纲，$\|\mathbf{e}_j\|_2=1$） | 作为 `Late-Pooling` 的复用底座，将神经网络编码复杂度从滑窗重复编码降为 $O(N)$ |
| $r_{\text{fine}}, r_{\text{fine}, L}$（`fine_radius`） | 默认 $r_{\text{fine}}=1$；当 $u_i$ 为但书或续接句时左侧扩至 $r_{\text{fine}, L}=2$ | 微尺度单侧最大回看/前看句数（正整数，单位：句） | 敏锐捕捉紧邻两句的主题突转，并在但书位置向左多拉一句以锚定主条款语义 |
| $r_{\text{macro}}$（`macro_radius`） | 固定默认 $3$（受标题门控实时截断为 $s^* \le 3$） | 宏尺度单侧最大感受野半径（正整数，单位：句） | 捕捉段落级主题一致性，防止段内某句局部措辞跳跃触发误切 |
| $\rho$（`decay`） | 默认 $0.65$，距锚点 $s$ 步的权重为 $\rho^s$（$s=0,1,2,3$ 对应 $1, 0.65, 0.4225, 0.2746$） | 空间距离指数衰减系数（$(0,1)$ 无量纲） | 保证越靠近候选切缝的句子话语权越大；若 $\rho \to 1$ 会稀释边界锐度，若 $\rho \to 0$ 则退化为单句盲比 |
| $\mathbf{v}_L, \mathbf{v}_R$ | 按 $\rho^s$ 加权求和有效门控窗内 $\mathbf{e}_j$ 后再除以自身 $L_2$ 模长 | 候选切缝左侧/右侧的定向语义质心向量（$d$ 维单位向量） | 实现左右严格零重叠语义表征，彻底根除传统对称滑窗在标题处的语义涂抹 |
| $D_{\text{fine}}(i), D_{\text{macro}}(i)$ | $1 - \mathbf{v}_L \cdot \mathbf{v}_R$（对微/宏两组左右定向向量分别计算） | 切缝两侧语义方向偏离度（余弦散度，$[0, 2]$ 无量纲） | 量化局部与段落两级语义断层；值越大说明两侧主题越无关 |
| $\lambda$（`lambda_fine`） | 默认 $0.60$；语义总散度为 $\lambda D_{\text{fine}} + (1-\lambda) D_{\text{macro}}$ | 微尺度与宏尺度散度的凸组合权重（$[0,1]$ 无量纲） | 平衡边界定位精度与抗抖动能力；若 $\lambda=1$ 易在过渡句误切，若 $\lambda=0$ 则边界定位变钝 |
| $S_{\text{onset}}(i+1)$ | 分段函数：`h1` 取 `1.00`，独立 `item_header` 取 `0.90`，紧跟 `h1` 的 `item_header` 取 `0.15`，其余 `0` | 第 $i+1$ 句作为新作用域起点的结构先验强度（$\{0, 0.15, 0.9, 1.0\}$ 无量纲） | 显式告知新章节/新条款开始；对紧跟 `h1` 的首条降权至 `0.15`，避免把章标题孤立成 1 行空块 |
| $\gamma$（`gamma_struct`） | 默认 $0.45$，乘在 $S_{\text{onset}}(i+1)$ 之前（正号推高能量） | 结构起始信号的线性放大权重（无量纲实数） | 放大章节/条款标题处的切缝能量，确保即使相邻两条款词汇相近也能干净切开 |
| $S_{\text{bind}}(i, i+1)$ | 分段函数：但书 `1.35`、连续代码 `1.20`、正文接代码 `0.95`、续接项 `0.85`、规则行 `0.50`、其余 `0` | 相邻两句在法律/逻辑上的不可拆分粘连强度（$[0, 1.35]$ 无量纲） | 识别绝不能被劈开的逻辑连体句（尤其是用词反义的但书与主句） |
| $\eta$（`eta_bind`） | 默认 $0.35$，乘在 $S_{\text{bind}}(i, i+1)$ 之前（负号拉低能量） | 结构粘连信号的惩罚扣减权重（无量纲实数） | 抵消但书反义词引起的虚假高散度；若 $\eta=0$，但书会被语义切分精准劈断 |
| $E(i)$ | $\lambda D_{\text{fine}}(i) + (1-\lambda) D_{\text{macro}}(i) + \gamma S_{\text{onset}}(i+1) - \eta S_{\text{bind}}(i, i+1)$ | 综合语义与结构先验后的候选切缝裂痕总能量（无量纲实数） | 统一衡量切缝“该切程度”的标量判据，大于 $\tau$ 即倾向切开 |
| $\text{MAD}(E), \hat{\sigma}_{\text{MAD}}$ | $\text{median}(|E - \text{median}(E)|)$ 及 $1.4826 \cdot \text{MAD}(E)$ | 全篇切缝能量波动的鲁棒离散度与等效标准差（$\ge 0$ 无量纲） | 替代传统均值+标准差，避免少数超高标题峰值拉偏整篇文档的离散度估计 |
| $k$（`mad_k`） | 默认 $1.15$，用于构造 $\text{median}(E) + k \cdot \hat{\sigma}_{\text{MAD}}$ | 高于中位数多少倍鲁棒标准差才算真断点的灵敏度系数（无量纲） | 控制切分粒度；过大（如 `5.0`）会把整份合同粘成巨块，过小（如 `0.2`）会碎片化过切 |
| $E_{\text{floor}}$（`energy_floor`） | 默认 $0.38$，作为 $\tau$ 的绝对下界截断 | 切分红线的最低安全地板（无量纲实数） | 保护同构规则/条款列表不被微小随机波动硬切出伪断点 |
| $\tau$ | $\max(E_{\text{floor}}, \; \text{median}(E) + k \cdot 1.4826 \cdot \text{MAD}(E))$ | 整篇文档的自适应切分红线阈值（$\ge 0.38$ 无量纲） | 随文档内部语义波动自动抬高门槛，同时受地板保护，替代死板的 80% 固定分位数 |
| $L_{\max}$（`max_chunk_chars`） | 默认 `900` 字符；遇受保护但书/连续代码时自动放宽为 $1.6 L_{\max} = 1440$ | 单个切块允许的最大字符容量（正整数，单位：字符） | 防止无标题长段撑爆检索编码器窗口，同时通过 $1.6\times$ 弹性帽避免截断尾部但书 |

> **四问讲透**：这两组算子给切分器装上了“无污染定向显微镜 + 结构红绿灯 + 抗异常红线”，专门在**不依赖任何人工金标**的前提下精准识别“该切的新条款”与“绝不能切的但书”。

1. **为什么这么设计，如果不这么做会怎样？（反面推演）**：
   - **为什么绑定项前用减号 `-` 而起始项前用加号 `+`**：起始符意味着新作用域开启，必须推高裂痕能量；但书虽然在语词上常出现“除外、不得”等与主句语义相反的词（导致余弦散度 $D_{\text{fine}}$ 偏高），却在法律效力上死死隶属于前一句，因此必须用减号强力拉低裂痕能量。
   - **为什么用中位数 + MAD（Median Absolute Deviation，中位数绝对偏差）而不是固定 80% 分位数**：固定 80% 分位数意味着无论文本有没有真正换题，都要强行砍掉最高的 20% 切缝；而在长篇同构列表里，哪怕所有 $E(i)$ 都在 `0.05–0.15` 之间，80% 分位数照样切出大量伪断点。反之，若把 $\eta = 0$（去掉但书胶水）或把 $k$ 拉到 `5.0`，前者会在反义但书前精准下刀人为制造 SSB（Silent Scope-Breaking，静默作用域破坏），后者会把整份合同粘成几千字巨块导致向量糊化。
2. **它到底解决了什么问题？**：
   - 精准根治传统对称滑窗的三大顽疾：标题处语义涂抹（跨界污染降至 `0.0%`）、但书与主句被拦腰劈断、以及每移动一句就把 3 句拼接重编码造成的 $3\times$ 以上神经网络推理浪费。
3. **生活类比**：
   - 传统 80% 分位数切分像一台死板的裁纸机，哪怕送进来的是一整张不可分割的支票，它也要挑最弱的地方硬剪两刀；而带 $E_{\text{floor}}$ 保底和但书胶水项的 AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）像一位老练的法务助理——见到新章节号干脆利落翻页，见到“但是……除外”立刻掏出回形针把两句话别在同一页纸上。
4. **三级完整数值手算（从单句向量一直算到最终切分裁决）**：
   - **手算 A：用 2 维单位向量手算 `Late-Pooling` 与定向余弦散度 $D_{\text{fine}}$**
     - 设相邻 4 句的单位句向量分别为：旧条款正文 $\mathbf{e}_0=(1.0, 0.0)$、旧条款尾句 $\mathbf{e}_1=(0.8, 0.6)$、新条款标题 `Section 4.2` $\mathbf{e}_2=(0.0, 1.0)$、新条款正文 $\mathbf{e}_3=(-0.6, 0.8)$（四者模长均为 `1.0`）。现考察切缝 $(1 \mid 2)$，取微尺度半径 $r_{\text{fine}}=1$、衰减系数 $\rho=0.65$：
     - 左侧向量 $\mathbf{v}_L^{(1)}(1)$（锚点 $1$ 向左看 $j=0$，因 $u_1$ 不是标题允许采样）：$\tilde{\mathbf{v}}_L = \mathbf{e}_1 + 0.65^1 \mathbf{e}_0 = (0.8, 0.6) + (0.65, 0) = (1.45, 0.60)$；模长 $\|\tilde{\mathbf{v}}_L\|_2 = \sqrt{1.45^2 + 0.60^2} = \sqrt{2.4625} \approx 1.5692$；归一化得 $\mathbf{v}_L = (0.9240, 0.3824)$。
     - 右侧向量 $\mathbf{v}_R^{(1)}(2)$（锚点 $2$ 向右看 $j=3$，因 $u_3$ 不是标题允许采样，且绝不向左看 $u_1$）：$\tilde{\mathbf{v}}_R = \mathbf{e}_2 + 0.65^1 \mathbf{e}_3 = (0.0, 1.0) + (-0.39, 0.52) = (-0.39, 1.52)$；模长同样为 $\sqrt{2.4625} \approx 1.5692$；归一化得 $\mathbf{v}_R = (-0.2485, 0.9686)$。
     - 余弦散度：$D_{\text{fine}}(1) = 1 - (0.9240 \times (-0.2485) + 0.3824 \times 0.9686) = 1 - (-0.2296 + 0.3704) = 1 - 0.1407 = \mathbf{0.8593}$（鲜明跃迁）。而反过来考察旧条款内部切缝 $(0 \mid 1)$ 时，右锚点 $u_1$ 试图向右采样 $u_2$，因 $\text{role}(u_2)=\text{item\_header}$ 立刻触发**各向异性门控硬截断**（$s_R^*(1)=0$），直接返回 $\mathbf{v}_R^{(1)}(1)=\mathbf{e}_1=(0.8,0.6)$，新标题 `Section 4.2` 零渗入旧条款！
   - **手算 B：从 5 条切缝能量数组手算动态红线 $\tau$**
     - 设某合同片段算出的 5 条切缝能量为 $E = [-0.11, \; 0.12, \; 0.18, \; 0.24, \; 0.89]$：
     - 第 1 步（取中位数）：排好序后居中值为 $\text{median}(E) = 0.18$（极端高值 `0.89` 完全拉不动它）。
     - 第 2 步（算绝对偏差并排序）：$|E - 0.18| = [0.29, \; 0.06, \; 0.00, \; 0.06, \; 0.71]$，排序得 $[0.00, \; 0.06, \; 0.06, \; 0.29, \; 0.71]$。
     - 第 3 步（取中位数得 MAD（Median Absolute Deviation，中位数绝对偏差）并换算标准差）：$\text{MAD}(E) = 0.06$，$\hat{\sigma}_{\text{MAD}} = 1.4826 \times 0.06 = 0.0890$。
     - 第 4 步（叠加安全地板得红线）：$\text{median}(E) + 1.15 \times 0.0890 = 0.18 + 0.1023 = 0.2823$；与地板 $E_{\text{floor}}=0.38$ 取大，得 $\tau = \max(0.38, 0.2823) = \mathbf{0.38}$。若换作波动更大的长合同 $E' = [0.15, 0.30, 0.35, 0.45, 0.95]$，同理算得 $\text{median}=0.35, \text{MAD}=0.10, \hat{\sigma}_{\text{MAD}}=0.1483$，于是 $\tau = \max(0.38, 0.35 + 1.15 \times 0.1483) = \mathbf{0.5205}$（红线自动抬升以抑制高噪误切）。
   - **手算 C：三类典型切缝的能量 $E(i)$ 对比验证**（设当前合同动态红线 $\tau = 0.42$，默认权重 $\lambda=0.60, \gamma=0.45, \eta=0.35$）：

| 对比场景 | 输入参数值 | 逐项代入计算过程 | 最终 $E(i)$ | 与红线 $\tau = 0.42$ 比较与工程直觉 |
| --- | --- | --- | ---: | --- |
| 场景 A（新条款切换：`Section 4.1` 尾 → `Section 4.2` 标题） | $D_{\text{fine}}=0.50, D_{\text{macro}}=0.45, S_{\text{onset}}=0.90, S_{\text{bind}}=0$ | $0.60\times 0.50 + 0.40\times 0.45 + 0.45\times 0.90 - 0.35\times 0 = 0.30 + 0.18 + 0.405 - 0$ | `0.885` | `0.885 > 0.42` → **精准切开**；新条款独立成块且零跨界涂抹 |
| 场景 B（主句接但书：解约主句 → `Provided, however` 锁定期例外） | $D_{\text{fine}}=0.40, D_{\text{macro}}=0.30, S_{\text{onset}}=0, S_{\text{bind}}=1.35$ | $0.60\times 0.40 + 0.40\times 0.30 + 0.45\times 0 - 0.35\times 1.35 = 0.24 + 0.12 - 0.4725$ | `-0.1125` | `-0.1125 < 0.42` → **牢牢粘连不切**；反义但书被胶水项护住，同时写入 `proviso_of` 依赖边 |
| 场景 C（同构规则清单：连续两行格式相近的合规参数行） | $D_{\text{fine}}=0.10, D_{\text{macro}}=0.075, S_{\text{onset}}=0, S_{\text{bind}}=0.50$ | $0.60\times 0.10 + 0.40\times 0.075 + 0 - 0.35\times 0.50 = 0.06 + 0.03 - 0.175$ | `-0.085` | `-0.085 < 0.38`（低于底线 $E_{\text{floor}}$）→ **拒绝伪断点**，保护清单完整 |

---

### 3.2 衔接阶段：父锚点注入与双路混合检索（BM25 + 稠密向量 + RRF 融合）

切分完成后，每个切块 $c$ 携带着由阶段一自动抽提的父条款头 $p$（`parent_header`）与作用域边进入检索引擎。如果直接拿切块正文建索引，当某块因超长切分或跨段丢失了条款头时，检索器就会变成“睁眼瞎”。因此检索环节先做**父锚点上下文注入**（若 $p$ 非空且未出现在 $c$ 正文中，则用换行拼接为索引文本 $\tilde{c} = p \oplus \text{换行} \oplus c$），再通过**稠密语义 + 稀疏词法双路召回并用 RRF（Reciprocal Rank Fusion，倒数秩融合）汇总**：

$$
s_{\text{dense}}(Q, c) = \mathbf{e}_Q^\top \mathbf{e}_{\tilde{c}} \in [-1, 1]
$$

$$
\text{IDF}(t) = \ln\!\left(\frac{N_{\text{doc}} - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right)
$$

$$
s_{\text{BM25}}(Q, c) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{\text{tf}(t, \tilde{c}) \cdot (k_1 + 1)}{\text{tf}(t, \tilde{c}) + k_1 \cdot \Big(1 - b + b \cdot \frac{|\tilde{c}|}{\text{avgdl}}\Big)}
$$

$$
s_{\text{RRF}}(c) = \frac{1}{k_{\text{RRF}} + \text{rank}_{\text{dense}}(c)} + \mathbb{I}\big[s_{\text{BM25}}(Q, c) > 0\big] \cdot \frac{1}{k_{\text{RRF}} + \text{rank}_{\text{BM25}}(c)}
$$

#### 衔接阶段全参数计算、物理量与作用总表

| 参数符号（源码名） | 怎么算（精确计算式 / 规则） | 描述了什么量（取值范围与单位） | 在算法中的作用与极端失效后果 |
| --- | --- | --- | --- |
| $s_{\text{dense}}(Q, c)$ | $L_2$ 归一化查询向量 $\mathbf{e}_Q$（`BGE` 侧自动加检索前缀）与块向量 $\mathbf{e}_{\tilde{c}}$ 的内积 | 语义空间余弦相似度（$[-1, 1]$ 无量纲） | 捕捉同义改写（如“提前解约”匹配 `early termination`），弥补纯字面匹配漏召 |
| $\text{IDF}(t)$ | $\ln\!\big(\frac{N_{\text{doc}} - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\big)$，$N_{\text{doc}}$ 为总块数，$\text{df}(t)$ 为含词元 $t$ 的块数 | 词元 $t$ 的稀缺度权重（$>0$ 无量纲，越罕见越大） | 给“锁定期 / Section 4.1”等精确法律专词赋高权重，压低“的 / shall / the”等高频虚词 |
| $\text{tf}(t, \tilde{c}), |\tilde{c}|, \text{avgdl}$ | 词元 $t$ 在块 $\tilde{c}$ 中的出现次数、块总词元数、全库所有块的平均词元数 | 词频与文档长度量（非负整数 / 实数，单位：词元数） | 衡量词条在当前块中的局部密度，并提供长度归一化基准 |
| $k_1$（`BM25.k1`） | 默认 $1.5$，位于词频饱和项分子 $(k_1+1)$ 与分母系数 | 词频饱和斜率参数（正实数无量纲） | 防止同一词重复刷屏无限拉高得分；$k_1=0$ 时退化为只看词“出没出现”的布尔匹配 |
| $b$（`BM25.b`） | 默认 $0.75$，控制长度比 $|\tilde{c}| / \text{avgdl}$ 对分母的缩放力度 | 块长归一化强度（$[0, 1]$ 无量纲） | 惩罚靠篇幅长堆砌关键词的冗长块；但当 $b=0.75$ 遇到极短标题块时，分母过小会反常抬高短块得分（正是第四章 Stage A 观测到偏差的数学根源） |
| $k_{\text{RRF}}$（`k_rrf`） | 默认 $60$，加在两路名次 $\text{rank} \in \{1, 2, \dots, \text{recall\_k}\}$ 的分母上 | 排名倒数融合平滑常数（正整数无量纲） | 压缩头部名次差距（第 1 名 `1/61` vs 第 2 名 `1/62`），优先奖励两路同时命中的“共识块”而非单路独大 |
| `recall_k` / `top_k` | 默认每路各取前 `20` 个候选块融合，最终按 $s_{\text{RRF}}$ 降序（同分看 $s_{\text{dense}}$）输出前 `5` 块 | 初召回候选池容量 / 精排输出块数（正整数，单位：块） | 控制送入下一阶段压缩器的上下文广度与噪声比例 |

> **四问讲透（为何混合融合且为何短块会拉偏 BM25（Best Matching 25，词频-逆文档频率稀疏检索算法））**：稠密检索懂意思却容易漏掉精确条款编号，BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）认编号极准却对长度极其敏感；RRF（Reciprocal Rank Fusion，倒数秩融合）不直接把量纲完全不同的两套分数相加，而是只看名次倒数，天然免疫量纲失衡。

- **对比手算验证（BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）短块偏向与 RRF（Reciprocal Rank Fusion，倒数秩融合）双路共识）**：
  - 设全库有 $N_{\text{doc}}=100$ 块、平均块长 $\text{avgdl}=80$ 词元，专词 `"lock-in"` 出现在 $\text{df}=4$ 块中，先算 IDF（Inverse Document Frequency，逆文档频率）：$\text{IDF} = \ln\!\big(\frac{100 - 4 + 0.5}{4 + 0.5} + 1\big) = \ln(22.4444) \approx \mathbf{3.1110}$。
  - **正常完整条款块 A**（$|\tilde{c}_A|=80$，出现 `2` 次）：长度缩放项 $1.5 \times (1 - 0.75 + 0.75 \times \frac{80}{80}) = 1.50$，得分 $s_{\text{BM25}}(A) = 3.1110 \times \frac{2 \times 2.5}{2 + 1.50} = \mathbf{4.4443}$。
  - **极短残片标题块 B**（$|\tilde{c}_B|=16$，仅出现 `1` 次）：长度缩放项骤缩至 $1.5 \times (0.25 + 0.75 \times \frac{16}{80}) = 0.60$，得分 $s_{\text{BM25}}(B) = 3.1110 \times \frac{1 \times 2.5}{1 + 0.60} = \mathbf{4.8610}$——**仅出现 1 次的短块反而击败了出现 2 次的完整条款！**（这用一行算术就解释了第四章 Stage A 的检索误差来源。）
  - 再看 RRF（Reciprocal Rank Fusion，倒数秩融合）（$k_{\text{RRF}}=60$）：若块 X 在稠密排第 `2`、BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）排第 `3`（且得分 $>0$），得 $s_{\text{RRF}}(X) = \frac{1}{62} + \frac{1}{63} = 0.01613 + 0.01587 = \mathbf{0.03200}$；而仅稠密排第 `1`、稀疏零命中的块 Y 仅得 $\frac{1}{61} + 0 = \mathbf{0.01639}$——双路共识块 X 以近 2 倍优势胜出。

---

### 3.3 阶段二：`ScopeRF-MIC` 感受野联合条件互信息与双向原子闭包

召回前 $K$ 个文本块后，先展平为有序候选原子句集合（若某块的父标题不在正文内，自动在块首注入一条虚拟父锚点单元，并把阶段一的 `parent_of` 与 `proviso_of` 边映射到全局句索引）。随后进入核心关口：**如何在只保留 30%–45% 字符的严苛预算下，剔除废话却绝不误删父标题与但书？**

整个压缩过程分为**四步递进算子**：

#### 第一步：基于轻量自回归语言模型的词元级条件熵与互信息计算

将用户问题 $Q$ 切分为 $M$ 个词元 $(q_1, q_2, \dots, q_M)$，用轻量 SLM（Small Language Model，小语言模型，如 `Qwen2.5-0.5B`）做一次前向推理，取每步真实词元的对数概率并除以 $\ln 2 \approx 0.6931$ 换算为以 `bits`（比特）为单位的平均词元 NLL（Negative Log-Likelihood，负对数似然）：

$$
H(Q) = -\frac{1}{M - 1} \sum_{t=2}^{M} \log_2 P_{\text{SLM}}(q_t \mid q_{1:t-1}) = \frac{1}{\ln 2} \cdot \left(-\frac{1}{M - 1} \sum_{t=2}^{M} \ln P_{\text{SLM}}(q_t \mid q_{1:t-1})\right)
$$

$$
H(Q \mid u) = -\frac{1}{M} \sum_{t=1}^{M} \log_2 P_{\text{SLM}}\big(q_t \mid \text{prefix}(u), \; q_{1:t-1}\big)
$$

$$
I(Q; u) = \max\Big(0, \; H(Q) - H(Q \mid u)\Big)
$$

其中 $\text{prefix}(u)$ 为固定提示模板 `"Context:\n{u}\n\nQuestion:\n"`。不给任何资料时从第 2 个词元起算平均困惑度得 $H(Q)$；把候选句 $u$ 放进前缀后，对问题 $Q$ 的全部 $M$ 个词元算残余困惑度得 $H(Q \mid u)$；两者之差截断到非负即单句条件 MI（Mutual Information，互信息）$I(Q; u)$。

#### 第二步：感受野联合评估与双模式基础收益 $g(u)$

单句但书常常惜字如金（例如 `"Provided, however, not during the 12-month Lock-in Period."`），通篇不出现问句里的核心名词。因此按模式计算每个候选句的**基础收益** $g(u)$：O

- **模式 1（独立 SLM（Small Language Model，小语言模型）模式）**：从 `parent_of` 边取出上位父条款头 $\text{anchor}(u)$，把 `"{anchor(u)}\n{u}"` 拼接后送入同一公式算出联合互信息 $I\big(Q; \text{anchor}(u) \cup u\big)$，按权重 $w_{\text{rf}} = 0.55$ 融合，再叠加带底噪门槛的硬约束与但书保护项：

$$
I_{\text{RF}}(Q; u) = \begin{cases} (1 - w_{\text{rf}}) I(Q; u) + w_{\text{rf}} I\big(Q; \text{anchor}(u) \cup u\big), & \text{anchor}(u) \neq \emptyset \text{ 且 } \text{anchor}(u) \neq u \\ I(Q; u), & \text{否则} \end{cases}
$$

$$
s_1(u) = I_{\text{RF}}(Q; u) + \alpha \cdot \mathbb{I}\big[\text{constr}(u) \land I(Q; u) > \theta_c\big]
$$

$$
g_{\text{SLM}}(u) = s_1(u) + \delta \cdot \mathbb{I}\big[\text{proviso}(u) \land s_1(u) > \theta_p\big]
$$

- **模式 2（免训练外挂外部剪枝器模式，如 `Provence+ScopeRF`）**：`Provence` 将 `(Q, 6 句滑窗上下文)` 送入交叉编码器，输出每个词元的保留概率 $p_{\text{keep}}(w_j) = \text{softmax}(\mathbf{z}_j)_1 \in [0, 1]$，按字符偏移对落入句子 $u$ 内的词元集合 $T(u)$ 取均值得到句级保留概率 $p_{\text{ext}}(u \mid Q)$，再叠加同一加性保护项：

$$
p_{\text{ext}}(u \mid Q) = \frac{1}{|T(u)|} \sum_{j \in T(u)} p_{\text{keep}}(w_j), \qquad s_1^{\text{ext}}(u) = p_{\text{ext}}(u \mid Q) + \alpha \cdot \mathbb{I}\big[\text{constr}(u) \land p_{\text{ext}}(u \mid Q) > 0.05\big]
$$

$$
g_{\text{ext}}(u) = s_1^{\text{ext}}(u) + \delta \cdot \mathbb{I}\big[\text{proviso}(u) \land s_1^{\text{ext}}(u) > 0.05\big]
$$

#### 第三步：子模去冗余惩罚与长度缓和边际效用

给定已选句子集合 $S$，每轮贪心选择下一条候选句时，先算它与 $S$ 的词元重叠率 $\text{Overlap}(u, S)$，再结合亚线性长度折算因子算出**边际效用** $\text{Utility}(u \mid S)$：

$$
\text{Overlap}(u, S) = \frac{\big|\text{Tok}(u) \cap \text{Tok}(S)\big|}{\max\big(|\text{Tok}(u)|, \; 1\big)} \in [0, 1]
$$

$$
\text{Utility}(u \mid S) = \frac{g(u) - \beta \cdot \text{Overlap}(u, S)}{\max\big(\text{len}(u)^{\kappa}, \; 1\big)}
$$

#### 第四步：总字符预算、双向原子闭包束与预算优雅降级

总字符预算设为 $B = \max\big(80, \; \lfloor r \cdot L_{\text{raw}} \rfloor\big)$（$L_{\text{raw}}$ 为检索召回拼接后的总字符数，`80` 为防空安全下界）。一旦候选句 $u$ 参评，算法并非只检查 $u$ 自己的字数，而是构造其**未入围的双向原子闭包束**：

$$
\mathcal{A}_{\text{scope}}(u) = \Big(\{u\} \cup \{\text{parent}(u)\} \cup \text{provisos}(u) \cup \{\text{main}(u)\}\Big) \setminus S
$$

$$
C\big(\mathcal{A}_{\text{scope}}(u)\big) = \sum_{b \in \mathcal{A}_{\text{scope}}(u)} \big(\text{len}(b) + 1\big)
$$

- **预算校验与优雅降级**：若当前已用字符 $C_{\text{used}} + C(\mathcal{A}_{\text{scope}}(u)) \le B$，则整束合格参与竞选；若超预算且闭包束成员数 $> 2$，则尝试优雅回退为仅保留“自身 + 父标题”的精简束 $\mathcal{A}_{\text{trim}}(u) = (\{u\} \cup \{\text{parent}(u)\}) \setminus S$，若仍超预算则跳过该候选。每轮挑出 $\text{Utility}(u \mid S)$ 最高的可行束整束并入 $S$；最后按**原文出现顺序**重新排列 $S$ 输出，确保法律行文连贯。

#### 阶段二全参数计算、物理量与作用总表

| 参数符号（源码名） | 怎么算（精确计算式 / 判定规则） | 描述了什么量（取值范围与单位） | 在算法中的作用与极端失效后果 |
| --- | --- | --- | --- |
| $H(Q)$ | $-\frac{1}{M-1}\sum_{t=2}^{M}\log_2 P_{\text{SLM}}(q_t \mid q_{1:t-1})$（经缓存只算 1 次） | 无上下文时对问题 $Q$ 的平均词元不确定度（$\ge 0$，单位：`bits`） | 确立信息增益的基准零点，衡量问题自身有多难猜 |
| $H(Q \mid u)$ | $-\frac{1}{M}\sum_{t=1}^{M}\log_2 P_{\text{SLM}}(q_t \mid \text{prefix}(u), q_{1:t-1})$ | 读完候选句 $u$ 后对问题 $Q$ 的残余困惑度（$\ge 0$，单位：`bits`） | 衡量句子 $u$ 解答问题的直接帮助程度；越小说明越直击要害 |
| $I(Q; u)$ | $\max(0, \; H(Q) - H(Q \mid u))$ | 候选句 $u$ 为问题 $Q$ 消除的信息不确定量（$\ge 0$，单位：`bits`） | 剔除“自身生僻高熵却与问题无关”的干扰条款 |
| $\text{anchor}(u)$ | 由阶段一 `parent_of` 边查得的父条款头（若块内缺失则自动注入虚拟父头） | 候选句所属上位作用域标题文本（字符串） | 为缺主语的子句与但书补全管辖语境 |
| $w_{\text{rf}}$（`rf_joint_weight`） | 默认 $0.55$，线性融合单句 $I(Q; u)$ 与联合 $I(Q; \text{anchor}(u)\cup u)$ | 上位感受野联合信息的融合权重（$[0, 1]$ 无量纲） | 防止缺少问题关键词的短但书被低估；若 $w_{\text{rf}}=0$，短但书易在排序阶段落选 |
| $I_{\text{RF}}(Q; u)$ | $(1 - w_{\text{rf}})I(Q; u) + w_{\text{rf}}I(Q; \text{anchor}(u)\cup u)$ | 结合上位条款头后的感受野联合互信息（$\ge 0$，单位：`bits`） | 让压缩器站在“父标题+本句”的完整语境下评估每句话的真实解题价值 |
| $p_{\text{ext}}(u \mid Q)$ | 外部剪枝器对句内词元保留概率 $\text{softmax}(\mathbf{z}_j)_1$ 取算术平均 | 外挂神经剪枝器给出的句级保留概率（$[0, 1]$ 无量纲概率） | 实现免训练接入 ICLR 2025 `Provence` 等外部 SOTA（State of the Art，当前国际最先进水平）剪枝器 |
| $\text{constr}(u), \text{proviso}(u)$ | 双语正则检测是否含禁止/否定/期限/金额/百分比约束，或是否属但书例外句 | 布尔逻辑指示量（$\{0, 1\}$ 无量纲） | 标记影响法律真值极性的高危关键句 |
| $\alpha, \theta_c$（`constraint_bonus`） | 默认 $\alpha = 0.18$；SLM（Small Language Model，小语言模型）模式需 $I(Q;u) > 0.02$，外挂模式需 $p_{\text{ext}} > 0.05$ | 硬约束保护加分值与底噪触发门槛（与主分同量纲） | 在同等相关性下优先保住含数字/期限/否定的条款；但外挂模式下固定加分过高会误抬干扰段（见第四章负结果） |
| $\delta, \theta_p$（`proviso_bonus`） | 默认 $\delta = 0.14$；需当前中间分 $s_1(u) > 0.05$ 才触发 | 但书例外保护加分值与底噪触发门槛（与主分同量纲） | 提升真实但书的排序优先级，降低漏保风险 |
| $g(u)$ | $I_{\text{RF}}(Q; u)$ 或 $p_{\text{ext}}(u \mid Q)$ 叠加上述过门槛后的保护项 | 候选句未扣冗余前的基础价值得分（实数） | 统一封装独立与外挂两套打分后端，供下游子模优化直接消费 |
| $r, B$（`budget_ratio`） | $B = \max(80, \lfloor r \cdot L_{\text{raw}} \rfloor)$，默认 $r = 0.45$（保留 45% 字符） | 目标保留比例（$(0,1]$）与最大字符预算上限（整数，单位：字符） | 严格锁死压缩后上下文长度与下游大模型推理加速比 |
| $\text{Overlap}(u, S)$ | $|\text{Tok}(u) \cap \text{Tok}(S)| / \max(|\text{Tok}(u)|, 1)$，由双语分词器生成词元集合 | 候选句与已选集合的词面重复度（$[0, 1]$ 无量纲比例） | 刻画信息边际收益递减特性，识别车轱辘重复废话 |
| $\beta$（`redundancy_penalty`） | 默认 $0.25$，乘以 $\text{Overlap}(u, S)$ 后从 $g(u)$ 中扣除 | 子模去冗余惩罚强度（非负实数无量纲） | 避免同一条信息占满预算；若 $\beta=0$ 会把多句同义废话全留下来，若 $\beta$ 过大则会误杀合法的同术语但书 |
| $\kappa$（长度缓和指数） | 源码固定 $\kappa = 0.15$，分母为 $\max(\text{len}(u)^{0.15}, 1)$ | 亚线性字符长度折算指数（$(0, 1)$ 无量纲） | 温和抑制超长啰嗦句（`50` 字分母 `1.80`，`300` 字分母 `2.35`）；若设 $\kappa=1.0$ 会极端偏袒 10 字残片，若设 $\kappa=0$ 则放任冗长废话霸占预算 |
| $\mathcal{A}_{\text{scope}}(u)$ | 选主句拉父头+绑定但书，选但书反拉主句+父头，再剔除已在 $S$ 中的句子 | 保持法律真值闭合的不可拆分句子索引集合（集合，代价按字符计） | 从算法结构上消灭孤儿条款与 SSB（Silent Scope-Breaking，静默作用域破坏） |

> **四问讲透**：这套压缩算子同时解决两件事——用**感受野联合互信息**看清缺少主语的短句价值，再用**双向原子闭包束**强制把“父标题—主条款—但书”绑定成不可拆散的预算整体。

1. **为什么这么设计，如果不这么做会怎样？（反面推演）**：
   - **为什么融合 $w_{\text{rf}} = 0.55$ 的父锚点联合互信息**：法律合同里的子句和但书经常惜字如金（例如 `Provided, however, not during the initial 12-month Lock-in Period.`），通篇不出现 `terminate` 或 `Section 4.1` 这类问题关键词。若设 $w_{\text{rf}} = 0$，孤立打分 $I(Q; u)$ 会严重低估它，导致还没轮到它就被预算淘汰。
   - **反面推演（极端参数灾难）**：如果关掉双向闭包 $\mathcal{A}_{\text{scope}}(u)$（即退化为 `IsolatedMI`），在 `r = 45%` 压缩预算下，实测真实 `LegalBench-RAG` 的 SCR（Scope-Closure Rate，作用域闭合率）会从 `71.4%` 暴跌至 `21.4%`，作用域安全率直接跌到 **`0.0%`**！另一方面，如果把加性保护项 $\alpha=0.18, \delta=0.14$（合计 `+0.32`）盲目加到 `[0, 1]` 概率尺度的外部剪枝器上（且仅用 `0.05` 低门槛），在强干扰多段文本里就会把低分干扰但书抬高越线——这正是第四章实测中诚实捕获的负结果根源。
2. **它到底解决了什么问题？**：
   - 解决了“高熵无关术语霸占预算”、“短但书因缺主语被错杀”以及“只留主干删掉父标题/但书导致极性反转”三大压缩致命病灶，同时通过统一打分接口支持免训练外挂 ICLR 2025 的 `Provence`。
3. **生活类比**：
   - 传统孤立删句就像为了给行李箱减重，把“降落伞背带”和“开伞拉环”分别称重打分，觉得拉环太小不起眼就扔了；`ScopeRF-MIC` 则是给“背带 + 伞包 + 拉环”套上同一个真空压缩袋——要么整包带上，要么整包不带，绝不拆散救命组合。
4. **两级完整数值手算（从词元概率一直算到最终效用）**：
   - **手算 A：从 4 个问题词元的预测概率手算 $H(Q) \to H(Q \mid u) \to I \to I_{\text{RF}} \to g \to \text{Utility}$**
     - 设问题 $Q$ 包含 4 个待预测词元（如 `"Can party terminate early"`）：
     - ① 无上下文时，小模型预测这 4 个词元的概率为 $(0.0625, 0.125, 0.03125, 0.0625)$（即 $2^{-4}, 2^{-3}, 2^{-5}, 2^{-4}$），负对数分别是 $(4, 3, 5, 4)$，故 $H(Q) = \frac{4+3+5+4}{4} = \mathbf{4.00\text{ bits}}$。
     - ② 仅给孤立但书 $u_{\text{prov}}$（`"Provided, however, not during the 12-month Lock-in Period."`，长 `58` 字符、含 `10` 个词元）：因不含 `"terminate"`，4 词元概率仅微升至 $(0.125, 0.125, 0.0625, 0.125)$，负对数为 $(3, 3, 4, 3)$，故 $H(Q \mid u_{\text{prov}}) = \frac{3+3+4+3}{4} = \mathbf{3.25\text{ bits}}$，孤立互信息仅 $I(Q; u_{\text{prov}}) = \max(0, 4.00 - 3.25) = \mathbf{0.75\text{ bits}}$。
     - ③ 拼上父标题 $\text{anchor}(u_{\text{prov}}) = \text{"Section 4.1 Termination for Convenience"}$ 后，小模型一眼看到 `"Termination"`，4 词元概率跃升至 $(0.25, 0.25, 0.25, 0.25)$，负对数为 $(2, 2, 2, 2)$，故 $H(Q \mid \text{anchor}\cup u_{\text{prov}}) = \mathbf{2.00\text{ bits}}$，联合互信息跃升至 $I(Q; \text{anchor}\cup u_{\text{prov}}) = 4.00 - 2.00 = \mathbf{2.00\text{ bits}}$。
     - ④ 融合计算（$w_{\text{rf}}=0.55$）：$I_{\text{RF}} = 0.45 \times 0.75 + 0.55 \times 2.00 = 0.3375 + 1.1000 = \mathbf{1.4375\text{ bits}}$（比孤立分几乎翻倍！）。
     - ⑤ 保护加分：含期限/否定约束且 $0.75 > 0.02 \implies s_1 = 1.4375 + 0.18 = 1.6175$；属但书且 $1.6175 > 0.05 \implies g_{\text{SLM}} = 1.6175 + 0.14 = \mathbf{1.7575\text{ bits}}$。
     - ⑥ 去冗余与长度折算：设已选集合 $S$ 与 $u_{\text{prov}}$ 重叠了 2 个词元（$\text{Overlap} = 2/10 = 0.20$），长度折算分母 $58^{0.15} = 1.8387$，最终边际效用 $\text{Utility} = \frac{1.7575 - 0.25 \times 0.20}{1.8387} = \frac{1.7075}{1.8387} = \mathbf{0.9286}$！
   - **手算 B：三类典型候选句的效用与入围动作对比**（默认参数 $\beta=0.25, \kappa=0.15$）：

| 对比场景 | 输入参数值 | 逐项代入计算过程 | 最终效用与入围动作 | 工程直觉（为什么合理） |
| --- | --- | --- | --- | --- |
| 场景 A（无关高熵生僻定义句） | $H(u)=6.1, I(Q;u)=0.05, I_{\text{RF}}=0.06, \text{Overlap}=0, \text{len}=120$ | $g(u)=0.06$（无约束加分）；$120^{0.15}=2.0506$；$\text{Utility} = (0.06 - 0) / 2.0506$ | `0.0293` → **果断淘汰** | 绝对熵高达 `6.1 bits` 会骗过传统熵剪枝，但联合 MI（Mutual Information，互信息）一眼识破其无助于解题 |
| 场景 B（`Section 4.1` 主句 + 绑定 12 个月锁定期但书） | 主句 $I=1.45, I_{\text{RF}}=1.58, \alpha=0.18, \text{Overlap}=0, \text{len}=110$ | 主句 $g=1.58+0.18=1.76$；$110^{0.15}=2.0240$；$\text{Utility} = 1.76 / 2.0240$；命中后触发 $\mathcal{A}_{\text{scope}}$ 原子并入父标题与但书 | `0.8696` → **整束原子保留** | 即使但书孤立互信息仅 `0.61`，借助联合评估与原子闭包，用极小字符代价彻底阻止结论反转 |
| 场景 C（与已选主句高度同义的车轱辘重复句） | $g(u)=1.00, \text{Overlap}=9/10=0.90, \text{len}=100$ | $100^{0.15}=1.9953$；$\text{Utility} = (1.00 - 0.25\times 0.90) / 1.9953 = 0.775 / 1.9953$ | `0.3884` → **降权靠后** | 词元重叠度高达 `90%` 被子模惩罚扣去 `0.225`，为新信息但书腾出宝贵字符预算 |

---

### 3.4 易混辨析：为什么“高绝对熵”绝不等于“高有用信息”？

很多初学者容易把香农信息论里的绝对熵、条件熵和互信息混为一谈。下面通过独立公式与顶层对照表一次性划清四者的本质边界：

$$
I(Q; u) \;=\; H(Q) - H(Q \mid u) \;\le\; H(Q), \qquad \text{而绝对熵 } H(u) \text{ 与用户问题 } Q \text{ 完全无关}
$$

| 概念 | 数学记号 | 物理含义 | 在法律 RAG（Retrieval-Augmented Generation，检索增强生成）压缩中的实测表现 | 生活类比 |
| --- | :---: | --- | --- | --- |
| 绝对熵 | $H(u)$ | 句子自身有多“出人意料”（生僻词或乱码最高） | 容易留下无关生僻条款，沙盒实测证据留存暴跌至 `23.1%`，作用域安全仅 `15.4%` | 课本里最冷僻的古诗，背下来却根本不考 |
| 条件熵 | $H(Q \mid u)$ | 读完句子 $u$ 之后，对问题 $Q$ **还剩下多少**困惑 | 数值越低，说明 $u$ 越能直接解答问题 $Q$ | 翻完参考法条后心里残余的疑惑 |
| 孤立互信息 | $I(Q; u)$ | 仅凭单句 $u$ 为问题 $Q$ 消除的困惑量 | 能抓中主句，但常丢父条款头，真实基准 SCR（Scope-Closure Rate，作用域闭合率）跌至 `21.4%` | 只撕下法条中间半句话带进考场 |
| 感受野联合互信息 | $I_{\text{RF}}(Q; u)$ | 连同上位锚点一起评估的信息增益 + 双向原子闭包 | 守住父标题与但书，SCR（Scope-Closure Rate，作用域闭合率）跃升至 `71.4%–100%` | 连带章节标题与但书整条完整剪贴 |

---

### 3.5 评测指标与端到端裁判怎么算（让第四章实测数字全部可手算核验）

为了让下一章的 RTX 5080 实测数据彻底透明，这里一并给出切分质量、压缩作用域安全与端到端法律裁判的精确定义公式：

$$
\text{SCR} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \frac{|\text{命中父标题}(q)|}{|\text{必选父标题}(q)|}, \qquad \text{ESR} = \frac{1}{|\mathcal{Q}_{\text{prov}}|} \sum_{q \in \mathcal{Q}_{\text{prov}}} \frac{|\text{命中但书}(q)|}{|\text{必选但书}(q)|}
$$

$$
\text{ScopeSafe} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathbb{I}\Big[\text{证据全留}(q) \land \text{父标题全留}(q) \land \text{但书全留}(q) \land \text{硬约束全留}(q)\Big]
$$

$$
\text{PFR} = \frac{\big|\{i \in \mathcal{D}_{\text{base-ok}} : \hat{y}_{\text{comp}}(i) \neq y^*(i)\}\big|}{\big|\mathcal{D}_{\text{base-ok}}\big|}, \qquad \hat{y} = \arg\max_{c \in \{\text{A}, \text{B}, \text{C}\}} \text{logit}_{\text{judge}}(c \mid \text{prompt})
$$

| 指标名称 | 精确计算方式 | 描述的物理 / 统计量（范围与方向） | 在研究评估中的核心作用 |
| --- | --- | --- | --- |
| 跨度完整率（`Span_Integrity_Rate`） | 保持在同一切块内的必连单元对（主句—但书、连续代码、续接项）数 ÷ 全部必连单元对总数 | 原子逻辑单元不被切碎的比例（$[0, 1]$，越高越好） | 检验切分器是否把但书或代码块拦腰劈断 |
| 跨界污染率（`Contamination_Rate`） | 含多个标题或将前条款正文与后条款新标题混在同一块内的切块数 ÷ 总切块数 | 切块被邻近条款串味污染的比例（$[0, 1]$，越低越好） | 直接量化各向异性门控消除标题跨界涂抹的效果 |
| SCR（Scope-Closure Rate，作用域闭合率） | 对每个域内问题计算压缩后保留的必选父条款头比例，再对全部问题取均值 | 上位管辖标题的留存完整度（$[0, 1]$，越高越好） | 衡量压缩器是否制造了缺少管辖范围的“孤儿条款” |
| ESR（Exception Survival Rate，但书与例外条款留存率） | 仅针对含但书/例外的问题，计算压缩后保留的必选但书比例并取均值 | 法律真值反转开关（但书）的存活率（$[0, 1]$，越高越好） | 直接度量压缩阶段是否误删了 `Provided, however` / `但……除外` |
| 作用域安全率（`Scope_Safe_Rate`） | 仅当某题的证据、父标题、但书与硬约束 **4 项全部 100% 留存** 时记 `1`，否则记 `0`，全集取均值 | 最严苛的“全要素零遗漏”达标率（$[0, 1]$，越高越好） | 防止靠某一项高分掩盖致命短板，是合规安全底线指标 |
| PFR（Polarity-Flip Rate，压缩致真值极性反转率） | 在全量不压缩时裁判已答对的样本子集 $\mathcal{D}_{\text{base-ok}}$ 中，经压缩后裁判改判答错的占比 | **单纯由压缩引起的致命结论翻转概率**（$[0, 1]$，越低越好） | 剔除大模型自身能力不足的干扰，精准捕捉 SSB（Silent Scope-Breaking，静默作用域破坏）导致的真值翻车 |
| 确定性首词元法律裁判 $\hat{y}$ | 用 XML `<context>` 隔离输入，直接比较 `Qwen3-4B` 末位 logits 在 `A`（蕴含）/ `B`（矛盾）/ `C`（未提及）三字母上的最大值 | 零采样随机性的确定性三分类预测标签 | 彻底消除生成式采样温度波动与冗余思考耗时，保证每次复现结果严格一致 |

---

## 四、 RTX 5080 单卡全链路实证与科学因果归因

讲完抽象算法，回到最硬核的检验标准：**在真实公开法律基准与真实神经模型上，这些机制究竟带来了多大收益、又付出了什么代价？**

### 4.1 实验架构与显存预算（单卡 16 GB 零 OOM 复现）

整套实验在 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统）环境中的 **NVIDIA GeForce RTX 5080 Laptop GPU（16 GB 显存）** 上开启 BF16（Brain Floating Point 16-bit，脑浮点 16 位精度）与**三阶段顺序显存卸载**完成（跑完一阶段立即清空显存再加载下一阶段），全程峰值 VRAM（Video Random Access Memory，显卡显存）控制在 52% 以内：

| 执行阶段 | 装载神经模型（BF16（Brain Floating Point 16-bit，脑浮点 16 位精度）） | 核心验证任务 | 实测峰值 VRAM（Video Random Access Memory，显卡显存） | 阶段耗时 |
| --- | --- | --- | ---: | ---: |
| **Stage A（切分与检索）** | `BAAI/bge-base-en-v1.5` | `LegalBench-RAG` 切分质量、跨界污染与 RRF（Reciprocal Rank Fusion，倒数秩融合）检索 | `528.6 MB` | `34.12 s` |
| **Stage B（作用域压缩）** | `Qwen/Qwen2.5-0.5B` + `naver/provence-reranker-debertav3-v1` | `Legal Sandbox EN` 帕累托曲线（$r \in \{0.30, 0.45, 0.60\}$）与 `LegalBench-RAG` 压缩对比 | `2,113.2 MB` | `84.15 s` |
| **Stage C（端到端裁判）** | `Qwen/Qwen3-4B` | `ContractNLI` 48 题多段强干扰法律裁判准确率与 PFR（Polarity-Flip Rate，压缩致真值极性反转率）审计 | `8,274.0 MB` | `32.22 s` |

### 4.2 核心实证图表与关键对比总览

下方两张高清图表直接由实测 JSON 生成（采用统一 Gemini 视觉色板），分别呈现 Stage B 真实基准压缩对比，以及合并后的 Stage A 切分质量与 Stage C 端到端法律裁判审计：

![Stage B：真实 LegalBench-RAG GPU 压缩对比（r=45%，RTX 5080）](../deliverables/figures/fig1_legalbench_gpu_compression.png)

![Stage A 与 Stage C：BGE-base 切分质量及 ContractNLI 端到端 Qwen3-4B 精度与 PFR 审计](../deliverables/figures/fig2_chunking_and_pfr.png)

### 4.3 实验现象背后的科学因果归因表

> **实验现象背后的科学因果**：逐项将 RTX 5080 实测数字映射回抽象算法机制与底层统计规律，同时正面交代已知代价与负结果边界。

| 观测到的实验现象（RTX 5080 实测数字） | 背后的核心算法机制 | 底层物理 / 统计因果解释 | 诚实代价或适用边界 |
| --- | --- | --- | --- |
| **Stage A 切分（`LegalBench-RAG`）**：`AMRF(LP)` 跨度完整率 `79.8%`（vs `SymSemantic` `49.5%`、`FixedChar` `11.9%`），严格边界 F1 `20.5%`（vs `5.1%` / `5.8%`），跨界污染 `0.0%`，耗时 `2.47 s` vs `11.75 s`（快 **`4.76×`**），无监督抽提 `86` 条但书边 | 各向异性左门控截断 + 但书强胶水绑定 + `Late-Pooling` 单次编码 | 消除了对称滑窗在标题处共享句子引发的语义涂抹，且把神经网络编码复杂度锁定在 $O(N)$，避免了滑窗长串重复推理 | 当前依赖双语正则识别角色，面对无编号隐式结构时仍有漏检；且 Stage A 中 `AMRF+Hybrid` 检索 `Hit@5`（`11.7%`）暂低于 `SymSemantic`（`17.5%`），需校正稀疏检索对短标题块的长度归一化 |
| **Stage B 压缩（真实 `LegalBench-RAG`，保留预算 `r=45%`）**：`Provence+ScopeRF` 相比原版 `Provence (ICLR 2025)`，证据留存 `35.1% → 42.3%`（`+7.2%`），SCR（Scope-Closure Rate，作用域闭合率）`39.3% → 71.4%`（`+32.1%`），ESR（Exception Survival Rate，但书与例外条款留存率）`40.0% → 80.0%`（**`2.0×`**），作用域安全 `7.1% → 28.6%`（**`4.0×`**） | 外部概率打分器抽象 + 双向原子闭包束 $\mathcal{A}_{\text{scope}}(u)$ | 原版 `Provence` 的交叉编码剪枝头天然偏爱与问句词面高度重合的主句，给短小父标题与反义但书打低分；外挂原子闭包束用极小字符代价将其强制拉回 | 真实公开基准长合同跨度长、检索阶段尚未全部召回所有上位锚点，导致绝对作用域安全上限仍受上游召回制约 |
| **Stage B 压缩（`Legal Sandbox EN`，`r=30%–60%`）**：`r=45%` 下 `AbsEntropy` 作用域安全仅 `15.4%`，`Provence` 仅 `23.1%`，`IsolatedMI` 为 `69.2%`，而 `ScopeRF-MIC` 与 `Provence+ScopeRF` 在全部三档预算均达 **`100.0%`**（外挂延迟仅增 `1.9 ms`） | 感受野联合条件 MI（Mutual Information，互信息）+ 预算内原子闭包 | 在结构清晰的双语协议中，绝对熵会掉进“高熵生僻词陷阱”，而联合互信息与原子闭包能以极低延迟实现零孤儿条款 | 沙盒样本结构规范度高于野生长合同，需与真实基准结果联合解读，避免过度乐观 |
| **Stage C 端到端裁判（`ContractNLI`，`Qwen3-4B`）**：`ScopeRF-MIC` 准确率 **`64.6%`**（反超全量 `NoCompression` 的 `58.3%` 达 `+6.3%`），PFR（Polarity-Flip Rate，压缩致真值极性反转率）`10.7%`（较 `IsolatedMI` 的 `14.3%` 降幅 `25%`，较 `AbsEntropy` 的 `21.4%` 降半），裁判延迟由 `142.4 ms` 降至 `84.5 ms`（**`1.69×`** 加速） | 条件互信息剔除无关干扰段 + 双向闭包护住限定语 | 裁去近 `58%` 商业干扰条款后，既缩短了自注意力计算长度，又缓解了下游 LLM（Large Language Model，大语言模型）的“长上下文注意力稀释”，实现“更短且更准” | 独立 `ScopeRF-MIC` 在 Stage C 压缩耗时 `359.5 ms`（因需调用小模型逐句算联合熵），总延迟仍可通过批处理并行进一步压低 |
| **Stage C 诚实负结果边界（强干扰多段 NLI（Natural Language Inference，自然语言推理））**：`Provence+ScopeRF` 准确率为 `60.4%`（低于原版 `Provence` 的 `64.6%`），PFR（Polarity-Flip Rate，压缩致真值极性反转率）升至 `17.9%`（原版为 `7.1%`） | 外挂模式下叠加的固定加性偏置（`+0.18` 约束 / `+0.14` 但书） | 当输入混入大量包含 `shall not` / `provided` 的**无关干扰条款**时，固定加性偏置会把 `Provence` 原本打低分的干扰但书（如 `0.15 + 0.32 = 0.47`）人为抬高到超过真实主句，挤占了宝贵预算 | **下一阶段首要改进点**：废除无门槛固定加性偏置，升级为“主句相关性置信度门控的乘性加权”，仅在主句高置信命中时触发闭合 |

---

### 4.4 真实端到端抢救案例剖析（`ContractNLI` 样本 `cnli_036`）

为了直观验证“作用域闭合如何拯救一次致命的合规误判”，下面对照真实测试样本 `cnli_036` 在不同压缩机制下的因果流转：

1. **输入假设与真实法律标签**：待判定命题为 *“Receiving Party may share some Confidential Information with some third-parties...”*，真实法律结论为 `contradiction`（协议第 4 条明令要求严格保密，禁止向第三方共享）。输入上下文由 1 段真实保密协议条款与 3 段商业干扰条款拼接而成。
2. **切分构图阶段**：`AMRFChunker` 在零金标前提下识别出 `Section 2. Governing Clause and Exceptions` 为父条款头，并将第 4 条严格保密义务与结尾的 `but in no case...` 强限定短语通过 `parent_of` 与 `proviso_of` 边牢牢绑定。
3. **压缩分岔与裁判反转**：在只保留 `45%` 字符的压力预算下：
   - **`IsolatedMI`（无闭包）**：逐句算分时留下了若干带 `Confidential Information` 字面的干扰句，却裁掉了严格保密限定作用域；下游 `Qwen3-4B` 据此输出 `entailment`（**发生致命极性反转：把“禁止共享”错判成“允许共享”**）。
   - **`ScopeRF-MIC`（有闭包）**：命中保密主干条款后原子锁入上位条款头与限定语，下游 `Qwen3-4B` 准确判定 `contradiction`，且单题裁判耗时比全量输入快了 **`1.69×`**（同样成功抢救了禁止复制样本 `cnli_037`）。

---

## 五、 深度反思与下一阶段演进桥梁

回到开篇的全局主线，本阶段已验证了“以统一局部感受野作用域图打通切分与压缩”的可行性，但面向顶会级通用论文（目标会议：ACL / EMNLP / SIGIR），仍须诚实直面三处局限并推进定向突破：

1. **外挂概率剪枝器的置信度门控升级（直击 Stage C 负结果）**：将原外挂模式的固定加性偏置替换为乘性门控增益 $g_{\text{gated}}(u) = p_{\text{ext}}(u) \cdot \big(1 + \eta_{\text{gate}} \cdot \mathbb{I}[p_{\text{main}}(u) > \tau_{\text{gate}}]\big)$。其中 $p_{\text{ext}}(u) \in [0, 1]$ 为外部剪枝器对当前句的原始保留概率，$p_{\text{main}}(u) \in [0, 1]$ 为该但书所依附主条款（由 `proviso_of` 边查得）的外部保留概率，$\tau_{\text{gate}}$ 为主条款高置信命中门槛（如 `0.50`），$\eta_{\text{gate}}$ 为乘性增益倍率（如 `0.25`）。作用在于：只有当主条款本身被高置信判定与问题相关时才按比例放大其绑定但书，且低分干扰句（如 $p_{\text{ext}}=0.15$）即使放行也只微增而绝不会反客为主。
2. **从正则启发式走向轻量语义角色识别 + 检索长度校正**：用少量标注微调轻量句级角色分类器增强双语正则，覆盖无编号或跨段隐式例外；同步修复混合检索 RRF（Reciprocal Rank Fusion，倒数秩融合）中稀疏检索引擎对短条款标题的长度归一化偏差。
3. **扩大统计样本量与跨领域抽象**：将 Stage C 极性反转审计从 48 题扩展至全量 `ContractNLI` 检验统计显著性，并将法律“条款—主干—但书”抽象为通用**条件作用域图**，横向评测医疗临床指南禁忌（`MIRAGE`）与金融财报前提约束（`FinanceBench`）。

---

## 六、 源码导航索引（实现细节下沉至编程文件）

> 为保持本文档专注于“科学原理、抽象算法思想与实验洞察”的清晰演说，具体的类字段定义、张量维度处理与逐行实现细节均保留在对应源码文件中，可按需对照查阅与复现：

| 核心算法环节 | 对应源码文件 | 重点模块导读 |
| --- | --- | --- |
| 显式作用域图数据结构 | [`models.py`](../src/scoperf/models.py) | `ScopeEdge`（`parent_of` / `proviso_of`）、`ReceptiveFieldMetadata`、`Chunk` 数据模型定义 |
| 阶段一：各向异性多尺度切分 | [`amrf_chunker.py`](../src/scoperf/chunking/amrf_chunker.py) | 无监督角色识别、`Late-Pooling` 定向感受野计算、边界能量与 MAD（Median Absolute Deviation，中位数绝对偏差）阈值裁决 |
| 衔接阶段：父锚点注入与双路检索 | [`hybrid_rrf.py`](../src/scoperf/retrieval/hybrid_rrf.py) / [`local_offline.py`](../src/scoperf/backends/local_offline.py) | 父条款头上下文拼接、Okapi BM25（Best Matching 25，词频-逆文档频率稀疏检索算法）打分与 RRF（Reciprocal Rank Fusion，倒数秩融合）汇总 |
| 阶段二：作用域闭合压缩与外挂 | [`scope_rf_mic.py`](../src/scoperf/compression/scope_rf_mic.py) | 联合条件 MI（Mutual Information，互信息）评估、外部 `Provence` 接口适配、`_closure_bundle` 双向原子闭包与预算优雅降级 |
| 评测指标与单卡 16GB 神经后端 | [`metrics.py`](../src/scoperf/benchmark/metrics.py) / [`gpu_neural.py`](../src/scoperf/backends/gpu_neural.py) | 切分/检索/压缩（SCR（Scope-Closure Rate，作用域闭合率）、ESR（Exception Survival Rate，但书与例外条款留存率）等）指标公式，及 `bge-base`、`Qwen2.5-0.5B`、`Provence`、`Qwen3-4B` 裁判实现 |
| 全链路实验与 Gemini 图表/PPT 构建 | [`run_gpu_week2_week3.py`](../scripts/run_gpu_week2_week3.py) / [`build_mechanism_ppt.py`](../scripts/build_mechanism_ppt.py) | RTX 5080 三阶段顺序卸载复现脚本与消费 [`DESIGN.md`](../DESIGN.md) 的 Gemini 图表/PPT 生成器 |

### 一键复现速查

```bash
# 1. 运行全套单元测试（验证零回归与外部剪枝器静默作用域破坏修复）
python -m unittest discover -s tests -v

# 2. 复现单卡 RTX 5080 16GB GPU 全量三阶段实验（需在 CUDA 12.8+ 环境执行，约 2.5 分钟）
python scripts/run_gpu_week2_week3.py

# 3. 基于实测 JSON 重新生成 3 张 Gemini 风格高清图表与 13 页零基础机制 PPTX
python scripts/build_mechanism_ppt.py
```
