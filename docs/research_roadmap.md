# ScopeRF-RAG 科研规划与顶会投稿路线图（v2.0）

## 摘要与核心叙事主线

**全局科研总目标**：面向 **ACL / EMNLP / NAACL（Main 或 Findings 长文，2–4 个月周期）**，系统揭示并解决检索增强生成在“高约束、非单调规范性文档”中的隐蔽失效模式——**静默作用域破坏**，提出一套领域无关的统一作用域局部感受野框架 **ScopeRF-RAG**，并在法律、医疗、金融、技术规范四大高约束领域及通用开放域对照基准上完成可复现、具统计显著性的实证验证。

**上阶段（Phase 1 + v2.0 形式化修补）的成果与遗留缺口**：在第一阶段，我们在单张 16 GB 显存的 RTX 5080 Laptop 显卡上跑通了法律合同原型的全链路实验，验证了无监督切分与作用域闭合的核心增益，但也暴露出三项若直接冲顶会必遭审稿人质疑的硬伤：（1）原版切分与构图重度依赖法律领域正则规则，跨行业迁移困难；（2）原版压缩器对外部剪枝器沿用了固定加性偏置，在多段强干扰合同中把无关噪声句硬抬进预算，导致外挂模型准确率反降与极性反转恶化；（3）原版实验仅覆盖法律单领域、单小模型且样本量偏小，缺乏跨领域与跨块引用的系统验证。

**本阶段（Phase 2，未来 12 周）的核心命题与抽象方法**：我们刚刚完成了算法内核的 v2.0 形式化升级——用领域无关的**条件作用域图**与可插拔轻量神经解析器替代手工正则，用**香农留存自信息统一量纲 + 自适应相关性置信度门控 + 双路闭包束预算子模贪心**彻底修补外挂负结果并打通 1-hop 跨块引用闭合。接下来 12 周将围绕“**现象量化 → 神经作用域蒸馏与零样本迁移 → 4+1 跨领域多基线大表 → 多模型极性审计与论文成稿**”四步推进，将项目打磨为具备顶会录用竞争力的完整研究工作。

---

## 术语对照

| 缩写 | 英文全称 | 中文译名 | 核心作用说明 |
|---|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成 | 先从外部知识库检索相关文档片段，再交由大语言模型生成答案的范式 |
| SSB | Silent Scope-Breaking | 静默作用域破坏 | 切分或压缩保留了主干规则却误删父级限定头、但书、禁忌或跨块引用，导致结论流畅但真值极性反转 |
| CSG | Conditional Scope Graph | 条件作用域图 | 领域无关的文档逻辑依赖图，统一刻画层级父子、限定反转与跨块引用三类关系 |
| AMRF | Anisotropic Multi-Scale Receptive Field | 各向异性多尺度局部感受野 | 用非重叠双尺度定向窗口与连续概率偏置实现条款零串味切分的入库算法 |
| MIC | Mutual Information Compression | 条件互信息压缩 | 基于查询条件下的不确定性下降量来筛选最“解惑”句子的信息论压缩方法 |
| SCR | Scope-Closure Rate | 作用域父闭合率 | 保留的证据句中，同时完整保留其上位章节/主语限定头的比例 |
| ESR | Exception/Qualifier Survival Rate | 但书与限定留存率 | 存在反转例外、禁忌症或免责声明的样本中，该关键限定句未被误删的比例 |
| PFR | Polarity-Flip Rate | 压缩致真值极性反转率 | 全量输入时大模型原本答对，但经上下文压缩后结论真值完全反转的样本占比（越低越好） |
| LODO | Leave-One-Domain-Out | 留一领域零样本迁移评测 | 在三个领域数据上训练解析器，直接在从未见过的第四个领域上测试泛化能力 |
| MAD | Median Absolute Deviation | 中位数绝对偏差 | 衡量一组数值离散程度的抗极值统计量，比标准差更能抵抗少数异常峰值干扰 |
| RRF | Reciprocal Rank Fusion | 倒数秩融合 | 按多路检索结果的排名倒数加权合并的融合算法，无需校准不同检索器的打分尺度 |
| SLM | Small Language Model | 轻量级小语言模型 | 参数量在 0.5B–1.5B 左右的小模型，用于低延迟计算条件互信息或特征编码 |
| NLI | Natural Language Inference | 自然语言推理 | 判定前提文本对假设命题属于蕴含、矛盾还是中立的经典任务，适合量化结论极性反转 |
| OOD | Out-of-Distribution | 域外分布样本 | 超出文档覆盖范围的拒答查询，或训练阶段从未出现过的新行业文本 |

---

## 一、 顶会定位、国际前沿查重与不可替代的学术主张

要从工程原型跃升为 **ACL / EMNLP / NAACL（Main 或 Findings）** 顶会论文，必须先回答审稿人的第一个核心问题：**现有 2024–2026 年的 SOTA（State-of-the-Art，国际最先进基线）究竟漏掉了什么？**

### 1.1 2024–2026 年前沿工作查重与缺口定位

现有研究把“入库切分”和“推理压缩”拆成两条互不通信的流水线，表 1 总结了代表性工作在高约束规范文档上的真实缺口。

| 代表工作 | 所属环节与出处 | 核心思想 | 在高约束规范文档上的真实短板 |
| :--- | :--- | :--- | :--- |
| `Late Chunking` | 切分（Jina, 2024/2025） | 先整篇长上下文编码，再按边界池化句向量 | 缓解了代词指代漂移，但未向下游压缩器暴露显式作用域拓扑结构 |
| `LumberChunker` | 切分（EMNLP 2024 Findings） | 迭代调用大模型识别长叙事文本的主题转折点 | 面向小说叙事，推理成本高，且无法识别“语义相近但效力反转”的但书边界 |
| `Meta-Chunking` | 切分（2024/2025） | 利用小模型困惑度与边际采样判定切分点 | 仅依赖局部自回归不确定性，容易在嵌套条款和跨块引用处劈裂逻辑单元 |
| `LLMLingua-2` | 压缩（ACL 2024） | 蒸馏词级分类器在词元粒度逐词删减 | 词级删减极易裁掉字数极短但决定真值极性的否定词、禁忌词和例外引导词 |
| `EXIT` | 压缩（ACL 2025） | 以“文档+查询”为条件并行做句级相关性抽取 | 逐句独立决策，不感知跨句与跨块的作用域闭合依赖，紧预算下易产生孤儿断言 |
| `Provence` | 重排+压缩（ICLR 2025） | 在 DeBERTa-v3 重排器上加剪枝头，零额外开销联合重排与删句 | 通用问答极强且速度快，但缺乏作用域图闭合约束，高频触发 SSB（Silent Scope-Breaking，静默作用域破坏） |
| **ScopeRF-RAG（本研究）** | **切分—压缩统一框架** | **领域无关条件作用域图 + 置信度门控闭包束子模压缩** | **打通入库结构图与推理闭包约束，既可独立运行，又可免训练外挂修复 `Provence` / `EXIT` / `LLMLingua-2`** |

### 1.2 论文统一叙事与三大可证伪学术主张

为避免审稿人将论文误判为“切分模块 + 压缩模块的松散拼盘”，全文严格收束为**单一科学命题**：*RAG（Retrieval-Augmented Generation，检索增强生成）流水线的结构失明是导致高约束规范文档发生 SSB（Silent Scope-Breaking，静默作用域破坏）的根本原因，而统一的条件作用域图契约能够以极低成本从机制上根治该缺陷。*

拟定论文工作标题候选：

- `When Compression Flips the Truth: Scope-Preserving Receptive Fields Against Silent Scope-Breaking in Normative RAG`
- `ScopeRF-RAG: Bridging Indexing and Compression via Conditional Scope Graphs for Faithfulness in High-Constraint RAG`

全文围绕以下 **三个可量化证伪的主张** 组织实验：

1. **Claim 1（现象发现与诊断）**：在法律、医疗、金融、技术规范四类非单调规范文档中，主流神经压缩器（`LLMLingua-2`、`EXIT`、`Provence`）在 50% 左右压缩率下虽然词面覆盖率高、回答流畅，但普遍存在严重的 **SSB（Silent Scope-Breaking，静默作用域破坏）**，导致多款下游大模型出现显著的 **PFR（Polarity-Flip Rate，压缩致真值极性反转率）** 上升。
2. **Claim 2（领域无关统一机制与跨领域泛化）**：将规范文档抽象为由轻量神经解析器预测的 **CSG（Conditional Scope Graph，条件作用域图）**（涵盖块内层级、限定反转与跨块引用），配合 **AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）** 与 **置信度门控双路子模压缩**，在留一领域零样本迁移下仍能跨四类行业稳定降低极性反转率，且在通用开放域问答上保持无退化。
3. **Claim 3（免训练正交外挂与负结果机理揭示）**：在现有 SOTA 压缩器（`Provence`、`EXIT`、`LLMLingua-2`）之上直接套用 ScopeRF 置信度门控闭包解码层，无需重新训练即可稳定提升 `SCR`（Scope-Closure Rate，作用域父闭合率）、`ESR`（Exception/Qualifier Survival Rate，但书与限定留存率）与端到端准确率；同时从机理上证明，**无门控的固定加性偏置在强干扰场景下会产生反噬，而自适应置信度门控与双路闭包束优化是实现稳定正交增益的必要条件**。

---

## 二、 v2.0 核心算法形式化与科学原理（已完成内核升级）

为了将第一阶段的法律原型升级为可发顶会的通用方法，本阶段已完成底层算法的两项核心形式化升级：第一，用可插拔神经解析器驱动的 **CSG（Conditional Scope Graph，条件作用域图）** 取代脆弱的手工正则；第二，用 **统一比特效用 + 置信度门控 + 双路闭包束子模优化** 取代旧版启发式打分。

### 2.1 领域无关条件作用域图（CSG）抽象与去正则化

不同行业的规范文档表面措辞迥异，但在非单调推理（即一条默认结论会被更具体的例外条件推翻的逻辑体系）上共享完全同构的五类话语角色与三类依赖边，表 2 给出了跨领域映射边界。

| 规范角色 / 依赖边 | 法律合同与合规 | 医疗临床指南与药品说明书 | 金融财报与保险条款 | 技术规范与软件 API |
| :--- | :--- | :--- | :--- | :--- |
| `scope_anchor`（作用域锚点） | 章/条标题（`Section 4.1`） | 适应症与人群标题 | 会计科目与附注标题（`Note 12`） | 协议章节与接口签名（`Section 5.3`） |
| `operative`（主干规则） | 权利或义务主句 | 标准推荐疗法与起始剂量 | 指标口径与基本赔付责任 | 协议默认行为（`MUST`） |
| `qualifier`（限定/反转单元） | 但书与例外（`Provided, however`） | 禁忌症、黑框警告、肾功能减量 | 非经常性剔除、免责条款 | 例外（`EXCEPT`/`UNLESS`）、`DEPRECATED` 警告 |
| `parent_of`（块内父子边） | 条款头管辖正文 | 适应症标题管辖剂量句 | 附注标题管辖口径明细 | 方法签名管辖行为描述 |
| `qualifies`（块内反转边） | 但书限制主干解约权 | 禁忌症推翻标准给药方案 | 免责声明推翻默认理赔 | 线程不安全警告限制并发调用 |
| `refers_to`（跨块引用边） | `Subject to Section 3.1` | `as specified in Table 2` | `per Note 12` | `as defined in Section 5.3` |

在入库切分阶段，**AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）** 不再依赖手工关键词规则，而是接入可插拔的轻量神经解析器（`DeBERTa-v3-small` 或 `ModernBERT`），用解析器输出的连续概率直接驱动边界能量公式：

$$E(i) = \lambda D_{\text{fine}}(i) + (1 - \lambda) D_{\text{macro}}(i) + \gamma P_{\text{onset}}(i+1) - \eta P_{\text{bind}}(i, i+1)$$

$$\tau = \max\Big(E_{\text{floor}}, \; \text{median}(E) + k \cdot 1.4826 \cdot \text{MAD}(E)\Big)$$

下面用“四问讲透公式法”拆解该机制的本质：

- **Q1（它是什么与零幽灵符号）**：$i$ 表示相邻两句 $(u_i, u_{i+1})$ 之间的候选切分缝隙；$E(i)$ 是该缝隙的综合“切分张力”（无量纲实数，越大越该切开）。$D_{\text{fine}}(i) \in [0, 2]$ 与 $D_{\text{macro}}(i) \in [0, 2]$ 分别是在精细半径（前后 1 句）和宏观半径（前后 3 句）上，非重叠左向感受野向量与右向感受野向量的余弦散度（$1 - \cos$），$\lambda = 0.60$ 为微尺度权重。$P_{\text{onset}}(i+1) \in [0, 1]$ 是神经解析器预测下一句属于作用域锚点（新章节/新条目）的概率，$\gamma = 0.45$ 为起始推力系数；$P_{\text{bind}}(i, i+1) \in [0, 1]$ 是解析器预测下一句属于限定反转句或续行子项的粘连概率，$\eta = 0.42$ 为粘连拉力系数。动态阈值 $\tau$ 由整篇文档边界能量的中位数 $\text{median}(E)$ 加上 $k = 1.15$ 倍的稳健离散度 $1.4826 \cdot \text{MAD}(E)$（MAD（Median Absolute Deviation，中位数绝对偏差），常数 $1.4826$ 使正态分布下的中位数绝对偏差与标准差同尺度）决定，并由底线 $E_{\text{floor}} = 0.38$ 托底。
- **Q2（为什么这么设计与反面推演）**：左侧只看历史、右侧只看未来且遇锚点硬截断，是为了防止传统对称滑窗把上一条款尾部混进下一条款标题导致“语义串味”；用连续概率 $P_{\text{onset}}$ 和 $P_{\text{bind}}$ 替代二值正则，是为了让模型跨行业迁移到医学禁忌症和金融附注时不依赖死词表。若去掉粘连扣分项（设 $\eta = 0$），一条语气急转的禁忌症或但书会因与主句语义差异大（$D_{\text{fine}}$ 偏高）而被直接切离主句；若把 $\text{MAD}$ 换成固定 80% 分位数，则面对一整张语义均匀的费率表或剂量表时，算法仍会被迫硬切出 20% 的假断点。
- **Q3（解决什么具体问题）**：在保持 $O(N)$ 单次向量编码延迟池化效率的同时，精准切分跨章节边界、强力保护“主干 + 限定反转”不被劈开，并在切分后一次性输出文档级 **CSG（Conditional Scope Graph，条件作用域图）** 供下游检索与压缩共享。
- **Q4（对比数值手算与类比）**：可以把边界能量想象成“拉链齿之间的张力”——换章处有人用力往外拉（$+\gamma P_{\text{onset}}$），但书处有一枚暗扣把前后两句死死锁在一起（$-\eta P_{\text{bind}}$）。假设整篇文档切分红线 $\tau = 0.42$：
  - **场景 A（医疗指南换节边界：成人标准剂量尾部 → 肾功能调整表标题）**：双尺度语义散度 $0.60 \times 0.45 + 0.40 \times 0.50 = 0.47$，解析器预测下一句为锚点 $P_{\text{onset}} = 0.92$、粘连概率 $P_{\text{bind}} = 0.02$，则 $E(i) = 0.47 + 0.45 \times 0.92 - 0.42 \times 0.02 = 0.876 > 0.42$，精准切开且跨节零污染。
  - **场景 B（同一节内主干与禁忌反转：推荐每日 20 mg → 妊娠期与重度肝损禁用）**：由于词面由“剂量”转向“妊娠禁用”，双尺度语义散度仍高达 $0.44$，但解析器识别出限定反转句给出 $P_{\text{onset}} = 0.03$、$P_{\text{bind}} = 1.18$（含限定强化项），则 $E(i) = 0.44 + 0.45 \times 0.03 - 0.42 \times 1.18 = -0.042 < 0.42$，死死锁在同一文本块内并自动写入 `qualifies` 边。

### 2.2 置信度门控与双路闭包束子模压缩（ScopeRF-MIC v2.0）

在 Phase 1 的强干扰 ContractNLI 实验中，旧版 `Provence + ScopeRF` 曾出现准确率低于原版 `Provence` 的负结果（`60.4%` 对 `64.6%`）。根因在于旧版对带约束词或但书词的句子盲目叠加固定加性奖励（`+0.18` / `+0.14`），导致混入的无关合同片段里大量低分干扰句（原概率 `0.15`）被硬抬至 `0.47` 并反客为主挤出预算。

v2.0 通过三项统一形式化彻底根治了该缺陷：

$$w(u) = \begin{cases} I_{\text{RF}}(Q; u) = (1 - w_{\text{rf}}) I(Q; u) + w_{\text{rf}} I\big(Q; \text{anchor}(u) \cup u\big), & \text{SLM 互信息后端} \\ -\log_2\big(1 - \min(p_{\text{ext}}(u \mid Q), 1 - \epsilon)\big), & \text{外部概率剪枝器后端} \end{cases}$$

$$\tau_{\text{rel}} = \max\Big(\tau_{\text{abs}}, \; \tau_{\text{frac}} \cdot \max_{v \in U} s_0(v)\Big), \qquad \mathcal{B}(u; S) = \begin{cases} \mathcal{A}_{\text{scope}}(u) \setminus S, & s_0(u) \ge \tau_{\text{rel}} \\ \{u\}, & s_0(u) < \tau_{\text{rel}} \end{cases}$$

$$S^* = \arg\max_{S \in \{S_{\text{density}}, \, S_{\text{gain}}\}} F(S), \qquad \Delta F(B \mid S) = \sum_{v \in B} w(v) \cdot \big(1 - \beta \cdot \text{Overlap}(v, S)\big)$$

同样用“四问讲透公式法”说清其数学与物理直觉：

- **Q1（它是什么与零幽灵符号）**：$s_0(u)$ 是候选句 $u$ 的原始无偏相关性分值（SLM（Small Language Model，轻量级小语言模型）模式下为条件互信息比特值，外部剪枝器模式下为保留概率 $p_{\text{ext}}(u \mid Q) \in [0, 1]$）；$w(u) \ge 0$ 是统一折算为“信息比特（bits）”的非负效用权重，截断常数 $\epsilon = 0.02$ 防止 $p = 1$ 时对数溢出；$w_{\text{rf}} = 0.55$ 为父标题联合感受野混合权重。$\tau_{\text{rel}}$ 是自适应置信门限，由绝对底线 $\tau_{\text{abs}}$（概率剪枝器默认 `0.25`，互信息默认 `0.05 bits`）与候选池最高分的相对比例 $\tau_{\text{frac}} = 0.45$ 取较大值决定。$\mathcal{B}(u; S)$ 表示在已选集合 $S$ 下选中 $u$ 所需打包的增量闭包束：当且仅当 $s_0(u) \ge \tau_{\text{rel}}$ 时才展开完整作用域闭包 $\mathcal{A}_{\text{scope}}(u)$（父锚点 + 双向限定反转句 + 可选 1-hop 跨块引用目标），否则退化为单句 $\{u\}$。$\Delta F(B \mid S)$ 是整个闭包束的边际子模增益（$\beta = 0.25$ 惩罚与已选集合词面重叠度 $\text{Overlap}$）；算法并行执行两路贪心——按单位字符性价比 $\Delta F(B \mid S) / \text{cost}(B)$ 选出的 $S_{\text{density}}$ 与按纯边际增益 $\Delta F(B \mid S)$ 选出的 $S_{\text{gain}}$，最后择优输出总效用 $F(S)$ 更高者。
- **Q2（为什么这么设计与反面推演）**：
  - **为什么做香农留存自信息变换**：若直接对概率 $p \in [0, 1]$ 做线性求和，三个中等分干扰句（$0.65 \times 3 = 1.95$）会压过唯一高置信答案（$0.95$）；而 $-\log_2(1 - p)$ 把保留概率还原为严格的信息论自信息比特，高置信答案天然具有指数级区分度。
  - **为什么必须有置信度门控**：如果去掉门控（$\tau_{\text{rel}} = 0$）并保留旧加性偏置，强干扰文档中凡是出现 `shall not` 或 `provided` 的无关条款都会被抬分并拖家带口拉入父标题，直接挤掉真正相关证据。
  - **为什么做双路子模贪心**：预算子模最大化理论（Khuller–Moss–Naor 1999）已证明，单靠“性价比密度贪心”存在无界最坏近似比——因为它会系统性歧视携带必需但书的长闭包束，优先装进短小平庸的干扰句；将密度路与纯增益路取极大值，即可在理论上恢复 $\frac{1}{2}(1 - e^{-1})$ 近似保障，同时在工程上保护长闭包束不被饿死。
- **Q3（解决什么具体问题）**：同时解决了“高干扰场景下外挂剪枝器被噪声劫持”与“紧预算下长闭包束被短平庸句挤出”两大核心痛点，并无缝支持跨块 1-hop 引用闭合。
- **Q4（对比数值手算与类比）**：可以把预算压缩比作“急救箱打包”——只有医生确认高度相关的症状（过了门控 $\tau_{\text{rel}}$），才把“主药 + 说明书标题 + 禁忌警示卡”整盒打包带走；无关路人甲的药盒绝不拆箱占空间。
  - **场景 A（强干扰 ContractNLI 样本，外部剪枝器最高分 $s_{\max} = 0.78$）**：自适应门限 $\tau_{\text{rel}} = \max(0.25, 0.45 \times 0.78) = 0.351$。无关干扰句原分 $p = 0.16 < 0.351$，门控关闭且零加性偏置，权重仅 $-\log_2(1 - 0.16) = 0.25\text{ bits}$ 且不展开闭包；真实目标主句 $p = 0.78 \ge 0.351$，门控打开，权重 $-\log_2(1 - 0.78) = 2.18\text{ bits}$（干扰句的 8.7 倍），直接拉入父标题与禁止但书形成完整原子束。
  - **场景 B（高置信长闭包束 vs. 短中等干扰句）**：目标主句 $p = 0.95$（$4.32\text{ bits}$）加上父头（$0.23\text{ bits}$）和但书（$0.18\text{ bits}$）共 `380` 字符、总效用 `4.73 bits`（密度 `0.0124 bits/char`）；一个无关短标题 $p = 0.65$（$1.51\text{ bits}$）仅 `35` 字符（密度 `0.0431 bits/char`）。纯密度路会先捡短标题，但纯增益路首选 `4.73 bits` 完整证据束并在剩余预算里补选高价值句，最终比较总目标 $F(S_{\text{gain}}) > F(S_{\text{density}})$，完整救回主句与但书。

---

## 三、 跨领域评测基准矩阵（4 高约束领域 + 1 通用无退化对照）

为满足 ACL / EMNLP / NAACL 长文对**跨领域普适性**与**无退化边界**的双重要求，Phase 2 构建表 3 所示的 `4 + 1` 评测体系，彻底告别单领域小样本测试。

| 赛道编号与领域 | 选用公开数据集与规模规划 | 重点检验的作用域结构 | 核心评测指标 |
| :--- | :--- | :--- | :--- |
| **Domain 1：法律与合规** | `LegalBench-RAG` 全 4 子集（`CUAD`、`ContractNLI`、`MAUD`、`PrivacyQA`，各 200–500 问）+ `ContractNLI` 全量 Scope-Stress 测试集（$\ge 300$ 条平衡极性样本） | 嵌套条文头、但书反转、跨条款引用（`Section X.Y`） | Span F1 / $P_k$ / `SCR` / `ESR` / Accuracy / PFR（Polarity-Flip Rate，压缩致真值极性反转率）↓ |
| **Domain 2：医疗临床与药品** | `MIRAGE` / `MedRAG` 临床问答子集 + `ClinicalTrials` 入组排除标准 `NLI` + `FDA DailyMed` 药品说明书禁忌症问答（构建 200+ 高约束测试题） | 适应症标题、禁忌症/黑框警告反转、剂量表跨块引用（`Table 2`） | `SCR` / `ESR` / 临床问答准确率 / 危险禁忌遗漏率与 PFR（Polarity-Flip Rate，压缩致真值极性反转率）↓ |
| **Domain 3：金融财报与隐私条款** | `FinanceBench` 长财报问答 + `PolicyQA` / `PrivacyQA` 隐私合规条款问答（覆盖 200+ 附注与免责样本） | 会计口径标题、非经常性剔除、免责例外、跨附注引用（`Note 12`） | 数值与口径忠实度 / `SCR` / `ESR` / **跨块附注召回率** |
| **Domain 4：技术规范与 API** | `IETF RFC` 规范集（如 HTTP/TLS/OAuth 中大量 `MUST` / `EXCEPT` / `UNLESS` 条款）+ `CodeRAG` / `API` 安全边界文档（构建 150–200 条协议合规判定题） | 协议章节头、废弃警告（`DEPRECATED`）、线程安全例外、跨章节引用 | 协议合规判定准确率 / `ESR` / PFR（Polarity-Flip Rate，压缩致真值极性反转率）↓ |
| **Control：通用开放域对照** | `Natural Questions` 或 `HotpotQA` 抽样 200 题（无显著但书反转的维基百科段落） | 验证 ScopeRF 在普通事实问答上不误伤效率、不掉点 | EM / F1 / 压缩延迟增量（目标退化 $< 0.5\%$） |

---

## 四、 轻量神经作用域解析器：混合蒸馏与留一领域迁移方案

为彻底消除审稿人对“规则依赖”的质疑，本阶段落实 **混合神经解析路线**：

1. **教师弱监督数据构造（成本可控、多领域平衡）**：
   - 从法律、医疗、金融、RFC 四个领域的无标注训练集文档中，分别抽取 1,500–2,000 个上下文窗口单元（总计约 6,000–8,000 单元，严格与评测集按文档隔离防泄漏）；
   - 采用强 LLM（或本地 `Qwen2.5-7B/14B` + 一致性自检）按统一 5 类标签（`scope_anchor_major` / `scope_anchor_local` / `operative` / `qualifier` / `continuation`）与句对反转边（`qualifies`）进行弱监督蒸馏标注，并人工抽检 300 条跨领域金标验证集（计算标注者一致性与解析器 F1）。
2. **双骨干轻量模型微调对比**：
   - **`microsoft/deberta-v3-small`**（约 44M 参数，CPU/单卡推理极快，适合低延迟入库）；
   - **`answerdotai/ModernBERT-base`**（约 149M 参数，原生支持长上下文与 FlashAttention，适合更宽上下文窗口的边界感知）；
   - 同步训练配套的双线性句对边打分头 `ScopeEdgeBilinearHead`，评估“启发式就近挂载”与“神经边分类器挂载”的精度差异。
3. **关键顶会级消融——LODO（Leave-One-Domain-Out，留一领域零样本迁移评测）**：
   - 在 **3 个领域**上微调解析器，直接在**从未见过的第 4 个领域**上测试作用域角色 F1、限定边召回率与下游端到端 **PFR（Polarity-Flip Rate，压缩致真值极性反转率）**；
   - 横向对比四种解析器后端：`PrototypeScopeGraphParser`（零训练原型） vs. `DeBERTa-v3-small-MNLI`（零样本 NLI（Natural Language Inference，自然语言推理）） vs. `DeBERTa-v3-small`（LODO（Leave-One-Domain-Out，留一领域零样本迁移评测）迁移） vs. `ModernBERT-base`（全领域蒸馏），用硬数据证明 **CSG（Conditional Scope Graph，条件作用域图）** 是真正可跨行业泛化的语言学结构，而非过拟合到某一行业的规则。

---

## 五、 SOTA 基线矩阵、算力编排与统计显著性规范

### 5.1 完整对比基线（对齐 2024–2026 顶会评审标准）

- **切分阶段 6 路对比**：`FixedChar`、`SymSemantic`、`Markdown/AST 结构切分`、`Late Chunking`、`Meta-Chunking`、`AMRF（Prototype / DeBERTa-v3-small / ModernBERT）`。
- **检索底座升级**：将 Phase 1 较弱的 `bge-base-en-v1.5` 升级为 **`BAAI/bge-m3`**（多语长文本强基线）+ **`BAAI/bge-reranker-v2-m3`** 精排，先抬升端到端检索召回上限，避免弱检索遮蔽压缩器的真实区分度。
- **压缩阶段 8 路对比（覆盖 $r \in \{0.25, 0.35, 0.45, 0.60, 0.75\}$ 五档预算帕累托曲线）**：
  - 独立方法：`NoCompression`、`AbsEntropy`、`LLMLingua-2 (ACL 2024)`、`IsolatedMI (Qwen2.5-0.5B/1.5B)`、`EXIT (ACL 2025)`、`Provence (ICLR 2025)`、`ScopeRF-MIC (v2.0)`；
  - 正交外挂验证：`Provence + ScopeRF (v2.0 门控)`、`EXIT + ScopeRF (v2.0 门控)`、`LLMLingua-2 + ScopeRF (v2.0 门控)`，另附一组 `Provence + ScopeRF (旧加性偏置)` 作为机制消融对照。

### 5.2 下游多模型矩阵与算力调度策略

| 算力平台 | 承担任务与模型配置 | 显存与成本控制要点 |
| :--- | :--- | :--- |
| **本地 RTX 5080 Laptop（16 GB VRAM）** | 主力开发、代码调试、中规模基准测试：`bge-m3`（BF16）、`DeBERTa-v3-small` 微调与推理、`Qwen2.5-0.5B/1.5B` MI 打分、`Provence` / `LLMLingua-2` / `EXIT` 剪枝、下游 4-bit 量化 **`Qwen2.5-7B-Instruct`** 与 **`Llama-3.1-8B-Instruct`** | 保持阶段顺序卸载（`sequential_gpu_offload`），单阶段峰值显存控制在 10 GB 以内 |
| **按需租用云端单卡（A100 80GB / 4090 24GB）** | 批量全量实验加速：`ModernBERT-base` 4 折 LODO（Leave-One-Domain-Out，留一领域零样本迁移评测）交叉验证微调、全量 4+1 基准五档预算扫参、更大参数下游裁判模型（如 `Qwen2.5-14B/32B-Instruct`）批量推理 | 先在本地跑通小样本脚本确认零 Bug，再租卡集中跑全量实验，总租卡时长可压在 15–30 小时内 |
| **少量强闭源 API 抽样（可选）** | 在四个高约束领域各抽 100 条高危样本，用 `DeepSeek-V3/R1` 或 `GPT-4o-mini` 验证“即便最强闭源模型也无法免疫 SSB（Silent Scope-Breaking，静默作用域破坏）” | 证明问题是上下文信息损毁的物理瓶颈，而非小模型能力不足 |

### 5.3 统计严谨性门禁（防审稿人质疑“偶然波动”）

- 所有端到端准确率与 **PFR（Polarity-Flip Rate，压缩致真值极性反转率）** 主表均报告 **配对显著性检验**（二元正误采用 McNemar 检验，连续指标采用 1,000 次配对 Bootstrap 置信区间，标记 $p < 0.05$ / $p < 0.01$）。
- 每个跨领域子集端到端评测样本量不少于 **200 条**，彻底告别 Phase 1 中 48 条样本单题波动 `3.6%` 的局面。

---

## 六、 因果归因表与审稿人高频质疑防御预案

表 4 汇总了从 Phase 1 到 Phase 2 的核心因果归因与边界控制逻辑，确保论文不仅展示“涨点”，更能用机制解释“为何涨点、何时失效”。

| 观测现象或风险点 | 底层机制归因 | 对应算法修补或实验验证抓手 |
| :--- | :--- | :--- |
| Phase 1 中 `Provence + ScopeRF` 在强干扰 ContractNLI 上掉点与 PFR（Polarity-Flip Rate，压缩致真值极性反转率）上升 | 固定加性偏置（`+0.18/+0.14`）抬高了低分干扰句，破坏了剪枝器的相关性排序 | v2.0 已升级为香农留存自信息 + 置信度门控 + 双路闭包束贪心；需在 RTX 5080 重跑验证翻盘并做成论文核心消融 |
| 传统语义切分在合同文档上 F1 反低于固定字数切分 | 对称滑窗跨越章节标题造成语义串味，固定分位数阈值在同构列表上制造假断点 | `AMRF` 非重叠定向门控 + `MAD` 自适应阈值；补充与 `Late Chunking`、`Meta-Chunking` 的同台对照 |
| 跨块引用条款（如 `See Note 12` / `Table 2`）被检索遗漏 | 仅靠局部查询词难以直接召回被引用的定义表或附注块 | v2.0 已在 `CSG` 中加入文档级 `refers_to` 边与 1-hop 跨块闭合；检索阶段可追加 1-hop 图扩展消融 |
| 审稿人质疑：“为什么不直接用 128K 长上下文 LLM 全塞进去？” | 长上下文推理延迟与成本随长度激增，且 Phase 1 已实证全量输入因长噪声干扰准确率反而低于提纯后输入（`58.3% → 64.6%`） | 在论文主表同时报告 Accuracy 与 PFR（Polarity-Flip Rate，压缩致真值极性反转率）以及首词元延迟加速比与词元节省率，绘制帕累托前沿 |
| 审稿人质疑：“范围受限，普通问答是不是会变差？” | 无但书文档触发过多不必要闭合会浪费预算 | 在 `NQ / HotpotQA` 通用开放域基准上做无退化实验，验证门控与低限定概率下 ScopeRF 自动退化为接近零开销 |

---

## 七、 12 周可执行冲顶会排期与验收门禁

```text
Week 0 (已完成)  : v2.0 算法核心修补与形式化（置信度门控 + 双路子模 + CSG + 神经解析器框架 + 10 项单测通过）
   │
   ▼
Week 1 – Week 2  : RTX 5080 复测 v2.0 翻盘验证 + 检索底座升级（bge-m3）+ 全量 LegalBench-RAG / ContractNLI 跑通
   │  [门禁 M1]   : Provence+ScopeRF(v2.0) 在 ContractNLI 上准确率与 PFR 全面反超原版 Provence 与旧加性偏置版
   ▼
Week 3 – Week 5  : 跨领域数据管线构建（医疗 MIRAGE/FDA + 金融 FinanceBench/PolicyQA + IETF RFC + 通用 NQ/HotpotQA）
   │               + 弱监督蒸馏标注 + 微调 DeBERTa-v3-small / ModernBERT 并完成 4 折 LODO 零样本迁移评测
   │  [门禁 M2]   : 神经解析器在 300 条跨领域人工抽检金标上限定角色 F1 >= 0.85，且 LODO 零样本迁移显著优于纯原型/正则
   ▼
Week 6 – Week 8  : 全量 SOTA 基线补齐（Late Chunking / Meta-Chunking / LLMLingua-2 / EXIT / Provence）
   │               + 4+1 跨领域五档预算帕累托全量实验（本地 RTX 5080 + 按需云卡）+ Qwen2.5-7B / Llama-3.1-8B / API 审计
   │  [门禁 M3]   : 至少 3 个高约束领域上，ScopeRF 独立模式与外挂 Provence/EXIT/LLMLingua-2 均取得 p < 0.01 显著增益，
   │                且通用开放域对照掉点 < 0.5%
   ▼
Week 9 – Week 10 : 深度消融（无门控/无双路/无跨块引用/不同解析器）、错误案例分类学、出版级矢量图表绘制
   │
   ▼
Week 11 – Week 12: LaTeX（ACL/EMNLP 样式）长文初稿撰写、多轮审稿人视角红队自审、开源匿名代码仓打包与投稿
```

---

## 八、 模块级源码导航索引

所有算法实现细节与接口注释均沉淀在源码树中，便于快速定位、复用与复现实验：

| 模块路径 | 职责与核心抽象 |
| :--- | :--- |
| [src/scoperf/models.py](../src/scoperf/models.py) | 定义 `ScopeEdge`、`UnitScopePrediction`、`ConditionalScopeGraph`、`ReceptiveFieldMetadata` 与规范角色映射 |
| [src/scoperf/backends/base.py](../src/scoperf/backends/base.py) | 定义 `Embedder`、`ConditionalEntropyScorer`、`SentencePrunerScorer` 与 `ScopeGraphParser` 四大抽象接口 |
| [src/scoperf/scope_graph/prototypes.py](../src/scoperf/scope_graph/prototypes.py) | 四大领域多语语义原型、零样本 NLI（Natural Language Inference，自然语言推理）假设模板、通用排版几何与跨块引用键提取 |
| [src/scoperf/scope_graph/parser.py](../src/scoperf/scope_graph/parser.py) | `PrototypeScopeGraphParser`（离线原型解析）与 `NeuralScopeGraphParser`（`DeBERTa-v3-small` / `ModernBERT` 三模式推理） |
| [src/scoperf/scope_graph/trainer.py](../src/scoperf/scope_graph/trainer.py) | 轻量神经作用域解析器微调/蒸馏训练器 `ScopeParserTrainer` 与双线性边分类头 `ScopeEdgeBilinearHead` |
| [src/scoperf/chunking/amrf_chunker.py](../src/scoperf/chunking/amrf_chunker.py) | 去正则化 `AMRFChunker`，融合连续概率边界能量、$O(N)$ 延迟池化与文档级 `ConditionalScopeGraph` 组装 |
| [src/scoperf/compression/scope_rf_mic.py](../src/scoperf/compression/scope_rf_mic.py) | `ScopeRFMICompressor`（香农留存自信息统一量纲 + 置信度门控 + 双路闭包束子模贪心 + 1-hop 跨块闭合） |
| [src/scoperf/backends/gpu_neural.py](../src/scoperf/backends/gpu_neural.py) | 单卡 16 GB 显存纯 Transformers BF16 推理后端与顺序卸载调度 |
| [tests/test_legal_scoperf.py](../tests/test_legal_scoperf.py) & [tests/test_scope_formalization.py](../tests/test_scope_formalization.py) | 法律回归测试、Provence 高干扰负结果修复验证、四领域 `CSG` 抽提与 1-hop 跨块闭合单元测试 |
