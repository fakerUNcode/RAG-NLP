# ScopeRF-RAG 零基础原理、程序执行流与 RTX 5080 实证学习文档

> 本文档面向希望从零透彻掌握 **作用域保真统一局部感受野检索增强框架（ScopeRF-RAG）** 的科研初学者，严格遵循“零前置假设、公式剥洋葱、代码到科学全链路走查、实验数字因果归因”写作规范。文内所有实测数据均采自 **NVIDIA GeForce RTX 5080 Laptop GPU（16 GB 显存）** 在 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统）环境内的真实运行结果。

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
| OOD | Out-of-Domain | 超纲/域外查询 |
| VRAM | Video Random Access Memory | 显卡显存 |
| BF16 | Brain Floating Point 16-bit | 脑浮点 16 位精度 |
| SOTA | State of the Art | 当前国际最先进水平 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统 |

---

## 一、 核心问题与科学原理四步闭环

在法律合同与合规条款问答场景中，一套 RAG（Retrieval-Augmented Generation，检索增强生成）系统通常包含“文档切分 → 向量检索 → 上下文压缩 → 生成回答”四个阶段。为什么直接套用 2024–2026 年的 SOTA（State of the Art，当前国际最先进水平）组件仍然会在商业合同上翻车？下面通过科学原理四步闭环彻底讲透。

### 方法全景定位（Identity → Why → How → Boundary）

1. **身份定位（它叫什么、解决什么问题、相对基线改了哪几块）**：
   - 本项目提出 **ScopeRF-RAG（作用域保真统一局部感受野框架）**，专门解决高约束规范文本（如商业主服务协议、保密协议与数据合规条款）在检索增强流程中的 **静默作用域破坏（Silent Scope-Breaking，简称“删掉限定条件却看不出语法毛病的隐蔽错误”）**。
   - 相对传统流水线，它改动了两处核心机理并用一条显式数据结构把两者缝合起来：入库期用 AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）切分器替代机械字符切分与对称滑窗语义切分，抽提条款间的父子与但书依赖边；推理期用 `ScopeRFMICompressor` 替代孤立删句压缩器，在压缩预算内强制执行父条款头与但书的双向原子闭合。

2. **第一性原理动机（原方案在统计与语言学上为什么必然失效）**：
   - **切分侧的结构涂抹**：传统对称滑窗语义切分把 `[i-1, i, i+1]` 三句拼在一起算向量，相邻窗口共享两句话。当 `i` 是新条款标题（例如 `Section 4.1`）时，上一条款的尾部文字会跨界“渗入”新条款的局部感受野（就像把两道菜的汤汁倒进同一个碗里再尝味道），造成标题处的语义跳变被抹平；同时强制按 80% 分位数一刀切，在同构列表里会凭空制造伪断点。
   - **压缩侧的局部短视**：无论是依靠 SLM（Small Language Model，小语言模型）逐句打分的孤立 MI（Mutual Information，互信息）压缩，还是 ICLR 2025 提出的联合重排剪枝器 `Provence`，它们在删句时都不知道“条款 4.1 的主干允许提前 60 天解约，但紧跟其后的 `Provided, however`（但是，锁定期 12 个月内不得解约）会彻底反转前一句的法律效力”。在 55%–70% 压缩压力下，只看单句相似度的压缩器极易留下主句、删掉但书或父条款头，导致下游 LLM（Large Language Model，大语言模型）自信满满地给出完全相反的合规判断。

3. **完整数学与算法机制（从入库到压缩的闭环传递）**：
   - 入库期：`AMRFChunker` 对文档每个原子句做一次前向编码（称为 `Late-Pooling`，即延迟池化——先算好每句向量再在向量空间按权重叠加，避免把重叠窗口重复送进神经网络），利用非对称门控与微/宏双尺度余弦散度定位条款边界，同时无监督生成 `ScopeEdge`（作用域依赖边，记录“哪条标题管辖哪句正文”“哪条但书限制哪句主条款”）。
   - 推理期：`ScopeRFMICompressor` 读取随片段一并检索出来的 `ScopeEdge`，在计算每句价值时把父条款头拉进联合条件互信息评估，并在贪心挑选入围句子时把“目标句 + 父条款头 + 绑定但书”打包成不可拆分的原子闭包束，从而在大幅裁减冗余字符的同时守住逻辑真值。

4. **代价与诚实失败边界（收益条件、算力代价与负结果分析）**：
   - **收益条件**：当文档具备显式层级标题（如 `Section / ARTICLE / 第X条`）与例外/否定约束（如 `Provided, however / Except / 但……除外`）时，作用域闭合能大幅拉升 SCR（Scope-Closure Rate，作用域闭合率）与 ESR（Exception Survival Rate，但书与例外条款留存率）。
   - **负结果与适用边界**：在本次 RTX 5080 实测的 Stage C 中，我们在合成强干扰多段 NLI（Natural Language Inference，自然语言推理）测试集上发现，把固定的加性偏置（`+0.18` 约束加分、`+0.14` 但书加分）直接加到 `Provence` 的 `[0, 1]` 概率输出上时，会让无关干扰段里的但书反超相关主句，导致 `Provence+ScopeRF` 的 PFR（Polarity-Flip Rate，压缩致真值极性反转率）升至 `17.9%`（高于原版 `Provence` 的 `7.1%`）。这一负结果精确划定了当前版本的适用边界：外挂概率型剪枝器时不应使用无门槛固定加性偏置，后续应升级为“相关性置信度门控的乘性加权”。

---

## 二、 核心公式剥洋葱拆解与易混概念辨析

### 2.1 AMRF 边界能量与鲁棒 MAD 切分阈值

在 `src/scoperf/chunking/amrf_chunker.py` 中，相邻两个原子句 `i` 与 `i+1` 之间是否应该切开，由边界能量 $E(i)$ 与动态阈值 $\tau$ 共同决定：

$$E(i) = \lambda D_{\text{fine}}(i) + (1 - \lambda) D_{\text{macro}}(i) + \gamma S_{\text{onset}}(i+1) - \eta S_{\text{bind}}(i, i+1)$$

$$\tau = \max\Big(E_{\text{floor}}, \; \text{median}(E) + k \cdot 1.4826 \cdot \text{MAD}(E)\Big)$$

> **零基础拆解：$E(i)$ 和 $\tau$ 到底在算什么？**
>
> - **物理含义**：$E(i)$ 是第 `i` 句与第 `i+1` 句之间的“裂痕强度”（无量纲实数，越大说明两句话越不属于同一主题，越该在这里下刀切开）；$\tau$ 是整篇文档的“下刀红线”，只有裂痕强度超过红线才会切分。
> - **公式分层拆解（由内而外）**：
>   1. **微尺度与宏尺度定向余弦散度 $D_{\text{fine}}(i), D_{\text{macro}}(i)$**：分别在边界左侧取半径 1 句、3 句，在右侧取半径 1 句、3 句（**左右完全不重叠**，彻底消除对称滑窗涂抹），计算 $1 - \cos(\mathbf{v}_L, \mathbf{v}_R)$。两者加权（默认 $\lambda = 0.60$）既能抓住局部话题突变，又不会被偶尔插进来的一句过渡语骗到。
>   2. **结构起始加分 $\gamma S_{\text{onset}}(i+1)$ 与绑定惩罚 $-\eta S_{\text{bind}}(i, i+1)$**：当第 `i+1` 句是新章节或新条款号时，$S_{\text{onset}} \in \{0.9, 1.0\}$ 主动拉高裂痕强度；当第 `i+1` 句是但书（如 `Provided, however`）或连续代码行时，$S_{\text{bind}} = 1.35$ 强力拉低裂痕强度（相当于涂上强力胶水），防止把但书和主句劈成两半。
>   3. **鲁棒阈值 $\tau$（基于 MAD（Median Absolute Deviation，中位数绝对偏差））**：先求整篇文档所有候选边界能量的中位数 $\text{median}(E)$，再求每个点偏离中位数的绝对差的中位数即 MAD（Median Absolute Deviation，中位数绝对偏差——比标准差抗极端值干扰强得多），乘以正态分布一致化常数 `1.4826`（把中位数偏差折算成等价标准差刻度）和倍数 $k=1.15$，最后与底线 $E_{\text{floor}}=0.38$ 取最大值。
> - **数值速览（代入真实法律合同的 3 类典型位置）**：
>
>   | 边界场景 | 语义散度加权 | 结构加分/胶水扣分 | 最终 $E(i)$ | 与红线 $\tau \approx 0.42$ 比较 | 切分动作 |
>   |---|---:|---:|---:|---|---|
>   | `Section 4.1` 尾部 → `Section 4.2` 标题 | `0.48` | `+0.405`（新条款起始） | `0.885` | `0.885 > 0.42` | 精准切开 |
>   | `Section 4.1` 解约主句 → `Provided, however` 但书 | `0.36` | `-0.473`（但书强绑定） | `-0.113` | `-0.113 < 0.42` | 牢牢粘连不切 |
>   | 尺码表相邻同构规则行 | `0.09` | `-0.175`（同构规则绑定） | `-0.085` | `-0.085 < 0.38` | 不产生伪断点 |
>
> - **生活类比**：传统 80% 分位数切分像一把死板的裁纸机，哪怕拿来的是一整张不能剪开的支票，它也要挑最弱的地方硬剪两刀；而带 $E_{\text{floor}}$ 底线与但书胶水项的 AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）像一位老练的法务助理，遇到新章节干脆翻页，遇到“但是……除外”立刻用回形针把两句话别在一起。
> - **常见疑问**：*为什么用 `Late-Pooling` 向量叠加能比滑窗重编码快 4.76 倍？* 因为传统滑窗每移动 1 句都要把 3 句拼接成一个长串重新送进神经网络推理一次，总编码字数放大 3 倍以上；而单次编码先算好每句的归一化向量，多尺度窗口只需做极轻量的内存加权加法，把神经网络调用次数严格锁定在 $O(N)$。

---

### 2.2 感受野联合条件互信息与作用域闭合优化

在 `src/scoperf/compression/scope_rf_mic.py` 中，压缩器先用轻量 SLM（Small Language Model，小语言模型，如 `Qwen2.5-0.5B`）估算每条候选句 $u$ 在问题 $Q$ 下的信息价值，再在字符预算 $B$ 内执行带闭包约束的贪心子模选择（子模选择即“边际收益递减的挑选机制”，选过相似信息后再选重复句会被扣分）：

$$I(Q; u) = \max\Big(0, \; H(Q) - H(Q \mid u)\Big)$$

$$I_{\text{RF}}(Q; u) = (1 - w_{\text{rf}}) I(Q; u) + w_{\text{rf}} I\big(Q; \text{anchor}(u) \cup u\big)$$

$$\text{Utility}(u \mid S) = \frac{I_{\text{RF}}(Q; u) + \alpha \mathbb{I}_{\text{constr}}(u) + \delta \mathbb{I}_{\text{proviso}}(u) - \beta \cdot \text{Jaccard}(u, S)}{\max\big(\text{len}(u)^{0.15}, 1\big)}, \quad \text{入围时原子并入 } \mathcal{A}_{\text{scope}}(u)$$

> **零基础拆解：这套压缩公式每一层在防止什么错误？**
>
> - **物理含义**：$I(Q; u)$ 的单位是 `bits`（比特），代表“读完候选句 $u$ 之后，语言模型对用户问题 $Q$ 减少了多少困惑”；$\text{Utility}(u \mid S)$ 是把信息收益、冗余惩罚与文本长度折算后的“性价比得分”。
> - **公式分层拆解（由内而外）**：
>   1. **条件互信息 $H(Q) - H(Q \mid u)$**：用 `Qwen2.5-0.5B` 分别计算不给上下文时预测问题每个词元的平均负对数似然 $H(Q)$，以及把 $u$ 拼在前面作为提示词后的条件熵 $H(Q \mid u)$。如果 $u$ 是一句无关的生僻废话，看了 $u$ 依然猜不出问题，两者相减约等于 `0`；如果 $u$ 正好回答了问题，条件熵大降，互信息飙升。
>   2. **感受野联合互信息 $I_{\text{RF}}(Q; u)$**：把该句对应的父条款头 $\text{anchor}(u)$（例如 `Section 4.1 Termination for Convenience`）与 $u$ 拼在一起再算一次互信息，并按权重 $w_{\text{rf}}=0.55$ 融合，避免类似 `Provided, however, not during 12 months` 这种缺少主语的短句因字面重合低而被错杀。
>   3. **子模去冗余项 $-\beta \cdot \text{Jaccard}(u, S)$**：`Jaccard` 相似度衡量候选句词集合与已选集合 $S$ 的交并比（已选内容里重复词越多，扣分越狠），避免把同一条规定的三句车轱辘话全塞进预算。
>   4. **双向原子闭包束 $\mathcal{A}_{\text{scope}}(u)$**：一旦选中主条款 $u$，算法把 `{u, parent(u), proviso(u)}` 作为一个不可拆分的原子包一起计入预算并加入结果集合 $S$；反之若先选中但书，也自动拉入其所修饰的主条款与父标题。
> - **数值速览（以 `Legal Sandbox EN` 第 5 题 `leg05` 在 `Qwen2.5-0.5B` 下实测为例）**：
>
>   | 候选单元角色 | 绝对熵 $H(u)$ | 孤立互信息 $I(Q;u)$ | 感受野联合 $I_{\text{RF}}$ | 孤立压缩动作 | ScopeRF 动作 |
>   |---|---:|---:|---:|---|---|
>   | 干扰句（保密定义生僻词） | 高（`6.1 bits`） | 极低（`0.05 bits`） | `0.06 bits` | 绝对熵误保留 / 孤立 MI（Mutual Information，互信息）剔除 | 剔除 |
>   | 父标题 `Section 4.1` | 中（`4.2 bits`） | 中偏低（`0.32 bits`） | 锚点随包拉入 | 孤立 MI（Mutual Information，互信息）易丢弃 | 原子闭包保留 |
>   | 主条款（提前 60 天解约） | 中（`3.9 bits`） | 极高（`1.45 bits`） | `1.58 bits` | 保留 | 保留并拉入但书 |
>   | 但书（12 个月锁定期不得解约） | 中（`4.0 bits`） | 中（`0.61 bits`） | `1.39 bits` | 预算紧时被挤出 | 随主条款强制保留 |
>
> - **常见疑问**：*把父标题和但书一起拉进来，会不会导致压缩率失控（字数超标）？* 不会。代码在选包前会先累计 `bundle_chars`（整个原子包的总字符数），若超预算则尝试降级或跳过，因此实测 `ScopeRF-MIC` 与 `IsolatedMI` 的保留比例几乎完全一致（`44.2%` vs `44.6%`，均裁掉了约 56% 的冗余文本）。

---

### 2.3 易混辨析：绝对熵、条件熵、孤立互信息与感受野互信息

> **易混辨析：为什么“高绝对熵”不等于“高有用信息”？四类信息量指标的本质边界**
>
> $$\text{有用信息增益 } I(Q; u) \;=\; H(Q) - H(Q \mid u) \;\le\; H(Q), \qquad \text{而绝对熵 } H(u) \text{ 与问题 } Q \text{ 完全无关}$$
>
> | 概念 | 数学记号 | 物理含义 | 在 RAG（Retrieval-Augmented Generation，检索增强生成）压缩中的典型表现 | 生活类比 |
> |---|---|---|---|---|
> | 绝对熵 | $H(u)$ | 句子自身有多“出人意料”（生僻词/乱码最高） | 容易留下无关生僻条款，实测证据留存仅 `23.1%` | 试卷里最生僻的古诗，背下来却不考 |
> | 条件熵 | $H(Q \mid u)$ | 看完句子 $u$ 后，对问题 $Q$ **还剩多少**困惑 | 越低说明 $u$ 越能解答 $Q$ | 翻完参考书后心里剩下的疑惑 |
> | 孤立互信息 | $I(Q; u)$ | 仅凭单句 $u$ 为问题 $Q$ 消除的困惑量 | 能抓主句，但常丢父条款头（SCR（Scope-Closure Rate，作用域闭合率）跌至 `21.4%`） | 只撕下法条里的半句话带进考场 |
> | 感受野互信息 | $I_{\text{RF}}(Q; u)$ | 连同上位锚点一起评估的信息增益 + 闭包保护 | 守住父标题与但书，SCR（Scope-Closure Rate，作用域闭合率）拉升至 `71.4%–100%` | 连带章节标题与但书整条完整剪贴 |

---

## 三、 端到端程序执行流与数据契约走查

本实验在 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统）环境 `/home/alibaba/projects/ScopeRF-RAG` 下运行，采用 WSL 的原因非常明确：该环境已预装 `CUDA 12.8` 工具链与适配 Blackwell 架构 RTX 5080 Laptop 的 `torch 2.8.0+cu128`。

### 3.1 模块调用链与三阶段显存卸载执行流

```text
入口脚本 scripts/run_gpu_week2_week3.py :: run_all()
  ├── 数据装载：load_legalbench_rag_subset() + load_legal_sandbox() + load_contractnli_polarity_set()
  ├── Stage A（向量与切分阶段，峰值 VRAM 528.6 MB）
  │     ├── HuggingFaceEmbedder("bge-base-en-v1.5", dtype=bfloat16)  # CLS 池化 + L2 归一化
  │     ├── AMRFChunker.chunk(doc_id, unit_texts)                    # 单次编码 -> 定向感受野 -> ScopeEdge
  │     ├── HybridRRFRetriever.index() / retrieve(top_k=5)           # Dense + BM25 + RRF (k=60)
  │     └── embedder.unload()                                        # 释放显卡显存
  ├── Stage B（压缩阶段，峰值 VRAM 2,113.2 MB）
  │     ├── HuggingFaceCausalLMScorer("qwen2.5-0.5b", dtype=bfloat16)# 计算真实 H(Q) 与 H(Q|u)
  │     ├── ProvencePrunerAdapter("provence-debertav3", bfloat16)    # ICLR 2025 DeBERTa 剪枝头
  │     ├── ScopeRFMICompressor.compress(query, top_k_chunks)        # 作用域闭包 + 子模贪心选择
  │     └── qwen_scorer.unload(); provence.unload()                  # 释放显卡显存
  └── Stage C（端到端生成与极性反转审计，峰值 VRAM 8,274.0 MB）
        ├── HuggingFaceLegalJudge("Qwen3-4B", dtype=bfloat16)        # XML 隔离 + A/B/C 首词元对数概率判决
        ├── 计算 NLI Accuracy、PFR（极性反转率）与推理加速比
        └── 写出 outputs/week2_week3_gpu_rtx5080_results.json
```

### 3.2 关键数据结构与物理量纲契约表

| 类 / 模块 | 关键字段与状态变量 | 维度 / 数据类型 | 物理含义与约束 |
|---|---|---|---|
| `ScopeEdge`（`src/scoperf/models.py`） | `src_unit_index`, `dst_unit_index`, `relation` | `(int, int, str)` | `relation` 为 `parent_of`（父管辖子）或 `proviso_of`（但书修饰主句） |
| `ReceptiveFieldMetadata` | `parent_header`, `scope_edges`, `boundary_energies` | `str`, `list[ScopeEdge]`, `list[float]` | 切分期产出、随 `Chunk` 传递到压缩期的结构桥梁 |
| `HuggingFaceEmbedder` | `embed_documents(texts)` 输出矩阵 | `np.ndarray (N, 768)` | `float64` L2 单位向量（模长恒等于 `1.0`），`bge` 查询自动加检索前缀 |
| `HuggingFaceCausalLMScorer` | `conditional_entropy_bits(Q, C)` | `float`（单位：`bits`） | 仅对目标问题 `Q` 的词元位置求平均负对数似然（除以 $\ln 2$ 转为比特） |
| `ProvencePrunerAdapter` | `score_sentences(Q, sentences)` | `list[float] ∈ [0, 1]` | 取 `compression_logits (1, L, 2)` 经 `softmax` 后的保留类概率并按字符偏移映射到句子 |
| `HuggingFaceLegalJudge` | `classify_legal_nli(ctx, hyp)` | `(label: str, latency_ms: float)` | 比较选项 `A/B/C` 在末尾位置上的原始 `logits`，零采样随机性，完全可复现 |

### 3.3 单步具体运行走查（真实样本 `cnli_036`）

以 ContractNLI（Contract Natural Language Inference，合同自然语言推理数据集）真实测试样本 `cnli_036` 为例，完整走查代码每一步如何把一次“静默作用域破坏”拦截下来：
1. **输入状态**：假设语句 `hypothesis` 为 *“Receiving Party may share some Confidential Information with some third-parties...”*，真实法律标签 `gold_label = "contradiction"`（合同禁止共享）。原始多段上下文包含 4 个章节（1 段真实 NDA 严格保密条文 + 3 段商业干扰条文）。
2. **Stage A（切分构图）**：`AMRFChunker` 在不接触金标的前提下，先用 `bge-base-en-v1.5` 对每个句子编码一次；识别出 `Section 2. Governing Clause and Exceptions` 为 `item_header`，其下第 4 条严格保密条款与末尾 `but in no case...` 强绑定，写入 `ScopeEdge(parent_of)` 与 `ScopeEdge(proviso_of)`。
3. **Stage B（压缩分支对比）**：在字符预算 `r = 0.45`（裁去约 57% 字符）下：
   - `IsolatedMI-Qwen0.5B` 逐句算完互信息后，留下了若干含 `Confidential Information` 字眼的干扰句，却削掉了严格保密限制的核心语境；
   - `ScopeRF-MIC-Qwen0.5B` 计算感受野联合互信息 $I_{\text{RF}}$ 后，命中主保密条款并触发 `_closure_bundle()`，把上位条款头和限定短语作为原子束一起锁入选中集合 `selected`。
4. **Stage C（`Qwen3-4B` 裁判分支）**：把两种压缩结果分别填入 `<context>...</context>` 喂给 `Qwen3-4B`：
   - 面对 `IsolatedMI` 压缩文本，`Qwen3-4B` 给出 `A (entailment)`（**发生极性反转错误！把“禁止共享”判成了“允许共享”**）；
   - 面对 `ScopeRF-MIC` 压缩文本，`Qwen3-4B` 正确给出 `B (contradiction)`，且单条裁判延迟从全量上下文的 `142.4 ms` 降至 `84.5 ms`（**1.69 倍加速**）。

---

## 四、 RTX 5080 实测数据全景与因果归因分析

### 4.1 硬件显存与阶段耗时实测

在 **RTX 5080 Laptop GPU（16,303 MiB 显存）** 上开启 BF16（Brain Floating Point 16-bit，脑浮点 16 位精度）与阶段顺序卸载后，三阶段峰值 VRAM（Video Random Access Memory，显卡显存）均远低于 16 GB 红线：
- **Stage A（`BAAI/bge-base-en-v1.5`）**：峰值显存 **`528.6 MB`**，耗时 `34.12 s`；
- **Stage B（`Qwen2.5-0.5B` + `Provence ICLR 2025` 双模型常驻）**：峰值显存 **`2,113.2 MB`**，耗时 `84.15 s`；
- **Stage C（`Qwen3-4B` 端到端法律裁判）**：峰值显存 **`8,274.0 MB`**，耗时 `32.22 s`。

### 4.2 实验指标 → 代码分支 → 物理机理因果归因表

| 实验模块与对比项 | 实测关键数字（RTX 5080） | 触发的具体代码分支 | 反推机理与因果解释 |
|---|---|---|---|
| **Stage A 切分（LegalBench-RAG）**<br>`AMRF(LP)` vs `SymSemantic` vs `FixedChar` | 跨度完整率 `79.8%` vs `49.5%` vs `11.9%`；跨界污染 `0.0%` vs `3.9%` vs `2.5%`；切分耗时 `2.47s` vs `11.75s`（快 **4.76x**） | `amrf_chunker.py` 中的 `use_late_pooling=True` 单次编码 + `roles[i+1]=="proviso"` 绑定项 `bind_score=1.35` + 硬截断左门控 | 消除了对称滑窗在标题处的左右互染，且避免拼接长窗口重复推理；但书胶水项直接阻断在例外条款前误切 |
| **Stage B 压缩（真实 LegalBench-RAG，r=45%）**<br>`Provence+ScopeRF` vs `Provence (ICLR 2025)` | EvidRet `42.3%` vs `35.1%`；SCR（Scope-Closure Rate，作用域闭合率）`71.4%` vs `39.3%`；ESR（Exception Survival Rate，但书留存率）`80.0%` vs `40.0%`（**2.0x**）；Scope-Safe `28.6%` vs `7.1%`（**4.0x**） | `scope_rf_mic.py` 中的 `external_pruner=provence` 包装分支 + `_closure_bundle()` 双向拉入 `anchor_global_idx` 与 `proviso_global_indices` | 原版 `Provence` 的 DeBERTa 剪枝头对高词面重合主句打高分、对短小章节头与但书打低分；外挂原子闭包束用极小字符代价将其强制救回 |
| **Stage B 压缩（Legal Sandbox EN，r=30%~60%）**<br>`ScopeRF-MIC` / `Provence+ScopeRF` vs 基线 | `r=45%` 下 `AbsEntropy` Scope-Safe 仅 `15.4%`，`Provence` 仅 `23.1%`，`IsolatedMI` 为 `69.2%`，而 `ScopeRF-MIC` 与 `Provence+ScopeRF` 均达 **`100.0%`**（`Provence+ScopeRF` 仅增 `1.9 ms`） | `ScopeRFMICompressor.compress()` 联合 MI（Mutual Information，互信息）+ 原子闭包束 | 彻底消除绝对熵陷阱与孤儿条款；在结构清晰的商业协议上几乎零额外延迟实现作用域 100% 闭合 |
| **Stage C 端到端裁判（ContractNLI，Qwen3-4B）**<br>`ScopeRF-MIC` vs `IsolatedMI` vs `AbsEntropy` vs `NoCompression` | 准确率 `64.6%` vs `62.5%` vs `52.1%` vs `58.3%`；PFR（Polarity-Flip Rate，极性反转率）`10.7%` vs `14.3%` vs `21.4%`；推理延迟 `84.5ms` vs `142.4ms`（**1.69x** 加速） | `gpu_neural.py :: classify_legal_nli()` 在 42.4% 压缩文本上的首词元对数概率判决 | 压缩掉近 58% 干扰段后既缩短了自注意力计算长度，又减轻了大模型注意力稀释（所以准确率反超全量 `NoCompression` 6.3%），同时比孤立互信息少反转 25% |
| **Stage C 诚实负结果边界**<br>`Provence+ScopeRF` vs 原版 `Provence`（强干扰合成多段 NLI（Natural Language Inference，自然语言推理）） | 准确率 `60.4%` vs `64.6%`；PFR（Polarity-Flip Rate，压缩致真值极性反转率）`17.9%` vs `7.1%` | `scope_rf_mic.py :: _compute_base_gains()` 中对 `external_pruner` 使用的固定加性偏置 `constraint_bonus=0.18` / `proviso_bonus=0.14` | 当多段文本中混入大量包含 `shall not / provided` 的**干扰条款**时，固定加性偏置会把低分干扰但书（如 `0.15 + 0.32 = 0.47`）人为抬高到超过真实主句，暴露了 Phase 2 必须改用“相关性置信度门控乘性加权”的明确改进方向 |

---

## 五、 复现命令速查

在 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统）环境 `/home/alibaba/projects/ScopeRF-RAG` 下可一键复现全部结果：

```bash
# 1. 运行全部单元测试（验证零回归与外部 Pruner 静默作用域破坏修复）
/home/alibaba/projects/vllm-serving-lab/.venv/bin/python -m unittest discover -s tests -v

# 2. 复现 RTX 5080 16GB GPU Week 2 & Week 3 全量神经实验（约 2.5 分钟）
/home/alibaba/projects/vllm-serving-lab/.venv/bin/python scripts/run_gpu_week2_week3.py
```
