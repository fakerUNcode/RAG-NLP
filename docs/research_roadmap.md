# ScopeRF-RAG 深度科研规划与路线图

> **工作命题**：*ScopeRF-RAG: Scope-Preserving Unified Receptive Field for Chunking and Context Compression in High-Constraint Normative RAG*  
> **演进策略**：**Phase 1（未来 3 周）**聚焦「法律合同与合规条款 RAG」定型可运行初始研究项目 → **Phase 2（2–4 个月）**抽象为跨领域通用的顶会级科研成果（目标会议：ACL / EMNLP / SIGIR / NAACL / IPM / TOIS）。

---

## 一、 国际前沿调研（2024–2026）与防“无功而返”查重矩阵

在立项前，必须避开已经被顶会充分解决的拥挤赛道，将创新锚定在**真实且可被量化证伪的 SOTA 缺陷**上。

### 1.1 文本切分（Chunking）国际进展与瓶颈
| 代表工作 | 发表/年份 | 核心思路 | 在法律/合规场景下的真实短板 |
| :--- | :--- | :--- | :--- |
| **Late Chunking** (Jina) | 2024/2025 | 先对整篇长文做 Transformer Token 编码，再按边界池化 | 依赖超长上下文编码器，且仅解决指代向量漂移，**未对下游上下文压缩暴露条款作用域结构** |
| **LumberChunker** | EMNLP 2024 Findings | 迭代调用 LLM 识别长叙事文本的主题转折点 | 面向小说/叙事文本（GutenQA），推理成本高，且法律条款常呈现“语义高度相似但法律主体/效力截然不同”的特征 |
| **Meta-Chunking** | 2024/2025 | 基于轻量 SLM 的困惑度（PPL）与 Margin Sampling 切分 | 仅利用自回归局部不确定性，易在嵌套条文（`Article -> Section -> Proviso`）中将但书与主条款劈开 |
| **Max-Min Semantic / SymSemantic** | 2024–2025 | 基于句向量余弦相似度极值/分位数阈值切分 | 2025–2026 法律与企业评测（*LegalBench-RAG*、Vectara）已实证：纯语义切分在强结构合规文档上常**反不如**固定切分，会破坏条款边界与例外约束 |

### 1.2 上下文压缩（Context Compression）国际进展与瓶颈
| 代表工作 | 发表/年份 | 核心思路 | 在法律/合规场景下的真实短板 |
| :--- | :--- | :--- | :--- |
| **LLMLingua / LongLLMLingua / LLMLingua-2** | EMNLP / ACL | 基于小模型困惑度、条件互信息或蒸馏 Token 分类器删词 | 词级/孤立句级剪枝极易删掉短小但决定真值极性的否定词（`not`/`不得`）、例外引导词（`except`/`除外`）与章节限定头 |
| **EXIT** | ACL 2025 | 以“文档+问题”为条件并行对句子做二分类抽取 | 不感知跨条款的显式法律作用域图（父章节、定义项、但书依赖），高压缩率下仍会产生“孤儿条款” |
| **Provence** (NAVER Labs) | **ICLR 2025** | 在 DeBERTa-v3 Cross-Encoder 重排器上加剪枝头，实现“零额外开销重排+剪枝” | **极强 SOTA 基线**，但在法律合规场景下逐句剪枝未施加**作用域闭合约束**，会保留主权利句而误删但书/上位条款（即 **Silent Scope-Breaking**） |
| **ACC-RAG / CORE-RAG** | EMNLP 2025 / ICML 2026 | 动态压缩率 / 基于下游 RL 反馈训练压缩器 | 训练代价高、泛化依赖目标域奖励信号；缺乏显式、可解释的结构保真保证 |

---

## 二、 核心科研空白与不可替代的创新立意

### 2.1 问题发现：静默作用域破坏（Silent Scope-Breaking, SSB）
在法律合同与合规条款（如 MSA、NDA、隐私协议、数据合规法规）中，一条条款的法律效力由 **四元作用域** 共同决定：
1. **上位条款头（Parent Scope）**：如 `Section 6.2 Exceptions to Confidentiality` / `第四条 数据跨境例外情形`
2. **主干义务或权利（Main Operative Clause）**：如 `Receiving Party may disclose information...`
3. **但书与例外子句（Proviso / Exception）**：如 `Provided, however, that...` / `Except as set forth in Section 3.1...` / `但……除外`
4. **数值期限与否定极性（Numerical & Polarity Constraints）**：如 `within 15 business days`、`shall not exceed 12 months`、`不得超过十五日`

现有 RAG 流水线存在**“入库期切分”与“推理期压缩”的结构断层**：切分器丢弃了条款层级与但书依赖关系，下游压缩器（即便强如 ICLR 2025 的 `Provence` 或基于 SLM 的条件互信息压缩）只能基于局部相关性删句，从而在 50%–70% 压缩率下频繁制造 **“保留主句、删掉但书或父条款”** 的高危错误——表面上看回答流畅、ROUGE/BERTScore 很高，实质上法律结论**完全反转**。

### 2.2 统一方法设计：`ScopeRF-RAG`（切分—压缩统一局部感受野框架）
将“局部感受野（Local Receptive Field）”从直觉比喻升级为可计算的**作用域图（Scope Graph）统一表征**：

1. **阶段一（入库期）：各向异性多尺度局部感受野切分（AMRF-Chunker）**
   - **各向异性门控感受野**：左向感受野用于继承上位条款头与主干实体，右向感受野在遇到新条/款起始符时硬门控截断，杜绝跨条款“涂抹污染”；遇到但书/例外/子项标记（`Provided, however`、`Except`、`但`、`（一）`）时强绑定前向感受野，保证“主干 + 但书”不被劈开。
   - **多尺度非重叠边界对比 + 鲁棒 MAD 阈值**：融合微尺度（$r=1$）与宏观尺度（$r=3$）定向余弦散度，并用中位数绝对偏差（MAD）替代固定百分位数，避免在同构条款清单上产生伪断点。
   - **Late-Pooling 单次编码近似**：以 $O(N)$ 单次原子编码替代滑窗重编码，大幅降低入库算力开销，同时输出每个 Chunk 的结构化 **`ReceptiveFieldMetadata`（作用域路径 + 父节点锚点 + 但书依赖边）**。

2. **阶段二（推理期）：作用域闭合的条件互信息/重排联合压缩（ScopeRF-MIC）**
   - 给定检索到的 Top-$K$ 合同片段与用户问题 $Q$，利用单卡轻量 SLM（如 `Qwen2.5-0.5B/1.5B`）计算候选单元 $u_i$ 在其感受野上下文中的条件互信息：
     $$I_{\text{RF}}(Q; u_i) = (1 - \lambda) I(Q; u_i) + \lambda \, I\big(Q; u_i \cup \text{Scope}(u_i)\big)$$
   - **关键正交性设计（可作为 ICLR 2025 `Provence` 的即插即用外挂层）**：上述单句打分 $s(Q, u_i)$ 既可来自轻量 SLM 的条件互信息，也可直接替换为 `Provence` 输出的句级保留概率 $p_{\text{Provence}}(u_i \mid Q)$！
   - **作用域闭合子模预算优化**：在 Token 预算 $B$ 内最大化信息增益并惩罚冗余，同时施加**硬/软作用域闭合约束**：
     $$\max_{S \subseteq U, \, |S| \le B} \sum_{u \in S} \big[ s_{\text{RF}}(Q, u) + \alpha \cdot \mathbb{I}_{\text{constraint}}(u) \big] - \beta \cdot \text{Redundancy}(S) \quad \text{s.t. } u \in S \implies \mathcal{A}_{\text{scope}}(u) \subseteq S$$
     其中 $\mathcal{A}_{\text{scope}}(u)$ 包含 $u$ 的**父级条款锚点**与**同条款内的绑定但书/例外子句**。

---

## 三、 评测体系与国际基准规划（RTX 5080 Laptop 16GB 显存完全可复现）

### 3.1 数据集演进路线
- **Phase 1（3 周定型初始项目）**：
  1. **内置中英文法律合规沙盒（`data/legal_sandbox/`）**：已完成构建，零外部下载即可在 CPU/GPU 秒级跑通切分、检索、压缩与单元测试，专门包含嵌套条款、但书、否定极性、数值期限与 OOD 对抗样本。
  2. **国际权威公开基准（Week 1–2 接入）**：
     - **LegalBench-RAG**（`CUAD`、`ContractNLI`、`MAUD`、`PrivacyQA` 子集，带字符级精确证据跨度标注，专门评测法律 RAG 检索精度与最小证据集提取）。
     - **ContractNLI**（天然具备 `Entailment / Contradiction / NotMentioned` 极性标签，极其适合量化“压缩导致真值极性反转”！）。
- **Phase 2（抽象为通用科研论文时扩展）**：
  - 跨领域泛化验证：**MIRAGE / MedRAG（临床指南禁忌与剂量）** + **FinanceBench（金融财报数值约束）** + 本项目已有企业/技术文档基准（`rag-agent` 60 题集）。

### 3.2 核心评测指标体系
| 维度 | 标准指标（对齐顶会） | 本研究新增诊断指标（核心论文卖点） |
| :--- | :--- | :--- |
| **切分质量** | Boundary F1 / F1±1、$P_k \downarrow$、WindowDiff $\downarrow$ | **Span Integrity Rate**（主干-但书/条款完整率）、**Contamination Rate $\downarrow$**（跨条款污染率）、Embedding 调用成本 |
| **检索质量** | Span Precision@K、Recall@K、MRR@K、NDCG@K | 字符级最小证据覆盖率（对齐 LegalBench-RAG） |
| **压缩保真** | Compression Ratio / Kept Ratio、Info-Density Gain | **SCR（Scope-Closure Rate 作用域闭合率）**、**ESR（Exception/Negation Survival Rate 但书与否定留存率）** |
| **生成忠实** | EM / F1 / Citation Accuracy / Faithfulness | **PFR（Polarity-Flip Rate 压缩致真值反转率 $\downarrow$）**（用 ContractNLI + Qwen2.5-7B-Instruct / API Judge 评测） |

### 3.3 单卡 16GB 显存（RTX 5080 Laptop，Blackwell 架构）模型与显存预算方案
全部开源、BF16 原生加速 + 阶段性显存释放（`sequential_gpu_offload: true`），峰值显存控制在 **6–8 GB** 以内，16GB 显存留有充分余量：
- **Embedding 模型**：`BAAI/bge-m3`（BF16 约 2.2 GB 显存，`batch_size=16`）或 `BAAI/bge-large-en-v1.5`（约 1.3 GB 显存）
- **轻量条件熵 SLM（MI 打分器）**：`Qwen/Qwen2.5-0.5B`（BF16 约 1.1 GB）或 `Qwen/Qwen2.5-1.5B`（BF16 约 3.2 GB）
- **SOTA 压缩基线**：
  - `naver/provence-reranker-debertav3-v1`（ICLR 2025，DeBERTa-v3，BF16 约 1.0 GB 显存）
  - `microsoft/llmlingua-2-xlm-roberta-large-meetingbank`（ACL 2024，BF16 约 1.5 GB 显存）
- **下游生成 / 裁判 LLM**：`Qwen/Qwen2.5-7B-Instruct`（4-bit `bitsandbytes` NF4 量化约 5.5 GB 显存；检索/压缩阶段卸载前置模型后再加载，不 OOM），或按需对接 DeepSeek / Qwen API。

---

## 四、 Phase 1 → Phase 2 科研成果转化路径

1. **第 1 阶段（3 周）交付物**：
   - 一个面向「法律合同与合规条款」的高规范、可运行、可复现的科研级初始项目（含离线沙盒 + LegalBench-RAG 接入 + 单卡 GPU 对比实验 + 失败案例剖析报告）。
2. **第 2 阶段（抽象为通用论文）升级动作**：
   - 将法律条款的 `Section -> Main -> Proviso/Exception` 依赖抽象为**通用条件作用域图（Conditional Scope Graph）**（统一覆盖法律但书、临床禁忌症、金融前提条件、软件 SOP 约束）。
   - 验证两大核心学术主张：
     1. **Claim 1（独立框架）**：`AMRF + ScopeRF-MIC` 在同等压缩率下显著降低 $P_k$/跨界污染与压缩致极性反转率（PFR）。
     2. **Claim 2（正交增益）**：将 `ScopeRF` 作用域闭合解码层直接套在 `Provence (ICLR 2025)` 与 `LLMLingua-2` 之上，在不重新训练的前提下稳定提升其在高约束文档上的忠实度与但书留存率。
