# Chapter 2：问题定义与条件作用域图建模

一份商业合同写着：“任何一方提前 60 天书面通知均可无故解约。但是，生效后前 12 个月锁定期内不得行使提前解除权。”你问大语言模型（LLM）第 6 个月能不能解约，它却引经据典、语气流畅地回答：“可以提前 60 天解约。”

本文只解决一个问题：为什么通用检索增强生成（RAG）会在高约束规范文档上把结论真值翻反，以及本项目如何用领域无关的图结构把它建模清楚。

核心思路很直接：抛弃早期脆弱的法律关键词正则，用条件作用域图（CSG）统一刻画“父子管辖、限定反转、跨块引用”三类关系，定义见 `src/scoperf/models.py`，再交给可插拔解析器预测连续角色概率。

```mermaid
flowchart LR
    A["原始规范文档"] --> B["可插拔作用域解析器"]
    B --> C["5 类角色概率与引用键"]
    C --> D["条件作用域图 CSG"]
    D --> E["切分与压缩共享同一张图"]
```

---

## 一、 静默作用域破坏：比胡说八道更危险的错误

**10 秒直觉版**：主干条款和“但是……除外”就像合同里的正负号。切分或压缩只要不小心丢掉“负号”，LLM 就会拿着语法通顺的残句给出完全相反的答案。

这类表面看不出破绽的翻车，本项目定义为**静默作用域破坏（SSB）**。它在传统流水线里会踩两次雷：

1. **入库切分劈断与串味**：固定字符切分会在主句和“但是”之间机械下刀。对称滑窗语义切分因为相邻窗口共享两句话，在新标题 `Section 4.2` 处会把上一条尾句混进新标题向量，造成跨条款串味，原理见 [Chapter 1](Chapter1_从零理解RAG底层原理与进阶方法.md)。
2. **推理压缩局部短视**：在 45% 的字符预算压力下，无论是按绝对熵剪枝、按孤立互信息（MI）打分，还是剪枝模型 `Provence`，出处见 Chirkova et al., ICLR 2025，都只看到单句相关性。“提前 60 天可解约”因词面重合高而得高分，短小的父标题或但书却常被删掉。

### 主流方案缺口一览

下表列出代表性工作以便定位本项目。表中 `Late Chunking`、`LumberChunker`、`LLMLingua-2` 与 `EXIT` 是相关背景工作，知道它们只管单点环节即可，论文细节可按需查阅，不影响主线学习：

| 代表方法 | 所属环节 | 一句话机制 | 高约束文档下的主要缺口 |
| :--- | :--- | :--- | :--- |
| `FixedChar` | 入库切分 | 按固定字符长度截断 | 频繁劈开主句与但书 |
| `SymSemantic` | 入库切分 | 对称滑窗重编码 + 80% 分位数 | 标题边界串味，重编码耗时高 |
| `Late Chunking` | 入库切分 | 长文先整体编码再按边界切分池化 | 未向压缩阶段暴露作用域边 |
| `LumberChunker` | 入库切分 | EMNLP 2024，调 LLM 判主题转折 | 成本高，未建模但书依赖边 |
| `LLMLingua-2` | 上下文压缩 | ACL 2024，小分类器逐词删减 | 易误删短否定词与限定头 |
| `EXIT` / `Provence` | 重排与压缩 | 快速逐句判断保留概率 | 缺作用域闭合保证 |
| **`ScopeRF-RAG v2.2`** | **切分 + 压缩** | **CSG 构图 + 门控闭包** | **打通两阶段，支持免训练外挂** |

> 表中提到的“门控闭包”具体怎么算，现在不用背公式，详见 [Chapter 4](Chapter4_ScopeRF门控闭包压缩算法.md)。

---

## 二、 条件作用域图：把四大领域的规则抽象成同一种图

**10 秒直觉版**：法律里的“但书”、医疗指南里的“禁忌症”、金融条款里的“免责声明”和应用程序编程接口（API）规范里的“废弃警告”，在逻辑上是同一种东西——都会修正或推翻主干结论的限定句。其中 API 就是软件对外暴露的调用规则说明书。

因此 `src/scoperf/models.py` 把它们统一抽象成 **5 类领域无关标准角色** 和 **3 类有向边**，并保留旧法律别名以兼容历史评测代码：

| 标准角色 `canonical_role` | 法律旧别名 | 逻辑作用 | 跨领域示例 |
| :--- | :--- | :--- | :--- |
| `scope_anchor_major` | `h1` | 一级章或顶层管辖范围 | `ARTICLE IV` / `第二章 用药指南` |
| `scope_anchor_local` | `item_header` | 二级条款、表或附注标题 | `Section 4.1` / `Note 12` |
| `operative` | `body` / `rule` | 承载主干规则的断言句 | 提前 60 天可解约 / 成人每日口服一次 |
| `qualifier` | `proviso` | 修正或反转真值的限定句 | 锁定期不得解约 / 妊娠期禁用 / `DEPRECATED` |
| `continuation` | `code_block` | 枚举子项或缩进代码续行 | `(a) 仅用于备份` / `return validate(x)` |

三类有向边由 `ScopeEdge` 表示，每条边都记录起点、终点、规范关系名、置信度和是否跨块：

- **`parent_of`（规范名 `parent`）**：上位标题指向下属正文或限定句，消灭无管辖语境的“孤儿条款”。
- **`proviso_of`（规范名 `qualifies`）**：主干规则指向反转它的限定句，从图结构上阻止 SSB。
- **`refers_to`（规范名 `cross_ref`）**：发起句指向正文提及的另一块标题或细则，比如 `see Note 12`，解决跨块引用断链。

这些图信息装进 `ReceptiveFieldMetadata`，随 `Chunk` 一起流向检索器和压缩器。

---

## 三、 去正则化可插拔解析器

早期原型 `v0.1` 用 6 级纯法律正则推断角色，遇到医疗禁忌、金融免责或隐式例外就会漏检。而且如果评测金标和切分规则共用同一套关键词正则，就会变成“自己出题自己考”的循环评测；循环评测怎么防，详见 [Chapter 5](Chapter5_评测体系_四层实证与上手复现.md)。

为此 `v2.2` 改为统一的 `ScopeGraphParser` 插件接口，提供两套不接触任何数据集金标的实现，源码见 `src/scoperf/scope_graph/parser.py`。

### 3.1 离线零下载方案：`PrototypeScopeGraphParser`

**10 秒直觉版**：它把“看排版形状”和“读话语功能”分开算分——短粗体带编号大概率是标题，带“但是、除外、禁忌”的句子大概率是限定句，最后拼起来转成五类概率。

```text
单句文本 u
  ├──> 通用排版几何 extract_structural_geometry ──> 先验偏置 b_geom(u)
  └──> 双视角原型匹配(整句 vs 句首引导子句) ──────> 语义相似度 s_sem(u)
                                                        │
                         z(u) = b_geom(u) + 2.40 * s_sem(u) ──> Softmax(T=0.28) ──> 5 类概率
```

核心打分公式如下：

$$
\mathbf{z}(u) = \mathbf{b}_{\text{geom}}(u) + 2.40 \cdot \mathbf{s}_{\text{sem}}(u), \qquad p_r(u) = \frac{\exp(z_r(u) / T)}{\sum_{c=1}^{5} \exp(z_c(u) / T)}
$$

> **核心公式点睛**：形状偏置管结构层级，双视角语义管限定反转，让纯 CPU 离线解析器也能跨四大领域输出校准概率。

1. **符号清单（零幽灵符号）**：
   - $\mathbf{b}_{\text{geom}}(u) \in \mathbb{R}^5$：排版几何先验，初值为 `[-0.45, -0.35, 0.26, -0.05, -0.30]`。章级大纲给 `major` 加 `+1.55`；长度不超过 95 字符的局部编号给 `local` 加 `+1.45`；超长编号正文句只给 `local` 加 `+0.35`。
   - $\mathbf{s}_{\text{sem}}(u) \in \mathbb{R}^5$：双视角语义相似度。同时用“整句”和“句首前 9 个英文词或前 16 个汉字”去匹配话题中立原型库 `ROLE_PROTOTYPES`，源码见 `src/scoperf/scope_graph/prototypes.py`，取最大值防止长句稀释句首转折词。
   - `2.40`：语义放大系数，无量纲。
   - $T = 0.28$：温度缩放函数 `Softmax` 的温度系数，把 5 个任意得分压成总和为 `1` 的概率，温度越小越突出最高分。
   - $p_r(u)$：第 $r$ 类角色概率，值域 $[0, 1]$，五类之和为 `1`。
2. **为什么这么设计 + 反面推演**：如果去掉句首双视角，一句 60 词的长法条开头写了 `Provided, however`，会被后半段普通词淹没而漏判。如果对所有编号句一律加 `+1.45` 锚点分，超过 95 字符的长正文条款会被误当成小标题，在切分和检索里制造假父边。
3. **解决什么具体问题**：在零权重下载的前提下，区分“短小条款头”与“带编号的长正文或长但书”，同时提取跨块引用键。
4. **生活类比 + 两组对比手算**：像排版编辑审稿，短标题看格式，长句子看转折词。以 $T = 0.28$ 对比两句：

| 对比句子 | 几何与语义要点 | 关键对数分 $z$ 对比 | 输出结论 |
| --- | --- | --- | --- |
| `4.2 Termination Rights`（22 字符） | 短编号且 `<=95` 字符，加 `+1.45` | `local`: `+2.18` vs `oper`: `+0.26` | $P_{\text{local}} \approx 0.99$，判为父锚点 |
| `4.2 Provided, however, no party may terminate...`（119 字符） | 长编号只加 `+0.35`，句首命中限定原型 `0.62` | `local`: `+0.24` vs `qual`: `+1.44` | $P_{\text{qual}} \approx 0.97$，判为限定句 |

> 离线版还用词频-逆文档频率（TF-IDF）稀疏向量做原型匹配，也就是给罕见功能词更高权重；当接入预训练神经嵌入器时，会按 `dense_weight = 0.35` 自动混入稠密原型相似度。

### 3.2 GPU 轻量神经方案：`NeuralScopeGraphParser`

为了攻克无显式转折词的隐式例外句，仓库预留了轻量神经解析器接口，可挂载 `DeBERTa-v3-small` 或 `ModernBERT` 两款小模型底座。这两款底座的具体网络结构可按需查阅，不影响理解本项目主线。解析器支持三种模式：

1. **`classifier`**：加载微调五分类模型，输入 `[PREV]...[CUR]...[NEXT]...` 上下文窗口；若带 `edge_head.pt` 则用双线性头挑被限定主句。
2. **`zero_shot_nli`**：借助自然语言推理（NLI）模型，判断两句话是“顺承、矛盾还是无关”，零样本比对五类假设句 `NLI_ROLE_HYPOTHESES`。NLI 任务在本项目中用于裁判审计，详见 [Chapter 5](Chapter5_评测体系_四层实证与上手复现.md)。
3. **`encoder_prototype`**：免训练用编码器隐藏向量与 `ROLE_PROTOTYPES` 算余弦相似度。

### 3.3 三趟线性构图流程

拿到每句概率后，`_assemble_scope_graph_from_predictions` 只需线性扫三遍就建好整篇 CSG：

1. **第一趟**：把规范化章节定位键写入 `section_registry`，中英文统一归一，例如“第四条”映射为 `clause:4`。
2. **第二趟**：维护当前章标题、当前局部标题与最近主干句列表，自动连出块内 `parent_of` 和 `proviso_of` 边。
3. **第三趟**：解析每句的 `cross_ref_keys`，查表连出跨块 `refers_to` 边并跳过自身与直接父标题。

**坦诚边界**：离线原型解析器对不含显式转折词的隐式条件句仍有约 `8.5%` 漏检，这正是后续微调神经解析器的目标。

---

## 四、 小结与下一章预告

现在每篇原始文档都变成了一张可计算的条件作用域图，切分与压缩终于能说同一种“语言”。下一章 [Chapter 3](Chapter3_AMRF切分与父锚点混合检索.md) 将用这张图驱动切分器 `AMRFChunker` 与父锚点混合检索器；先不用提前记它的公式，下章带你一步步手算标题如何做到零串味。

---

## 核心源码精读清单（Stage 2：12.29–12.31）

| 源码文件 | 必读类 / 函数 | 带着问题读源码 |
| --- | --- | --- |
| [models.py](../../src/scoperf/models.py) | `ScopeEdge`、`ConditionalScopeGraph`、`ReceptiveFieldMetadata` | `intra_chunk_edges` 和 `cross_chunk_edges_for` 靠什么条件区分块内边与跨块边？ |
| [scope_graph/prototypes.py](../../src/scoperf/scope_graph/prototypes.py) | `ROLE_PROTOTYPES`、`extract_structural_geometry`、`extract_cross_ref_keys` | 中文“第十二条”会被归一成什么字符串键？ |
| [scope_graph/parser.py](../../src/scoperf/scope_graph/parser.py) | `_SparsePrototypeIndex`、`PrototypeScopeGraphParser._geometry_prior_logits`、`_assemble_scope_graph_from_predictions`、`NeuralScopeGraphParser` | 超过 120 字符且非大纲的句子会受到什么锚点先验惩罚？无向量器时限定句默认挂到哪个主句？ |
| [scope_graph/trainer.py](../../src/scoperf/scope_graph/trainer.py) | `ScopeParserTrainer`、`build_training_examples_from_doc` | 训练样本如何构造 `[PREV]/[CUR]/[NEXT]` 上下文窗口？ |

---

## 附录：术语速查

| 缩写 / 术语 | 英文全称 | 中文译名与一句话解释 |
| --- | --- | --- |
| **RAG** | Retrieval-Augmented Generation | 主线：检索增强生成，出处见 Chapter 1 |
| **LLM** | Large Language Model | 主线：大语言模型 |
| **SSB** | Silent Scope-Breaking | 主线：静默作用域破坏，丢限定导致真值反转 |
| **CSG** | Conditional Scope Graph | 主线：条件作用域图，表达父子、限定与引用 |
| **MI** | Mutual Information | 主线：互信息，衡量消除问题不确定性的收益 |
| **API** | Application Programming Interface | 主线：应用程序编程接口或软件规范 |
| **TF-IDF** | Term Frequency-Inverse Document Frequency | 主线：词频-逆文档频率稀疏加权方法 |
| **NLI** | Natural Language Inference | 预告：自然语言推理，详见 Chapter 5 |
