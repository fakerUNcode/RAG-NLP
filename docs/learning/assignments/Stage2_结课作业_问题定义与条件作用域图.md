# Stage 2 结课作业：问题定义与条件作用域图建模

| 作业信息 | 内容 |
| :--- | :--- |
| 对应阶段 | Stage 2（2026-12-29 至 2026-12-31） |
| 截止时间 | 2026-12-31 22:00 |
| 考核范围 | [Chapter 2](../Chapter2_问题定义与条件作用域图建模.md) + `models.py`、`scope_graph/prototypes.py`、`scope_graph/parser.py`、`scope_graph/trainer.py` |
| 建议用时 | 45–60 分钟 |
| 提交格式 | 新建 `Stage2_姓名.md` 提交至组内指定位置，不要直接覆盖本题干 |

---

## 一、 选择题（共 7 题：1–5 单选，6–7 多选）

**1.** 下列哪种情况最准确地描述了“静默作用域破坏 SSB”？
- A. 程序抛出 `IndexError` 导致问答中断
- B. 检索耗时超过 10 秒超时
- C. 保留了语法通顺的主干规则，却误删了父标题或但书，导致答案真值极性反转
- D. 向量库磁盘空间不足

**2.** 在 `src/scoperf/models.py` 的领域无关标准角色中，医疗指南里的“妊娠期禁忌症”与技术规范里的“`DEPRECATED` 警告”统一对应哪一类？
- A. `scope_anchor_major`
- B. `scope_anchor_local`
- C. `qualifier`
- D. `continuation`

**3.** `ScopeRF-RAG v2.2` 放弃早期 `v0.1` 纯法律硬编码正则的两个核心原因是：
- A. 正则会让 CPU 温度过高，且不支持 Python 3.12
- B. 跨领域泛化脆弱，且易引发同源规则循环评测质疑
- C. 正则无法处理英文字符
- D. 正则必须连接 GPU 才能运行

**4.** 【单选 · 源码核验】阅读 `src/scoperf/scope_graph/parser.py` 中的 `PrototypeScopeGraphParser._geometry_prior_logits`，对于长度超过 95 字符的带编号正文长句（命中 `is_local_outline` 但非 `is_short_title_like`），`local` 锚点项加分是多少？
- A. `+1.45`
- B. `+0.35`
- C. `+2.40`
- D. `-1.50`

**5.** 【单选 · 源码核验】阅读 `_SparsePrototypeIndex.score_roles`，为什么它要把“整句”和“句首引导子句”分别打分再取 `np.maximum`？
- A. 让计算量翻倍以测试 CPU 性能
- B. 防止长句后半段的大量普通词稀释句首转折或限定词
- C. 把所有句子的得分强制归零
- D. 专门跳过英文句子

**6.** 【多选】`ConditionalScopeGraph` 中统一封装的三类规范有向边关系 `canonical_relation` 包括：
- A. `parent`（对应 `parent_of`）
- B. `qualifies`（对应 `proviso_of` / `qualifies`）
- C. `cross_ref`（对应 `refers_to` / `defined_in`）
- D. `similar_to`（对应余弦相似度）

**7.** 【多选】`NeuralScopeGraphParser` 支持的三种推理模式包括：
- A. `classifier`
- B. `zero_shot_nli`
- C. `encoder_prototype`
- D. `regex_only`

---

## 二、 简答题（共 3 题）

**1.（原理解析与反面推演）** 为什么 `ROLE_PROTOTYPES` 强调“话题中立”，只放话语功能与模态词而不塞具体行业业务词？如果 `PrototypeScopeGraphParser._geometry_prior_logits` 不区分短标题和超 95 字符的编号长正文句，会对后续切分和压缩造成什么具体故障？

**2.（案例与概率推演）** 给定如下 4 句合同文本：
- `u0`: `ARTICLE IV. TERMINATION`
- `u1`: `Section 4.1 Termination for Convenience`
- `u2`: `Either party may terminate upon 60 days written notice, see Note 12.`
- `u3`: `Provided, however, no termination is allowed during the initial 12 months.`
请写出 `_assemble_scope_graph_from_predictions` 三趟构图后产生的角色标签、块内 `parent_of` 与 `proviso_of` 边，以及 `u2` 发出的跨块引用键是什么。

**3.（核心源码追踪）** 打开 `src/scoperf/scope_graph/prototypes.py` 和 `src/scoperf/scope_graph/parser.py`：
- 查看 `_normalize_zh_num` 与 `extract_section_keys`，中文“第十二条”和英文 `Clause 12` 分别归一成什么键？
- 在 `_assemble_scope_graph_from_predictions` 中，Pass 2 在**无向量器且无神经边头**时，限定句 `qualifier` 默认挂到哪一个主干句上？

---

## 三、 附：参考答案与评分要点

> 请独立完成后再对照本节自查。

### 选择题答案

1. **C**：SSB 的特征是语法流畅、看似有据，但关键限定丢失导致结论极性反转。
2. **C**：`qualifier` 统一覆盖法律但书、医疗禁忌、金融免责与 API 废弃警告。
3. **B**：领域正则既难以跨行业迁移，也会削弱评测客观性。
4. **B**：短编号标题加 `+1.45`，超过 95 字符的长编号正文只加 `+0.35`，防止误判为父锚点。
5. **B**：双视角最大池化可避免句首 `Provided, however` 等信号被长句内容词淹没。
6. **A、B、C**：`similar_to` 不是条件作用域图定义的关系边。
7. **A、B、C**：`NeuralScopeGraphParser` 仅接受这三种模式，其余直接抛 `ValueError`。

### 简答题采分要点

1. **话题中立与长编号惩罚（满分 10 分）**：
   - 若原型塞满行业词，会把同话题无关句误判为限定句或标题，污染图结构（5 分）。
   - 若所有编号句一律加 `+1.45`，长正文条文会被误判为 `scope_anchor_local`，切分时凭空多切、构图时产生假父边（5 分）。
2. **三趟构图推演（满分 10 分）**：
   - 角色：`u0`=`scope_anchor_major`，`u1`=`scope_anchor_local`，`u2`=`operative`，`u3`=`qualifier`（4 分）。
   - 边：`u0 -> u1`（`parent_of`），`u1 -> u2`（`parent_of`），`u1 -> u3`（`parent_of`），`u2 -> u3`（`proviso_of` / `qualifies`）（4 分）。
   - 跨块引用键：`u2` 提取 `note:12`，若 `section_registry` 存在 `note:12` 则连出 `refers_to` 边（2 分）。
3. **源码追踪（满分 10 分）**：
   - “第十二条”通过 `_normalize_zh_num("十二") -> "12"` 归一为 `clause:12`；`Clause 12` 同样归一为 `clause:12`（5 分）。
   - 无 `edge_scorer_fn` 且无 `unit_embeddings` 时，默认挂载到 `section_operatives[-1]`，即当前小节内最近出现的主干句（5 分）。
