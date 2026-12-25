# Chapter 4：ScopeRF 门控闭包压缩算法

第一版外挂压缩器 `Provence+ScopeRF v1` 跑完强干扰法律测试后，我们遇到一个尴尬结果：准确率没涨，反而从原版 `Provence` 的 `64.6%` 跌到了 `60.4%`，极性反转率（PFR）从 `7.1%` 恶化到 `17.9%`。这里 PFR 指的是“不压缩原本答对、压完反而答错”的比例；现在不用背公式，详见 [Chapter 5](Chapter5_评测体系_四层实证与上手复现.md)。罪魁祸首竟是两条“看起来很合理”的加分规则——给含否定词和但书的句子盲目加固定分。

本文只解决一个问题：如何在 45% 字符预算内保住父标题、但书和跨块引用，同时彻底消灭干扰句劫持预算与短碎句刷分。

核心思路很直接：`ScopeRFMICompressor v2.2` 用香农留存自信息统一量纲并做凸锐化，仅对过了自适应置信度门控的高分种子句展开原子闭包束，最后按保序策略挑选，源码见 `src/scoperf/compression/scope_rf_mic.py`。

```mermaid
flowchart LR
    A["召回 Top-K 文本块"] --> B["统一比特尺度与凸锐化"]
    B --> C["自适应置信度门控 tau_rel"]
    C --> D["过门控: 展开闭包束 / 未过: 单句"]
    D --> E["保序挑选与三级预算降级"]
```

---

## 一、 统一量纲与凸锐化：别让短碎句挤走黄金条款

**10 秒直觉版**：小语言模型（SLM）输出的互信息（MI）单位是“比特”，回顾见 [Chapter 1](Chapter1_从零理解RAG底层原理与进阶方法.md)；而外部神经剪枝器 `Provence` 输出的是 `0` 到 `1` 的概率，出处见 Chirkova et al., ICLR 2025。把概率也换成“香农留存自信息”比特并平方锐化后，高置信黄金条款会稳稳碾压一堆低分碎片。

### 1.1 独立 SLM 模式的联合感受野 MI（轻讲）

短但书如 `"Provided, however, not during the 12-month Lock-in Period."` 通篇不出现问句动词 `"terminate"`，孤立算 MI 很容易吃亏。因此先从 [Chapter 2](Chapter2_问题定义与条件作用域图建模.md) 生成的 `parent_of` 边找出父标题，拼在一起重算联合 MI：

$$
I_{\text{RF}}(Q; u) = (1 - w_{\text{rf}}) I(Q; u) + w_{\text{rf}} I\big(Q; \text{anchor}(u) \cup u\big)
$$

默认融合权重 `rf_joint_weight` 为 `0.55`，实现见 `_compute_raw_relevance`。举个例子：孤立但书只消除 `0.75` 比特疑惑，拼上父标题 `"Section 4.1 Termination"` 后联合增益升到 `2.00` 比特，加权结果一下跃升至 `1.4375` 比特。

### 1.2 外挂概率统一尺度与凸锐化

对外部概率剪枝器输出的保留概率 $p(u) \in [0, 1]$，`v2.2` 按下式转成效用权重 $w(u)$；SLM 后端则直接对 $I_{\text{RF}}(Q; u)$ 施以同一锐化指数，源码见 `_unit_utility_weights`：

$$
b(u) = -\log_2\!\Big(1 - \min\big(p(u), 1 - \varepsilon\big)\Big), \qquad w(u) = b(u)^{\gamma_{\text{sharp}}}
$$

这一步的作用是拉大高置信证据与边缘噪音的差距，其中防爆截断 $\varepsilon = 0.02$，默认凸锐化指数 `score_sharpening` 为 `2.0`。比如 1 条黄金句 `p = 0.90` 的比特分是 `3.322`，平方后得 `11.035`；而 3 条低分碎句各 `p = 0.50` 平方后合计只有 `3.000`，再也凑不够数挤出黄金句。

---

## 二、 核心机制：自适应置信度门控与原子闭包束

**10 秒直觉版**：旧版 `v1` 给所有带 `shall not` 或 `provided` 的句子一律加 `+0.18` 或 `+0.14`，结果干扰段里一句低分废话从 `0.15` 被抬到 `0.47` 抢走预算。新版像“急诊药箱打包”：先过门控确诊是相关主条款，才把它的父标题、但书和跨块引用整盒带走。

$$
\tau_{\text{rel}} = \max\Big(\tau_{\text{abs}}, \; \tau_{\text{frac}} \cdot \max_{v \in U} s_0(v)\Big), \qquad g(u) = \mathbb{I}\big[s_0(u) \ge \tau_{\text{rel}}\big]
$$

$$
\mathcal{B}(u; S) = \begin{cases} \Big(\{u\} \cup \{\text{parent}(u)\} \cup \text{qualifiers}(u) \cup \{\text{main}(u)\} \cup \text{xref}_{1\text{-hop}}(u)\Big) \setminus S, & g(u) = 1 \\ \{u\}, & g(u) = 0 \end{cases}
$$

> **核心公式点睛**：用无偏原始相关性做动态门控，彻底切断低分干扰句借道但书边劫持预算的通道，源码见 `_compute_confidence_gate` 与 `_closure_bundle`。

1. **符号清单（零幽灵符号）**：
   - $s_0(u)$：候选句无偏原始相关性得分。外挂模式为剪枝概率，SLM 模式为联合 MI 比特。
   - $\tau_{\text{abs}}$：绝对底线。外挂模式默认 `confidence_gate_threshold = 0.25`，SLM 模式默认 `mi_gate_threshold = 0.05`。
   - $\tau_{\text{frac}}$：相对比例系数，默认 `confidence_gate_rel_ratio = 0.45`。若全集最高分高于底线，实现里还会确保 $\tau_{\text{rel}}$ 不超过最高分。
   - $g(u)$：二值门控开关，`1` 为开门展开闭包，`0` 为关门只留单句。
   - $\mathcal{B}(u; S)$：剔除已选集合 $S$ 后的增量闭包束。包含父锚点、双向限定反转句以及最多 `max_cross_ref_units = 2` 个 1 跳跨块引用单元。
2. **为什么这么设计 + 反面推演**：旧版固定加性偏置把概率尺度 `[0, 1]` 和关键词硬绑，干扰段同样富含法务词汇，加分等于给噪音开后门。新版将 `constraint_bonus` 与 `proviso_bonus` 默认全置 `0.0`，低分句既拿不到假高分，也打不开闭包开关。
3. **解决什么具体问题**：根治强干扰多文档下的预算劫持，同时在相关主条款命中时守住完整作用域。
4. **生活类比 + 两组对比手算**：好比急诊打包——确认核心病症才整盒带走主药与禁忌卡，路人甲药盒就算印着“警告”也不拆箱。设最高主句得分 `0.58`，门限 $\tau_{\text{rel}} = \max(0.25, 0.45 \times 0.58) = 0.261$：

| 候选句 | 原始概率 $p$ | 旧 `v1` 加性得分 | 新 `v2.2` 权重 $b^2$ | 门控动作与直觉 |
| --- | ---: | ---: | ---: | --- |
| 目标主条款句 | `0.58` | `0.58` | `1.567` | 大于等于 `0.261`，开门拉回父头与但书 |
| 无关干扰但书 | `0.21` | `0.53`（逼近反杀） | `0.116` | 小于 `0.261`，关门退回单句不劫持 |

> **三级预算优雅降级**：若整束 $\mathcal{B}(u; S)$ 放不进剩余预算，`_feasible_bundle` 依次尝试：先放整束；放不下则丢掉可选的跨块引用 `refers_to` 保住块内闭合；仍放不下且未开 `strict_qualifier_closure` 时，再退回“本句 + 父锚点”。

---

## 三、 保序闭包选择与零退化定理

从 `v2.0` 升级到 `v2.2` 的另一大修补，是默认启用了两项看似克制、实测却极其有效的开关：

1. **默认关闭词面冗余惩罚（`redundancy_penalty = 0.0`）**：旧版用词面重叠度 `Jaccard` 扣分，就是两句话共同词越多扣得越狠。但在法律合同里，同一主题的两条黄金证据句往往高频共用 `"Confidential Information"` 等术语，扣分反而放走了跑题条款。`Jaccard` 计算公式可按需查阅，不影响主线学习。
2. **默认保序原子闭包选择（`ranking_preserving = True`）**：按基础权重 $w(u)$ 严格从高到低遍历，命中门控且有作用域边时原子拉入闭包束，源码见 `_run_ranking_preserving_pass`。这带来一条干净的性质——**零退化定理**：当文档没有任何作用域边时，选择结果在数学上与上游排序器完全一致，绝不会在开放域维基百科上拖后腿。

此外，代码保留了双路预算子模贪心 `_run_greedy_pass` 供消融实验对比。它借鉴经典算法思想，出处见 Khuller-Moss-Naor, 1999，在平滑密度路 $\Delta F / (\text{cost} + 80 \cdot |B|)$ 与纯增益路 $\Delta F$ 之间取总目标更高者，用来缓解长闭包束的长度歧视。预算子模近似比理论证明可按需查阅，不影响主线学习。

### 关键默认参数速查（`v1` vs `v2.2`）

| 参数名 | `v2.2` 默认值 | `v1` 旧值 | 核心变化目的 |
| :--- | :---: | :---: | :--- |
| `constraint_bonus` / `proviso_bonus` | `0.0 / 0.0` | `0.18 / 0.14` | 废除固定加性偏置，消灭噪音劫持 |
| `redundancy_penalty` | `0.0` | `0.25` | 避免高频法律术语误扣第二条黄金句 |
| `score_sharpening` | `2.0` | 无 | 拉开黄金证据与低分碎句差距 |
| `ranking_preserving` | `True` | `False` | 保证无作用域边时零退化 |
| `max_cross_ref_units` | `2` | 无 | 防止跨块引用链吃光预算 |

---

## 四、 小结与下一章预告

到这里，`ScopeRF-RAG v2.2` 的全部核心算法都已拆解完毕。下一章 [Chapter 5](Chapter5_评测体系_四层实证与上手复现.md) 将用反循环评测指标、四层独立实测数据和单卡 RTX 5080 终验结果，检验这些设计到底修没修好负结果，并带你亲手跑通复现命令。

---

## 核心源码精读清单（Stage 4：1.7–1.9）

| 源码文件 | 必读类 / 方法 | 带着问题读源码 |
| --- | --- | --- |
| [compression/scope_rf_mic.py](../../src/scoperf/compression/scope_rf_mic.py) | `_compute_raw_relevance`、`_compute_confidence_gate`、`_unit_utility_weights` | 门控为什么有 `tau_rel = min(tau_rel, max_score)` 这行保护？`external_pruner` 与 SLM 权重计算分支在哪里分岔？ |
| [compression/scope_rf_mic.py](../../src/scoperf/compression/scope_rf_mic.py) | `_closure_bundle`、`_feasible_bundle`、`_run_ranking_preserving_pass`、`_run_greedy_pass` | 当 `gate_open=False` 时 `_closure_bundle` 返回什么？`_feasible_bundle` 三级降级顺序怎么写的？ |
| [compression/baselines.py](../../src/scoperf/compression/baselines.py) | `extract_candidate_units`、`ExternalPrunerBaseline` | 块内缺少父标题时，`extract_candidate_units` 如何注入虚拟父锚点？ |

---

## 附录：术语速查

| 缩写 / 术语 | 英文全称 | 中文译名与一句话解释 |
| --- | --- | --- |
| **SLM** | Small Language Model | 主线：小语言模型，低延迟算条件互信息 |
| **MI** | Mutual Information | 主线：互信息，见 Chapter 1 |
| **CSG** | Conditional Scope Graph | 主线：条件作用域图，见 Chapter 2 |
| **SSB** | Silent Scope-Breaking | 主线：静默作用域破坏，见 Chapter 2 |
| **PFR** | Polarity-Flip Rate | 预告：极性反转率，详见 Chapter 5 |
