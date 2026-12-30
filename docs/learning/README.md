# RAG-NLP 分阶段学习文档总导航（tech-orator v5.1 版）

本目录是 `RAG-NLP`（`ScopeRF-RAG v2.2`）仓库的**分阶段学习与源码精读体系**，所有章节均按最新版 `tech-orator v5.1` 重写，并配套 **5 份每 3 天一次的阶段结课作业**。

> **组员阅读提示**：完整日历排期（2026-12-26 至 2027-01-12，元旦 1.1–1.3 放假，1.13 后计划暂定）见 [STUDY_PLAN.md](STUDY_PLAN.md)。文档里的术语已按三级分流处理：旁支拓展词标注了“可按需查阅，不影响主线”，主线核心词附有直觉与论文/源码引用，后续章节概念做了无痛过渡。

---

## 学习路线图

```text
[Stage 1 · 12.26-12.28] Chapter 1：RAG 底层原理与进阶  ──> Stage 1 结课作业
[Stage 2 · 12.29-12.31] Chapter 2：问题定义与条件作用域图 ──> Stage 2 结课作业
[元旦放假 · 01.01-01.03] 休息与自由消化
[Stage 3 · 01.04-01.06] Chapter 3：AMRF 切分与混合检索   ──> Stage 3 结课作业
[Stage 4 · 01.07-01.09] Chapter 4：ScopeRF 门控闭包压缩  ──> Stage 4 结课作业
[Stage 5 · 01.10-01.12] Chapter 5：评测体系与四层实证    ──> Stage 5 结课作业
[01.13 及以后]          阶段验收与答疑复盘（后续计划暂定）
```

---

## 五章教程与五份结课作业一览

| 阶段 | 日期 | 学习章节（v5.1） | 结课作业（6 选择 + 2 简答，无代码题） |
| :--- | :--- | :--- | :--- |
| **Stage 1** | 12.26–12.28 | [Chapter 1：从零理解 RAG 底层原理与进阶方法](Chapter1_从零理解RAG底层原理与进阶方法.md) | [Stage 1 结课作业](assignments/Stage1_结课作业_RAG底层原理与进阶.md) |
| **Stage 2** | 12.29–12.31 | [Chapter 2：问题定义与条件作用域图建模](Chapter2_问题定义与条件作用域图建模.md) | [Stage 2 结课作业](assignments/Stage2_结课作业_问题定义与条件作用域图.md) |
| **Stage 3** | 01.04–01.06 | [Chapter 3：AMRF 切分与父锚点混合检索](Chapter3_AMRF切分与父锚点混合检索.md) | [Stage 3 结课作业](assignments/Stage3_结课作业_AMRF切分与混合检索.md) |
| **Stage 4** | 01.07–01.09 | [Chapter 4：ScopeRF 门控闭包压缩算法](Chapter4_ScopeRF门控闭包压缩算法.md) | [Stage 4 结课作业](assignments/Stage4_结课作业_ScopeRF门控闭包压缩.md) |
| **Stage 5** | 01.10–01.12 | [Chapter 5：评测体系、四层实证与上手复现](Chapter5_评测体系_四层实证与上手复现.md) | [Stage 5 结课作业](assignments/Stage5_结课作业_评测实证与全链路复现.md) |

---

## 与仓库其他文档的分工

| 文档类别 | 路径 | 职责定位 |
| :--- | :--- | :--- |
| **组员学习总规划** | [STUDY_PLAN.md](STUDY_PLAN.md) | 12.26–1.12 五阶段日程、源码精读总表与作业要求 |
| **作业批阅归档** | [reviews/README.md](reviews/README.md) | 组员各阶段作业原作答转录、批阅得分与优化建议 |
| **项目使用手册** | [../PROJECT_GUIDE.md](../PROJECT_GUIDE.md) | 环境安装、SDK 调用与 AI 编程助手配置 Prompt |
| **实验与验证深度报告** | [../ScopeRF-RAG_实验与验证深度报告.md](../ScopeRF-RAG_实验与验证深度报告.md) | 完整消融矩阵、统计检验与反循环审计细节 |
| **课程结题报告** | [../../deliverables/ScopeRF-RAG_项目结题报告.md](../../deliverables/ScopeRF-RAG_项目结题报告.md) | 正式学术提交终稿 |
| **离线交互演示台** | [../../deliverables/ScopeRF-RAG_原理交互演示台.html](../../deliverables/ScopeRF-RAG_原理交互演示台.html) | 浏览器双击交互体验切分能量与门控闭包 |
