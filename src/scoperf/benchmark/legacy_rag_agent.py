"""Backward-compatible loader for the original rag-agent 4-document + 60-query benchmark."""

from __future__ import annotations

import os
import re
from pathlib import Path

from scoperf.models import AtomicUnit, RetrievalQuery

from .legal_loader import CorpusDocument

_CN_MAJOR_RE = re.compile(r"^[一二三四五六七八九十]+、\s*\S+")
_MD_HEADING_RE = re.compile(r"^#{1,3}\s+\S+")
_ITEM_HEADER_RE = re.compile(r"^\d+\.\s+\S+")
_CODE_LINE_RE = re.compile(
    r"^(?:def\s+|class\s+|import\s+|from\s+|if\s+|elif\s+|else:|for\s+|while\s+|"
    r"try:|except|finally:|with\s+|return\b|print\(|@|\s{4,}\S|#\s*[^\u4e00-\u9fff]|"
    r"[a-zA-Z_][a-zA-Z0-9_]*\s*=|'''|\"\"\")"
)
_WASH_CARE_CONT_RE = re.compile(r"^(?:洗涤|养护|-\s|示例|\s+-)")


def _split_into_atomic_strings(raw_text: str, doc_id: str) -> list[str]:
    lines = [ln.rstrip() for ln in raw_text.splitlines()]
    units: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        if (
            _CN_MAJOR_RE.match(stripped)
            or _MD_HEADING_RE.match(stripped)
            or _ITEM_HEADER_RE.match(stripped)
            or _CODE_LINE_RE.match(ln)
            or doc_id == "size_guide"
        ):
            units.append(stripped if not ln.startswith("    ") else ln)
        else:
            parts = [p.strip() for p in re.split(r"(?<=[。！？])", stripped) if p.strip()]
            units.extend(parts if parts else [stripped])
    return units


def _annotate_gold_units(doc_id: str, unit_strings: list[str]) -> list[AtomicUnit]:
    gold_units: list[AtomicUnit] = []
    current_h1: tuple[int, str] | None = None
    current_item: tuple[int, str] | None = None
    in_code_run = False

    for idx, text in enumerate(unit_strings):
        stripped = text.strip()
        role = "body"
        is_gold_boundary = idx == 0
        is_continuation = False
        parent_idx: int | None = None
        parent_text = ""

        if _CN_MAJOR_RE.match(stripped) or _MD_HEADING_RE.match(stripped):
            role = "h1"
            current_h1 = (idx, stripped)
            current_item = None
            is_gold_boundary = True
            in_code_run = False
        elif _ITEM_HEADER_RE.match(stripped):
            role = "item_header"
            current_item = (idx, stripped)
            is_gold_boundary = True
            in_code_run = False
            if current_h1 is not None:
                parent_idx, parent_text = current_h1
        elif _CODE_LINE_RE.match(text):
            role = "code_block"
            is_gold_boundary = False
            is_continuation = in_code_run or (idx > 0)
            in_code_run = True
            if current_item is not None:
                parent_idx, parent_text = current_item
            elif current_h1 is not None:
                parent_idx, parent_text = current_h1
        else:
            in_code_run = False
            if doc_id == "size_guide":
                role = "rule"
                is_gold_boundary = idx == 0
            else:
                role = "body"
                is_gold_boundary = False
                if _WASH_CARE_CONT_RE.match(stripped):
                    is_continuation = True
                if current_item is not None:
                    parent_idx, parent_text = current_item
                elif current_h1 is not None:
                    parent_idx, parent_text = current_h1

        gold_units.append(
            AtomicUnit(
                unit_id=f"{doc_id}::u{idx:04d}",
                doc_id=doc_id,
                index=idx,
                text=stripped,
                role=role,
                parent_index=parent_idx,
                parent_text=parent_text,
                is_gold_boundary=is_gold_boundary,
                is_continuation=is_continuation,
            )
        )
    return gold_units


def load_legacy_rag_agent_corpus(repo_root: str | os.PathLike[str]) -> dict[str, CorpusDocument]:
    root = Path(repo_root)
    doc_specs = [
        ("washing_care", "洗涤养护指南", root / "P4_RAG项目案例" / "data" / "洗涤养护.txt"),
        ("size_guide", "服装尺码推荐", root / "P4_RAG项目案例" / "data" / "尺码推荐.txt"),
        ("color_matching", "服装颜色搭配", root / "P4_RAG项目案例" / "data" / "颜色选择.txt"),
        ("python_basics", "Python基础语法", root / "P3_LangChainRAG开发" / "data" / "Python基础语法.txt"),
    ]
    corpus: dict[str, CorpusDocument] = {}
    for doc_id, title, path in doc_specs:
        raw_text = path.read_text(encoding="utf-8")
        units = _split_into_atomic_strings(raw_text, doc_id)
        corpus[doc_id] = CorpusDocument(
            doc_id=doc_id,
            title=title,
            file_path=str(path),
            raw_text=raw_text,
            gold_units=_annotate_gold_units(doc_id, units),
        )
    return corpus


def _find_unit_ids(doc: CorpusDocument, *substrings: str) -> list[str]:
    found: list[str] = []
    for sub in substrings:
        matched = [u.unit_id for u in doc.gold_units if sub in u.text]
        if not matched:
            raise ValueError(f"Benchmark anchor '{sub}' not found in doc '{doc.doc_id}'")
        for uid in matched:
            if uid not in found:
                found.append(uid)
    return found


def build_legacy_queries(corpus: dict[str, CorpusDocument]) -> list[RetrievalQuery]:
    wash = corpus["washing_care"]
    size = corpus["size_guide"]
    color = corpus["color_matching"]
    py = corpus["python_basics"]

    raw_specs = [
        ("q01", "单点事实：冰丝连衣裙清洗时浸泡不能超过几分钟？", wash, ("冰丝材质", "禁止长时间浸泡（≤10分钟）"), ["冰丝材质"], ["≤10分钟"]),
        ("q02", "纯棉T恤第一次洗怎样固色？", wash, ("纯棉材质", "首次洗加少许盐固色"), ["纯棉材质"], ["盐固色"]),
        ("q03", "灯芯绒裤子熨烫时需要注意什么方向？", wash, ("灯芯绒材质", "顺绒方向熨烫"), ["灯芯绒材质"], ["顺绒方向"]),
        ("q04", "雪纺材质衣服折叠收纳时怎么防止粘连？", wash, ("雪纺材质", "垫一层薄纸，防止粘连"), ["雪纺材质"], ["薄纸"]),
        ("q05", "衣服沾上血渍应该怎么处理？", wash, ("血渍用冷水浸泡",), [], ["冷水"]),
        ("q06", "商务会议或面试等正式场合首选什么颜色的服装？", color, ("正式场合（商务会议/面试）",), [], ["深色系"]),
        ("q07", "瘦小体型适合穿什么色系来显得更饱满？", color, ("瘦小体型：",), [], ["浅色系", "暖色系"]),
        ("q08", "Python中如何创建一个空集合？", py, ("空集合需用 set()",), ["基本数据类型"], ["set()"]),
        ("q09", "Python里整除运算符//和取模运算符%的示例结果是什么？", py, ("整除（向下取整）", "取模（求余数）"), ["算术运算符"], ["//", "%"]),
        ("q10", "Python中判断两个变量是否指向同一内存对象用什么运算符？", py, ("身份运算符：用于判断两个变量是否指向同一个内存对象",), ["运算符"], ["is"]),
        ("q11", "Python如何用with语句读取test.txt文件全部内容？", py, ("示例1（读取文件）：", 'with open("test.txt", "r"'), ["上下文管理器（with 语句）"], ["with open"]),
        ("q12", "Python中哪个高级数据结构适合高效实现队列和栈的两端增删？", py, ("双端队列（deque）",), ["高级数据结构"], ["deque"]),
        ("q13", "真丝衬衫用蒸汽熨烫时距离面料应该保持多远？", wash, ("1. 真丝材质（夏季连衣裙、衬衫）", "距离面料1-2cm"), ["1. 真丝材质（夏季连衣裙、衬衫）"], ["1-2cm"]),
        ("q14", "针织棉开衫洗完为什么不能悬挂晾干？", wash, ("3. 针织棉材质（春季针织衫、薄开衫）", "平铺阴干，避免悬挂拉伸领口"), ["3. 针织棉材质（春季针织衫、薄开衫）"], ["平铺阴干", "避免悬挂"]),
        ("q15", "春季轻薄化纤防晒衣清洗时怎么减少静电？", wash, ("4. 轻薄化纤材质（春季风衣、防晒衣）", "清洗时加柔顺剂减少静电"), ["4. 轻薄化纤材质（春季风衣、防晒衣）"], ["柔顺剂"]),
        ("q16", "秋季羊毛衫收纳时如何防止虫蛀？", wash, ("1. 羊毛/羊绒材质（秋季羊毛衫、薄羊绒大衣）", "放防虫蛀剂（樟脑丸、薰衣草香包）"), ["1. 羊毛/羊绒材质（秋季羊毛衫、薄羊绒大衣）"], ["防虫蛀剂"]),
        ("q17", "厚牛仔外套第一次洗如何固色？", wash, ("2. 厚牛仔材质（秋季牛仔外套、厚牛仔裤）", "首次洗盐水浸泡30分钟固色"), ["2. 厚牛仔材质（秋季牛仔外套、厚牛仔裤）"], ["30分钟"]),
        ("q18", "麂皮绒夹克表面有灰尘怎么清理？", wash, ("4. 麂皮绒材质（秋季麂皮绒外套、夹克）", "表面灰尘用软毛刷轻轻刷除"), ["4. 麂皮绒材质（秋季麂皮绒外套、夹克）"], ["软毛刷"]),
        ("q19", "冬季羽绒服晾晒时怎么恢复蓬松？", wash, ("1. 羽绒服材质（冬季羽绒服、羽绒马甲）", "晾晒时轻轻拍打恢复蓬松"), ["1. 羽绒服材质（冬季羽绒服、羽绒马甲）"], ["拍打"]),
        ("q20", "加绒牛仔裤为什么不能长时间浸泡？", wash, ("3. 加绒牛仔材质（冬季加绒牛仔裤、加绒牛仔外套）", "减少绒层脱落"), ["3. 加绒牛仔材质（冬季加绒牛仔裤、加绒牛仔外套）"], ["避免长时间浸泡", "绒层脱落"]),
        ("q21", "Python中函数的**kwargs参数会把参数打包成什么类型？", py, ("**kwargs：接收任意个数的关键字参数",), ["2.  函数参数"], ["字典"]),
        ("q22", "Python try-except-else-finally中finally代码块何时执行？", py, ("finally:", "无论是否出现异常都必须执行的代码块"), ["2.  异常处理语法"], ["无论是否出现异常"]),
        ("q23", "Python多进程在Windows系统下编写时必须加什么判断？", py, ("2.  多进程：适用于CPU密集型任务", 'if __name__ == "__main__":'), ["2.  多进程"], ["__main__"]),
        ("q24", "Python文件打开模式中r+和w+有什么核心区别？", py, ("r+：读写模式，文件不存在报错", "w+：读写模式，文件不存在创建，文件存在清空原有内容"), ["1.  文件打开与关闭"], ["不存在报错", "清空原有内容"]),
        ("q25", "厚羊毛大衣可以水洗或者用洗衣机轻柔模式洗吗？", wash, ("2. 厚羊毛大衣材质（冬季羊毛大衣、毛呢外套）", "禁止水洗、机洗"), ["2. 厚羊毛大衣材质（冬季羊毛大衣、毛呢外套）"], ["必须干洗", "禁止水洗、机洗"]),
        ("q26", "真丝连衣裙清洗时有哪些绝对禁止的操作？", wash, ("1. 真丝材质（夏季连衣裙、衬衫）", "禁止搓揉、拧绞、漂白"), ["1. 真丝材质（夏季连衣裙、衬衫）"], ["禁止搓揉、拧绞、漂白"]),
        ("q27", "保暖内衣清洗和德绒熨烫分别有哪些禁忌？", wash, ("4. 保暖内衣材质（纯棉保暖内衣、德绒保暖内衣）", "禁止使用漂白剂", "德绒材质避免高温熨烫"), ["4. 保暖内衣材质（纯棉保暖内衣、德绒保暖内衣）"], ["禁止使用漂白剂", "避免高温熨烫"]),
        ("q28", "冬天的羽绒服可以用压缩袋抽到最紧来收纳吗？", wash, ("1. 羽绒服材质（冬季羽绒服、羽绒马甲）", "压缩袋勿过度压缩"), ["1. 羽绒服材质（冬季羽绒服、羽绒马甲）"], ["勿过度压缩"]),
        ("q29", "人造麂皮绒衣服能不能用洗衣机清洗或漂白？", wash, ("4. 麂皮绒材质（秋季麂皮绒外套、夹克）", "禁止机洗、漂白、用力拧绞"), ["4. 麂皮绒材质（秋季麂皮绒外套、夹克）"], ["禁止机洗、漂白"]),
        ("q30", "黄皮穿衣应该绝对避开哪类颜色？为什么？", color, ("黄皮/暖黄皮：", "黄皮避免冷调粉色和紫色"), ["1.  肤色与服装颜色搭配原则"], ["避免冷调荧光色", "避免冷调粉色"]),
        ("q31", "黑皮人群选颜色要避免哪些色彩？", color, ("黑皮：", "黑皮避免荧光色"), ["1.  肤色与服装颜色搭配原则"], ["避免暗沉的土黄色", "避免荧光色"]),
        ("q32", "丰满体型穿衣应避免什么搭配组合？", color, ("丰满体型：",), ["3.  体型与服装颜色修饰技巧"], ["避免紧身+亮色"]),
        ("q33", "正式场合穿衣颜色数量有什么禁忌？", color, ("正式场合避免超过三种颜色搭配",), ["5.  颜色搭配禁忌"], ["避免超过三种"]),
        ("q34", "Python中from math import *为什么不推荐使用？", py, ("from math import *（不推荐，容易出现命名冲突）",), ["1.  模块"], ["不推荐", "命名冲突"]),
        ("q35", "Python中读写二进制文件时open()还需要指定encoding吗？", py, ("带 b 的模式（如 rb、wb）：二进制模式",), ["1.  文件打开与关闭"], ["无需指定 encoding"]),
        ("q36", "Python多线程为什么无法充分利用多核跑CPU密集型任务？", py, ("1.  多线程：适用于IO密集型任务",), ["## 十六、多线程与多进程"], ["受GIL", "同一时间只有一个线程"]),
        ("q37", "身高158cm，体重85斤应该选什么尺码？", size, ("建议尺码S。",), [], ["S"]),
        ("q38", "身高168cm，体重110斤推荐什么尺码？", size, ("建议尺码M。",), [], ["M"]),
        ("q39", "身高172cm，体重128斤穿什么码合适？", size, ("建议尺码L。",), [], ["L"]),
        ("q40", "身高175cm，体重140斤建议买多大尺码？", size, ("建议尺码XL。",), [], ["XL"]),
        ("q41", "身高179cm，体重160斤应该买什么尺码？", size, ("建议尺码2XL。",), [], ["2XL"]),
        ("q42", "我的体重180斤，身高182cm，尺码推荐是什么？", size, ("建议尺码3XL。", "建议尺码4XL。"), [], ["3XL", "4XL"]),
        ("q43", "身高192cm，体重215斤需要穿什么尺码？", size, ("建议尺码5XL。",), [], ["5XL"]),
        ("q44", "手洗羊毛羊绒衫时水温最高不能超过多少度？浸泡多久？", wash, ("1. 羊毛/羊绒材质（秋季羊毛衫、薄羊绒大衣）", "水温≤20℃，浸泡≤15分钟"), ["1. 羊毛/羊绒材质（秋季羊毛衫、薄羊绒大衣）"], ["≤20℃", "≤15分钟"]),
        ("q45", "手洗真丝和针织棉的水温上限分别要求多少度？", wash, ("3. 针织棉材质（春季针织衫、薄开衫）", "水温≤25℃", "1. 真丝材质（夏季连衣裙、衬衫）", "手洗用真丝专用中性洗涤剂，水温≤25℃"), ["3. 针织棉材质（春季针织衫、薄开衫）", "1. 真丝材质（夏季连衣裙、衬衫）"], ["≤25℃"]),
        ("q46", "春季轻薄化纤风衣机洗时的适宜水温范围是多少？", wash, ("4. 轻薄化纤材质（春季风衣、防晒衣）", "水温30-40℃"), ["4. 轻薄化纤材质（春季风衣、防晒衣）"], ["30-40℃"]),
        ("q47", "棉麻材质的洗涤和养护全流程是什么？", wash, ("2. 棉麻材质（夏季T恤、阔腿裤、衬衫）", "水温≤30℃", "收纳前熨烫平整"), ["2. 棉麻材质（夏季T恤、阔腿裤、衬衫）"], ["浅色与深色分开洗", "阳光下晾晒"]),
        ("q48", "薄牛仔和厚牛仔在清洗和晾晒上有什么共同点？", wash, ("2. 薄牛仔材质（春季牛仔裤、牛仔外套）", "翻面清洗减少褪色", "2. 厚牛仔材质（秋季牛仔外套、厚牛仔裤）", "翻面阴干，避免暴晒"), ["2. 薄牛仔材质（春季牛仔裤、牛仔外套）", "2. 厚牛仔材质（秋季牛仔外套、厚牛仔裤）"], ["翻面", "≤30℃"]),
        ("q49", "怎么通过颜色搭配显瘦又显高？", color, ("显瘦搭配：", "显高搭配："), ["3.  体型与服装颜色修饰技巧"], ["深色系", "上浅下深"]),
        ("q50", "春、夏、秋、冬四季分别适合什么服装颜色？", color, ("春季：", "夏季：", "秋季：", "冬季："), ["4.  季节与服装颜色选择"], ["樱花粉", "冷色调和浅色系", "大地色系", "深色系"]),
        ("q51", "Python中装饰器的基本概念和开放封闭原则是什么，有哪些常用内置装饰器？", py, ("1.  概念：装饰器是一个函数", "3.  常用内置装饰器："), ["## 十三、装饰器"], ["开放封闭原则"]),
        ("q52", "Python变量命名规则以及字符串为什么不可变？", py, ("1.  变量定义：", "字符串不可变：一旦创建，无法修改单个字符"), ["## 二、变量与数据类型"], ["字母、数字、下划线", "不可变"]),
        ("q53", "Python多线程和多进程各自适用什么任务场景，分别用什么模块？", py, ("1.  多线程：适用于IO密集型任务", "2.  多进程：适用于CPU密集型任务"), ["## 十六、多线程与多进程"], ["threading", "multiprocessing"]),
        ("q54", "长期存放衣物以及不同材质衣物混洗时有哪些通用养护注意事项？", wash, ("1. 不同材质衣物分开清洗", "4. 长期存放的衣物"), ["五、通用养护小贴士"], ["分开清洗", "完全干燥"]),
        ("q55", "量子纠缠在超导量子比特中的退相干时间如何测量？", None, (), [], []),
        ("q56", "微波炉里可以放不锈钢饭盒直接加热三分钟吗？", None, (), [], []),
        ("q57", "汽车发动机正时皮带一般多少万公里需要更换？", None, (), [], []),
        ("q58", "如何配置Nginx反向代理WebSocket长连接的超时时间？", None, (), [], []),
        ("q59", "房贷LPR利率下调后等额本息每月还款额怎么计算？", None, (), [], []),
        ("q60", "急性阑尾炎术后三天饮食需要注意哪些流食禁忌？", None, (), [], []),
    ]

    queries: list[RetrievalQuery] = []
    for qid, question, doc, anchors, parents, constraints in raw_specs:
        idx_num = int(qid[1:])
        category = (
            "single_fact" if idx_num <= 12
            else "anaphora_parent" if idx_num <= 24
            else "negation_constraint" if idx_num <= 36
            else "numerical_boundary" if idx_num <= 46
            else "multi_aspect" if idx_num <= 54
            else "out_of_domain"
        )
        if doc is None:
            queries.append(RetrievalQuery(query_id=qid, question=question, category=category, doc_id=None, is_ood=True))
        else:
            queries.append(
                RetrievalQuery(
                    query_id=qid,
                    question=question,
                    category=category,
                    doc_id=doc.doc_id,
                    gold_unit_ids=_find_unit_ids(doc, *anchors),
                    required_parent_texts=parents,
                    required_constraints=constraints,
                    is_ood=False,
                )
            )
    return queries
