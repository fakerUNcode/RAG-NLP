"""Zero-dependency live HTTP server bridging the web demo UI to real `src/scoperf` algorithms.

Usage:
    python scripts/live_demo_server.py --port 8765
    (or double-click `启动实时算法演示.bat` on Windows)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.local_offline import (
    InterpolatedNgramEntropyScorer,
    LocalTfidfSvdEmbedder,
)
from scoperf.benchmark import load_legal_sandbox
from scoperf.chunking import (
    AMRFChunker,
    FixedCharChunker,
    SymmetricSemanticChunker,
    infer_unsupervised_role,
    is_proviso_text,
)
from scoperf.compression import IsolatedMICompressor, ScopeRFMICompressor
from scoperf.models import Chunk

UI_HTML_PATH = _REPO_ROOT / "deliverables" / "live_demo_ui.html"

EXAMPLES = [
    {
        "id": "zh_termination",
        "label": "例 1 · 中文合同（提前解约与但书）",
        "query": "协议生效第 6 个月，提前 60 天书面通知能否无故解约？",
        "expected_hint": "正确结论：禁止解约（12 个月锁定期但书反转主句）",
        "text": (
            "第三条 数据加密与存储\n"
            "乙方应当对甲方敏感个人信息采用国密 SM4 或 AES-256 加密存储，并实施最小权限访问控制。\n"
            "未经甲方事先书面同意，乙方不得将甲方数据存储于境外服务器。\n"
            "第四条 协议提前解除条件\n"
            "本协议合作期限为三年，任何一方如需无故提前解除本协议，应当提前60日书面通知对方并结清已产生费用。\n"
            "但是，在协议生效后的前12个月锁定期内，任何一方均不得行使无故提前解除权。\n"
            "第五条 通知送达方式\n"
            "本协议项下任何书面通知均可通过特快专递或双方指定企业邮箱送达。"
        ),
    },
    {
        "id": "en_msa_cap",
        "label": "例 2 · 英文 MSA（赔偿上限与例外）",
        "query": "Does the $500,000 liability cap apply to breaches of confidentiality?",
        "expected_hint": "正确结论：不适用（Notwithstanding 例外条款取消上限）",
        "text": (
            "Section 4.1 Termination for Convenience.\n"
            "Either Party may terminate this Agreement for convenience by delivering written notice at least 60 calendar days prior.\n"
            "Provided, however, that neither Party may exercise termination for convenience during the Initial Lock-in Period of twelve (12) months.\n"
            "Section 5.1 General Liability Cap.\n"
            "Each Party's aggregate cumulative liability shall not exceed the fees paid during the preceding 12 months or $500,000, whichever is less.\n"
            "Notwithstanding anything to the contrary in this Section 5.1, the liability cap shall not apply to breaches of confidentiality or willful misconduct."
        ),
    },
    {
        "id": "zh_audit_incident",
        "label": "例 3 · 合规审计（72h 通报与突击审计）",
        "query": "如果发生涉及12万条个人敏感信息的泄露，且上一年发生过安全事件，通报时限和审计费用怎么算？",
        "expected_hint": "正确结论：必须 24 小时内报告；可随时突击审计且费用由乙方承担",
        "text": (
            "第三条 安全事件应急通报\n"
            "乙方应当在确认安全事件发生后的72小时内，以书面形式向甲方通报事件原因、受影响范围及处置方案。\n"
            "但是，如涉及个人敏感信息超过10万条的重大安全事件，乙方必须在确认后的24小时内同步向监管部门报告。\n"
            "第四条 甲方合规审计权\n"
            "甲方每年可发起一次常规年度合规审计，应当提前10个工作日书面通知，审计费用原则上由甲方承担。\n"
            "但以下情形除外：若乙方在上一年度发生过安全事件或重大违约，甲方可随时启动专项突击审计且合理费用由乙方承担。"
        ),
    },
]


class LiveScopeRFEngine:
    """Wraps real `src/scoperf` modules for millisecond live interactive computation."""

    def __init__(self) -> None:
        corpus, _ = load_legal_sandbox(_REPO_ROOT / "data" / "legal_sandbox")
        base_texts = [u.text for doc in corpus.values() for u in doc.gold_units]
        for ex in EXAMPLES:
            base_texts.extend(self._split_raw_lines(ex["text"]))
        self.base_texts = base_texts
        self.embedder = LocalTfidfSvdEmbedder(max_dim=192, min_df=1).fit(base_texts)
        self.scorer = InterpolatedNgramEntropyScorer(smoothing=0.35, context_mix=0.68).fit(base_texts)

    @staticmethod
    def _split_raw_lines(raw_text: str) -> list[str]:
        units: list[str] = []
        for ln in raw_text.splitlines():
            s = ln.strip()
            if not s:
                continue
            # If user pastes a single paragraph with multiple sentences, split cleanly
            if len(s) > 160 and not re.match(r"^(?:第[一二三四五六七八九十0-9]+[章条]|Section\s+\d|ARTICLE\s+)", s, re.I):
                parts = re.split(r"(?<=[。！？；.!?;])\s*(?=\S)", s)
                units.extend([p.strip() for p in parts if p.strip()])
            else:
                units.append(s)
        return units

    @staticmethod
    def _diagnose_chunks(chunks: list[Chunk], roles: list[str]) -> dict:
        """Evaluates chunking quality diagnostics purely from unsupervised structural roles."""
        proviso_severed = 0
        contaminated = 0
        total_provisos = sum(1 for r in roles if r == "proviso")
        unit_to_chunk: dict[int, int] = {}

        for c_idx, ch in enumerate(chunks):
            for u_idx in ch.unit_indices:
                unit_to_chunk[u_idx] = c_idx
            headers_in = [u_idx for u_idx in ch.unit_indices if roles[u_idx] in ("h1", "item_header")]
            if len(headers_in) > 1:
                contaminated += 1
            elif len(headers_in) == 1:
                h_pos = headers_in[0]
                if any(u_idx < h_pos and roles[u_idx] in ("body", "proviso") for u_idx in ch.unit_indices):
                    contaminated += 1

        for idx, r in enumerate(roles):
            if r == "proviso" and idx > 0:
                if unit_to_chunk.get(idx) != unit_to_chunk.get(idx - 1):
                    proviso_severed += 1

        return {
            "chunk_count": len(chunks),
            "total_provisos": total_provisos,
            "proviso_severed": proviso_severed,
            "contaminated_chunks": contaminated,
        }

    @staticmethod
    def _serialize_chunks(chunks: list[Chunk], roles: list[str], all_lines: list[str]) -> list[dict]:
        serialized: list[dict] = []
        for c_idx, ch in enumerate(chunks):
            edges = []
            if ch.rf_meta and ch.rf_meta.scope_edges:
                for e in ch.rf_meta.scope_edges:
                    src_txt = all_lines[e.src_unit_index][:14] if e.src_unit_index < len(all_lines) else ""
                    dst_txt = all_lines[e.dst_unit_index][:14] if e.dst_unit_index < len(all_lines) else ""
                    edges.append(
                        {
                            "relation": e.relation,
                            "src_idx": e.src_unit_index,
                            "dst_idx": e.dst_unit_index,
                            "label": (
                                f"parent_of: {src_txt} → 正文"
                                if e.relation == "parent_of"
                                else f"proviso_of: 主干 ↔ {dst_txt}…"
                            ),
                        }
                    )
            serialized.append(
                {
                    "chunk_id": f"卡片 {c_idx + 1}",
                    "parent_header": ch.rf_meta.parent_header if ch.rf_meta else "",
                    "char_len": len(ch.text),
                    "units": [
                        {
                            "index": u_idx,
                            "text": all_lines[u_idx],
                            "role": roles[u_idx],
                        }
                        for u_idx in ch.unit_indices
                    ],
                    "edges": edges,
                }
            )
        return serialized

    def analyze(self, raw_text: str, query: str = "", budget: float = 0.45) -> dict:
        t0 = time.perf_counter()
        lines = self._split_raw_lines(raw_text)
        if not lines:
            return {"error": "请输入至少两行合同或条款文本。"}

        # Adapt embedder if user pasted brand-new vocabulary not in base_texts
        embedder = LocalTfidfSvdEmbedder(max_dim=192, min_df=1).fit(self.base_texts + lines)
        roles = [
            "proviso" if is_proviso_text(ln) and infer_unsupervised_role(ln) not in ("h1", "item_header")
            else infer_unsupervised_role(ln)
            for ln in lines
        ]

        # 1. FixedChar baseline (adaptive demo chunk_size so mechanical cut visibly operates on short excerpts)
        total_chars = sum(len(x) for x in lines)
        fixed_size = max(70, min(220, int(total_chars * 0.42)))
        t_f0 = time.perf_counter()
        fixed_chunks = FixedCharChunker(chunk_size=fixed_size, chunk_overlap_units=0).chunk("live", lines)
        fixed_ms = round((time.perf_counter() - t_f0) * 1000.0, 2)

        # 2. Symmetric Semantic baseline (buffer=1, p=70 on short excerpts so splits trigger naturally)
        embedder.reset_stats()
        t_s0 = time.perf_counter()
        sym_chunks = SymmetricSemanticChunker(embedder=embedder, buffer_size=1, percentile_threshold=70.0).chunk("live", lines)
        sym_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
        sym_calls = embedder.embed_call_count
        sym_chars = embedder.embedded_char_count

        # 3. Proposed AMRF-Chunker (Late-Pooling + Anisotropic Gate + Multi-Scale + ScopeEdges)
        embedder.reset_stats()
        t_a0 = time.perf_counter()
        amrf_chunks = AMRFChunker(
            embedder=embedder,
            use_late_pooling=True,
            use_anisotropic_gate=True,
            use_multiscale=True,
        ).chunk("live", lines)
        amrf_ms = round((time.perf_counter() - t_a0) * 1000.0, 2)
        amrf_calls = embedder.embed_call_count
        amrf_chars = embedder.embedded_char_count

        # 4. Optional live compression comparison on AMRF chunks if query provided
        comp_payload = None
        if query.strip():
            budget_clamped = max(0.30, min(0.95, float(budget)))
            scorer = InterpolatedNgramEntropyScorer(smoothing=0.35, context_mix=0.68).fit(self.base_texts + lines)
            iso_out = IsolatedMICompressor(scorer=scorer, budget_ratio=budget_clamped).compress(query, amrf_chunks)
            rf_out = ScopeRFMICompressor(
                scorer=scorer,
                budget_ratio=budget_clamped,
                enforce_anchor_closure=True,
                enforce_proviso_closure=True,
            ).compress(query, amrf_chunks)
            raw_len = max(1, sum(len(c.text) for c in amrf_chunks))
            comp_payload = {
                "query": query,
                "budget": budget_clamped,
                "isolated_mi": {
                    "text": iso_out,
                    "lines": [ln for ln in iso_out.splitlines() if ln.strip()],
                    "kept_ratio": round(len(iso_out) / raw_len, 3),
                },
                "scoperf_mic": {
                    "text": rf_out,
                    "lines": [ln for ln in rf_out.splitlines() if ln.strip()],
                    "kept_ratio": round(len(rf_out) / raw_len, 3),
                },
            }

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "total_ms": total_ms,
            "line_count": len(lines),
            "total_chars": total_chars,
            "fixed": {
                "name": f"FixedChar({fixed_size})",
                "ms": fixed_ms,
                "chunks": self._serialize_chunks(fixed_chunks, roles, lines),
                "diag": self._diagnose_chunks(fixed_chunks, roles),
            },
            "sym": {
                "name": "SymSemantic(buf=1)",
                "ms": sym_ms,
                "embed_calls": sym_calls,
                "embedded_chars": sym_chars,
                "chunks": self._serialize_chunks(sym_chunks, roles, lines),
                "diag": self._diagnose_chunks(sym_chunks, roles),
            },
            "amrf": {
                "name": "ScopeRF-RAG (AMRF)",
                "ms": amrf_ms,
                "embed_calls": amrf_calls,
                "embedded_chars": amrf_chars,
                "chunks": self._serialize_chunks(amrf_chunks, roles, lines),
                "diag": self._diagnose_chunks(amrf_chunks, roles),
            },
            "compression": comp_payload,
        }


ENGINE = LiveScopeRFEngine()


class DemoRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        sys.stdout.write(f"[LiveDemo] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            html_bytes = UI_HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return
        if path == "/api/examples":
            self._send_json({"examples": EXAMPLES})
            return
        if path == "/api/health":
            self._send_json({"status": "ok", "engine": "src/scoperf"})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path != "/api/analyze":
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return

        result = ENGINE.analyze(
            raw_text=str(body.get("text", "")),
            query=str(body.get("query", "")),
            budget=float(body.get("budget", 0.45)),
        )
        self._send_json(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start ScopeRF-RAG Live Real-Backend Algorithm Demo.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    args = parser.parse_args()

    server = None
    bound_port = args.port
    for offset in range(20):
        cand_port = args.port + offset
        try:
            server = ThreadingHTTPServer((args.host, cand_port), DemoRequestHandler)
            bound_port = cand_port
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"无法绑定端口 {args.port}–{args.port + 19}，请用 --port 指定其他端口。")

    url = f"http://{args.host}:{bound_port}/"
    print("=" * 60)
    print("  ScopeRF-RAG 实时算法对比演示服务已启动")
    if bound_port != args.port:
        print(f"  [提示] 端口 {args.port} 已被占用，已自动切换至空闲端口 {bound_port}")
    print(f"  访问地址: {url}")
    print("  后端算法: src/scoperf (FixedChar / SymSemantic / AMRF / ScopeRF-MIC)")
    print("  按 Ctrl+C 停止服务")
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
