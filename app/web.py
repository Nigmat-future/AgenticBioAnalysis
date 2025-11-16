# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict

from .geo import (
    build_expression_for_gse,
    build_feature_map_for_gse,
    download_series_matrix,
    search_datasets,
)
from .ml import run_ml
from .nlp import parse_query
from .pack import zip_outputs
from .pipeline import run_pipeline
from .rnaseq import load_featurecounts, load_salmon_quants
from .sra import search_sra

try:
    from .meta import run_meta
except Exception:  # pragma: no cover - 元分析模块可能并非总是可用
    run_meta = None  # type: ignore

ROOT_DIR = Path(__file__).resolve().parent.parent


def _json_default(value: Any) -> str:
    return str(value)


def _require(payload: Dict[str, Any], key: str, label: str | None = None) -> str:
    val = str(payload.get(key, "")).strip()
    if not val:
        raise ValueError(f"{label or key} 不能为空")
    return val


def _optional(payload: Dict[str, Any], key: str) -> str:
    return str(payload.get(key, "")).strip()


def _optional_float(payload: Dict[str, Any], key: str, label: str) -> float | None:
    raw = _optional(payload, key)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} 必须是数字") from exc


def _optional_int(payload: Dict[str, Any], key: str, label: str) -> int | None:
    raw = _optional(payload, key)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{label} 必须是整数") from exc


def api_parse(payload: Dict[str, Any]) -> Dict[str, Any]:
    text = _require(payload, "text", "自然语言描述")
    intent = parse_query(text)
    return {"query": text, "intent": intent}


def api_search(payload: Dict[str, Any]) -> Dict[str, Any]:
    text = _require(payload, "text", "自然语言描述")
    results = search_datasets(text)
    return {"query": text, "results": results}


def api_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:
    input_path = _require(payload, "input_path", "表达矩阵路径")
    config: Dict[str, Any] = {}
    for key in [
        "groups_file",
        "batch_file",
        "feature_map_file",
        "covariates_file",
        "pairs_file",
    ]:
        val = _optional(payload, key)
        if val:
            config[key] = val
    contrast = _optional(payload, "contrast")
    if contrast:
        config["contrast"] = contrast
    padj = _optional_float(payload, "padj_cutoff", "padj 阈值")
    if padj is not None:
        config["padj_cutoff"] = padj
    lfc = _optional_float(payload, "lfc_cutoff", "|log2FC| 阈值")
    if lfc is not None:
        config["lfc_cutoff"] = lfc
    top_n = _optional_int(payload, "top_n", "Top N")
    if top_n is not None:
        config["top_n"] = top_n
    enrich_sets = _optional(payload, "enrich_sets")
    if enrich_sets:
        config["enrich_sets"] = [s.strip() for s in enrich_sets.split(",") if s.strip()]
    result = run_pipeline(input_path, config=config)
    return {"message": "差异分析执行完成", "result": result}


def api_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    if run_meta is None:
        raise RuntimeError("当前环境未提供元分析模块")
    config_path = _require(payload, "config_path", "元分析配置路径")
    result = run_meta(config_path)
    return {"message": "元分析执行完成", "result": result}


def api_package(_: Dict[str, Any]) -> Dict[str, Any]:
    archive = zip_outputs()
    return {"archive": archive}


def api_geo(payload: Dict[str, Any]) -> Dict[str, Any]:
    accession = _require(payload, "accession", "GSE 号")
    download = download_series_matrix(accession)
    expression = build_expression_for_gse(accession)
    fmap = build_feature_map_for_gse(accession)
    return {"accession": accession, "download": download, "expression": expression, "feature_map": fmap}


def api_sra(payload: Dict[str, Any]) -> Dict[str, Any]:
    keyword = _require(payload, "keyword", "SRA 关键词")
    result = search_sra(keyword)
    return {"keyword": keyword, "result": result}


def api_ml(payload: Dict[str, Any]) -> Dict[str, Any]:
    input_path = _require(payload, "input_path", "特征矩阵 CSV")
    labels_path = _require(payload, "labels_path", "标签 CSV")
    task = payload.get("task", "classify") or "classify"
    algo = payload.get("algo", "logistic") or "logistic"
    feature_select = payload.get("feature_select", "topde") or "topde"
    top_n = _optional_int(payload, "top_n", "Top N") or 100
    cv = _optional_int(payload, "cv", "交叉验证折数") or 5
    test_size = _optional_float(payload, "test_size", "测试集占比") or 0.2
    search = payload.get("search", "") or ""
    batch_file = _optional(payload, "batch_file")
    covariates_file = _optional(payload, "covariates_file")
    result = run_ml(
        input_path=input_path,
        labels_path=labels_path,
        task=task,
        algo=algo,
        feature_select=feature_select,
        top_n=top_n,
        cv=cv,
        test_size=test_size,
        batch_file=batch_file,
        covariates_file=covariates_file,
        search=search,
    )
    return {"message": "机器学习流程完成", "result": result}


def api_rna(payload: Dict[str, Any]) -> Dict[str, Any]:
    directory = _require(payload, "directory", "RNA-seq 目录")
    mode = (payload.get("mode") or "NumReads").strip().lower()
    if mode in ("tpm", "numreads"):
        value = "TPM" if mode == "tpm" else "NumReads"
        result = load_salmon_quants(directory, value_col=value)
    else:
        result = load_featurecounts(directory)
    return {"message": "RNA-seq 数据读取完成", "result": result}


API_ROUTES: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "/api/parse": api_parse,
    "/api/search": api_search,
    "/api/pipeline": api_pipeline,
    "/api/meta": api_meta,
    "/api/package": api_package,
    "/api/geo": api_geo,
    "/api/sra": api_sra,
    "/api/ml": api_ml,
    "/api/rna": api_rna,
}


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="X-UA-Compatible" content="IE=edge" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GEO AI Research Console</title>
  <style>
    :root {
      font-family: 'Inter', 'Microsoft YaHei UI', 'Segoe UI', sans-serif;
      color: #ecf6ff;
      background-color: #010817;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: radial-gradient(circle at top, rgba(18,80,255,0.25), transparent 60%),
                  radial-gradient(circle at 20% 20%, rgba(37,244,238,0.15), transparent 40%),
                  #010817;
      color: #e4edff;
    }
    header {
      padding: 32px 48px 12px;
    }
    header h1 {
      margin: 0;
      font-size: 32px;
      letter-spacing: 1.2px;
    }
    header p {
      margin: 8px 0 0;
      color: #93a7d9;
    }
    .badge-row {
      margin-top: 18px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
    }
    .badge {
      border-radius: 999px;
      padding: 6px 14px;
      background: rgba(12,56,119,0.8);
      border: 1px solid rgba(80,158,255,0.6);
      font-size: 13px;
      letter-spacing: .6px;
    }
    main {
      display: grid;
      grid-template-columns: minmax(0, 2fr) minmax(360px, 1fr);
      gap: 28px;
      padding: 0 48px 40px;
    }
    .panel {
      background: radial-gradient(circle at top, rgba(17,58,111,0.65), rgba(8,24,48,0.95));
      border: 1px solid rgba(92,181,255,0.25);
      border-radius: 22px;
      padding: 24px;
      box-shadow: 0 25px 55px rgba(1, 9, 30, 0.65);
    }
    .panel h2 {
      margin: 0 0 18px;
      font-size: 20px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 20px;
    }
    form label {
      font-size: 13px;
      color: #b7c6ec;
      display: block;
      margin-bottom: 6px;
    }
    form input, form textarea, form select {
      width: 100%;
      background: rgba(4,18,41,0.85);
      border: 1px solid rgba(81,144,255,0.3);
      border-radius: 12px;
      padding: 10px 14px;
      color: #f5f7ff;
      font-size: 14px;
      outline: none;
      transition: border 0.2s ease;
    }
    form input:focus, form textarea:focus, form select:focus {
      border-color: rgba(68, 237, 255, 0.8);
      box-shadow: 0 0 0 3px rgba(68, 237, 255, 0.15);
    }
    textarea {
      min-height: 96px;
      resize: vertical;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 16px;
    }
    button {
      border: none;
      border-radius: 14px;
      padding: 12px 18px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      color: #041224;
      background: linear-gradient(135deg, #31d7ff, #6a74ff);
      box-shadow: 0 15px 30px rgba(53,152,255,0.35);
      transition: transform .15s ease, box-shadow .15s ease, opacity .15s ease;
    }
    button.secondary {
      background: rgba(22,39,69,0.8);
      color: #d4e3ff;
      box-shadow: inset 0 0 0 1px rgba(117,157,255,0.35);
    }
    button:hover {
      transform: translateY(-2px);
    }
    button.loading {
      opacity: .5;
      pointer-events: none;
    }
    .output-panel {
      display: flex;
      flex-direction: column;
      gap: 12px;
      height: 100%;
    }
    #console {
      flex: 1;
      background: rgba(1,7,23,0.85);
      border-radius: 20px;
      padding: 20px;
      font-family: 'Cascadia Code', 'JetBrains Mono', monospace;
      color: #bdf0ff;
      font-size: 13px;
      white-space: pre-wrap;
      overflow-y: auto;
      border: 1px solid rgba(89,117,210,0.3);
      min-height: 420px;
    }
    #console[data-state=\"error\"] {
      border-color: rgba(255, 98, 120, 0.7);
      color: #ffd6db;
    }
    .status-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      color: #94a6db;
      padding: 6px 12px;
      border-radius: 999px;
      background: rgba(12,22,48,0.85);
      border: 1px solid rgba(47,98,221,0.35);
    }
    .status-bar button {
      margin-left: 12px;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 12px;
    }
    .section-title {
      margin: 26px 0 10px;
      color: #8db4ff;
      text-transform: uppercase;
      letter-spacing: 1px;
      font-size: 12px;
    }
    .two-column {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px;
    }
  </style>
</head>
<body>
  <header>
    <h1>GEO AI Research Console</h1>
    <p>AI 驱动 · 多组学洞察 · 科研级交互</p>
    <div class=\"badge-row\">
      <span class=\"badge\">自然语言理解</span>
      <span class=\"badge\">自动化差异分析</span>
      <span class=\"badge\">多模态汇总</span>
      <span class=\"badge\">机器学习管线</span>
    </div>
  </header>
  <main>
    <section class=\"panel\">
      <h2>智慧助理与分析</h2>
      <form id=\"nl-form\">
        <label>自然语言描述 / 研究问题</label>
        <textarea name=\"text\" placeholder=\"示例：分析 TNBC versus Control 的表达差异\"></textarea>
        <div class=\"actions\">
          <button type=\"button\" data-endpoint=\"/api/parse\" data-form=\"nl-form\" data-status=\"🧠 正在解析\">解析实验意图</button>
          <button type=\"button\" class=\"secondary\" data-endpoint=\"/api/search\" data-form=\"nl-form\" data-status=\"🔎 正在检索\">检索 GEO</button>
        </div>
      </form>

      <div class=\"section-title\">DIFFERENTIAL PIPELINE</div>
      <form id=\"pipeline-form\" class=\"grid\">
        <div>
          <label>表达矩阵 CSV</label>
          <input type=\"text\" name=\"input_path\" placeholder=\"/path/to/expression.csv\" />
        </div>
        <div>
          <label>分组 CSV</label>
          <input type=\"text\" name=\"groups_file\" placeholder=\"sample,group\" />
        </div>
        <div>
          <label>批次 CSV</label>
          <input type=\"text\" name=\"batch_file\" />
        </div>
        <div>
          <label>Feature Map CSV</label>
          <input type=\"text\" name=\"feature_map_file\" />
        </div>
        <div>
          <label>协变量 CSV</label>
          <input type=\"text\" name=\"covariates_file\" />
        </div>
        <div>
          <label>padj 阈值</label>
          <input type=\"text\" name=\"padj_cutoff\" value=\"0.05\" />
        </div>
        <div>
          <label>|log2FC| 阈值</label>
          <input type=\"text\" name=\"lfc_cutoff\" value=\"1\" />
        </div>
        <div>
          <label>Top N 基因</label>
          <input type=\"text\" name=\"top_n\" value=\"50\" />
        </div>
        <div>
          <label>配对 CSV</label>
          <input type=\"text\" name=\"pairs_file\" />
        </div>
        <div>
          <label>对比 (A,B)</label>
          <input type=\"text\" name=\"contrast\" />
        </div>
        <div>
          <label>富集集合 (逗号分隔)</label>
          <input type=\"text\" name=\"enrich_sets\" placeholder=\"h.all.v7.5.symbols.gmt\" />
        </div>
      </form>
      <div class=\"actions\">
        <button type=\"button\" data-endpoint=\"/api/pipeline\" data-form=\"pipeline-form\" data-status=\"🔬 正在运行分析\">运行差异分析</button>
        <button type=\"button\" class=\"secondary\" data-endpoint=\"/api/meta\" data-form=\"meta-form\" data-status=\"🧩 正在汇总元分析\">运行元分析</button>
        <button type=\"button\" class=\"secondary\" data-endpoint=\"/api/package\" data-status=\"📦 正在打包\">打包 outputs</button>
      </div>

      <form id=\"meta-form\" style=\"margin-top: 12px;\" class=\"two-column\">
        <div>
          <label>元分析配置 YAML</label>
          <input type=\"text\" name=\"config_path\" placeholder=\"/path/to/meta.yaml\" />
        </div>
      </form>

      <div class=\"section-title\">DATA SOURCES</div>
      <div class=\"grid\">
        <form id=\"geo-form\">
          <label>GSE Accession</label>
          <input type=\"text\" name=\"accession\" placeholder=\"GSE12345\" />
          <div class=\"actions\">
            <button type=\"button\" data-endpoint=\"/api/geo\" data-form=\"geo-form\" data-status=\"☁️ 正在下载 GEO\">下载并构建矩阵</button>
          </div>
        </form>
        <form id=\"sra-form\">
          <label>SRA 搜索关键词</label>
          <input type=\"text\" name=\"keyword\" placeholder=\"triple negative breast\" />
          <div class=\"actions\">
            <button type=\"button\" class=\"secondary\" data-endpoint=\"/api/sra\" data-form=\"sra-form\" data-status=\"🧬 正在检索 SRA\">搜索 SRA</button>
          </div>
        </form>
      </div>

      <div class=\"section-title\">MACHINE LEARNING</div>
      <form id=\"ml-form\" class=\"grid\">
        <div>
          <label>特征 CSV</label>
          <input type=\"text\" name=\"input_path\" placeholder=\"/path/to/features.csv\" />
        </div>
        <div>
          <label>标签 CSV</label>
          <input type=\"text\" name=\"labels_path\" placeholder=\"/path/to/labels.csv\" />
        </div>
        <div>
          <label>任务</label>
          <select name=\"task\">
            <option value=\"classify\">classify</option>
            <option value=\"regress\">regress</option>
            <option value=\"survival\">survival</option>
          </select>
        </div>
        <div>
          <label>算法</label>
          <select name=\"algo\">
            <option value=\"logistic\">logistic</option>
            <option value=\"random_forest\">random_forest</option>
            <option value=\"svm\">svm</option>
            <option value=\"xgboost\">xgboost</option>
          </select>
        </div>
        <div>
          <label>特征选择</label>
          <select name=\"feature_select\">
            <option value=\"topde\">topde</option>
            <option value=\"lasso\">lasso</option>
            <option value=\"boruta\">boruta</option>
          </select>
        </div>
        <div>
          <label>Top N</label>
          <input type=\"text\" name=\"top_n\" value=\"100\" />
        </div>
        <div>
          <label>CV</label>
          <input type=\"text\" name=\"cv\" value=\"5\" />
        </div>
        <div>
          <label>测试集占比</label>
          <input type=\"text\" name=\"test_size\" value=\"0.2\" />
        </div>
        <div>
          <label>超参搜索</label>
          <input type=\"text\" name=\"search\" placeholder=\"grid/random\" />
        </div>
        <div>
          <label>批次 CSV</label>
          <input type=\"text\" name=\"batch_file\" />
        </div>
        <div>
          <label>协变量 CSV</label>
          <input type=\"text\" name=\"covariates_file\" />
        </div>
      </form>
      <div class=\"actions\">
        <button type=\"button\" data-endpoint=\"/api/ml\" data-form=\"ml-form\" data-status=\"🤖 正在运行 ML\">运行机器学习</button>
      </div>

      <div class=\"section-title\">RNA-SEQ</div>
      <form id=\"rna-form\" class=\"two-column\">
        <div>
          <label>定量结果目录</label>
          <input type=\"text\" name=\"directory\" placeholder=\"~/quants\" />
        </div>
        <div>
          <label>模式 (NumReads / TPM / featurecounts)</label>
          <input type=\"text\" name=\"mode\" value=\"NumReads\" />
        </div>
      </form>
      <div class=\"actions\">
        <button type=\"button\" class=\"secondary\" data-endpoint=\"/api/rna\" data-form=\"rna-form\" data-status=\"🧪 正在载入 RNA\">载入 RNA-seq</button>
      </div>
    </section>

    <aside class=\"panel output-panel\">
      <h2>输出控制台</h2>
      <pre id=\"console\" data-state=\"ok\">欢迎使用 GEO AI Research Console ⚡️</pre>
      <div class=\"status-bar\">
        <span id=\"status\">等待指令中</span>
        <div>
          <button type=\"button\" id=\"copy-output\" class=\"secondary\">复制</button>
          <button type=\"button\" id=\"clear-output\" class=\"secondary\">清空</button>
        </div>
      </div>
    </aside>
  </main>
  <script>
    const statusEl = document.getElementById('status');
    const consoleEl = document.getElementById('console');
    const copyBtn = document.getElementById('copy-output');
    const clearBtn = document.getElementById('clear-output');

    function setStatus(message) {
      statusEl.textContent = message;
    }

    function formPayload(form) {
      if (!form) return {};
      const data = new FormData(form);
      const payload = {};
      for (const [key, value] of data.entries()) {
        if (typeof value === 'string') {
          const trimmed = value.trim();
          if (trimmed) {
            payload[key] = trimmed;
          }
        }
      }
      return payload;
    }

    function showOutput(data, ok = true) {
      if (typeof data === 'string') {
        consoleEl.textContent = data;
      } else {
        consoleEl.textContent = JSON.stringify(data, null, 2);
      }
      consoleEl.dataset.state = ok ? 'ok' : 'error';
      consoleEl.scrollTop = consoleEl.scrollHeight;
    }

    async function sendRequest(endpoint, payload, button) {
      const label = button?.dataset.status || '正在处理';
      setStatus(label);
      button?.classList.add('loading');
      try {
        const response = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload || {})
        });
        const result = await response.json();
        if (!response.ok || result.success === false) {
          const message = result.error || '操作失败';
          showOutput(message, false);
          setStatus('⚠️ ' + message);
        } else {
          showOutput(result.data || {});
          setStatus('✅ 操作已完成');
        }
      } catch (error) {
        const msg = error instanceof Error ? error.message : '未知错误';
        showOutput(msg, false);
        setStatus('⚠️ ' + msg);
      } finally {
        button?.classList.remove('loading');
      }
    }

    document.querySelectorAll('[data-endpoint]').forEach((button) => {
      button.addEventListener('click', (event) => {
        event.preventDefault();
        const formId = button.dataset.form;
        const form = formId ? document.getElementById(formId) : button.closest('form');
        const payload = formPayload(form);
        sendRequest(button.dataset.endpoint, payload, button);
      });
    });

    document.querySelectorAll('form').forEach((form) => {
      form.addEventListener('submit', (event) => event.preventDefault());
    });

    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(consoleEl.textContent);
        setStatus('📋 已复制到剪贴板');
      } catch (error) {
        setStatus('无法复制内容');
      }
    });

    clearBtn.addEventListener('click', () => {
      consoleEl.textContent = '';
      setStatus('🧽 控制台已清空');
    });
  </script>
</body>
</html>
"""


class PipelineRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "GeoPipelineWeb/1.0"

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send_html(INDEX_HTML)
        elif self.path == "/health":
            self._send_json({"success": True, "data": "ok"})
        else:
            self.send_error(404, "Not Found")

    def do_POST(self) -> None:  # noqa: N802
        handler = API_ROUTES.get(self.path)
        if handler is None:
            self.send_error(404, "Unknown endpoint")
            return
        try:
            payload = self._read_json()
        except ValueError as exc:
            self._send_json({"success": False, "error": str(exc)}, status=400)
            return
        try:
            data = handler(payload)
            self._send_json({"success": True, "data": data})
        except ValueError as exc:
            self._send_json({"success": False, "error": str(exc)}, status=400)
        except Exception as exc:  # pragma: no cover - 运行时异常直接透传
            self._send_json({"success": False, "error": str(exc)}, status=500)

    def log_message(self, *_: Any) -> None:  # noqa: D401 - 静默日志
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b"{}"
        if not body:
            return {}
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("请求体需为 JSON") from exc

    def _send_html(self, html: str, status: int = 200) -> None:
        payload = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def launch_web(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), PipelineRequestHandler)
    print(f"GEO Web 启动完成: http://{host}:{port}")
    print("按 Ctrl+C 终止服务。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\n服务器已停止。")
    finally:
        server.server_close()


__all__ = ["launch_web"]
