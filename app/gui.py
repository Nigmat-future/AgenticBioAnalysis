# -*- coding: utf-8 -*-
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from .geo import search_datasets
from .nlp import parse_query
from .pipeline import run_pipeline


PALETTE = {
    "root": "#030917",
    "panel": "#081b2f",
    "panel_dark": "#040d1b",
    "panel_highlight": "#102743",
    "panel_light": "#1f3857",
    "accent": "#24d4ff",
    "accent_hover": "#4fe2ff",
    "muted": "#7fa2cb",
    "text": "#d7e3ff",
    "text_bright": "#f3f8ff",
    "console_bg": "#020f1f",
    "entry_bg": "#0f2743",
}


def _apply_style(root: tk.Tk) -> ttk.Style:
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("Background.TFrame", background=PALETTE["panel"])
    style.configure("TLabel", background=PALETTE["panel"], foreground=PALETTE["text"], font=("Microsoft YaHei UI", 10))
    style.configure(
        "Title.TLabel",
        background=PALETTE["panel"],
        foreground=PALETTE["text_bright"],
        font=("Microsoft YaHei UI", 12, "bold"),
    )
    style.configure(
        "Section.TLabelframe",
        background=PALETTE["panel"],
        foreground=PALETTE["accent"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "Section.TLabelframe.Label",
        background=PALETTE["panel"],
        foreground=PALETTE["accent"],
        font=("Microsoft YaHei UI", 10, "bold"),
    )
    style.configure(
        "Accent.TButton",
        background=PALETTE["accent"],
        foreground=PALETTE["panel_dark"],
        font=("Microsoft YaHei UI", 10, "bold"),
        padding=8,
    )
    style.map(
        "Accent.TButton",
        background=[("active", PALETTE["accent_hover"])],
        foreground=[("active", PALETTE["panel_dark"])],
    )
    style.configure(
        "Ghost.TButton",
        background=PALETTE["panel_highlight"],
        foreground=PALETTE["muted"],
        borderwidth=0,
        padding=(10, 4),
    )
    style.map(
        "Ghost.TButton",
        background=[("active", PALETTE["panel_light"])],
        foreground=[("active", PALETTE["text_bright"])],
    )
    style.configure(
        "TEntry",
        foreground=PALETTE["text_bright"],
        fieldbackground=PALETTE["entry_bg"],
        insertcolor=PALETTE["accent"],
    )
    style.configure("TNotebook", background=PALETTE["panel"], borderwidth=0)
    style.configure("TNotebook.Tab", background=PALETTE["panel"], foreground=PALETTE["muted"], padding=(18, 8))
    style.map(
        "TNotebook.Tab",
        background=[("selected", PALETTE["panel_highlight"])],
        foreground=[("selected", PALETTE["accent"])],
    )
    style.configure("TPanedwindow", background=PALETTE["panel"])
    return style


def _format_payload(payload) -> str:
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except TypeError:
        return str(payload)


def launch_gui() -> None:
    root = tk.Tk()
    root.title("GEO 智能科研工作台")
    root.geometry("1180x780")
    root.minsize(1100, 720)
    root.configure(bg=PALETTE["root"])

    _apply_style(root)

    status_var = tk.StringVar(value="🧬 准备就绪 · 等待指令")

    header = tk.Frame(root, bg="#04122c")
    header.pack(fill=tk.X)
    tk.Label(
        header,
        text="GEO 智能科研工作台",
        font=("Microsoft YaHei UI", 22, "bold"),
        fg="#f4fbff",
        bg="#04122c",
    ).pack(anchor=tk.W, padx=28, pady=(18, 2))
    tk.Label(
        header,
        text="AI 驱动 · 差异表达 · 多组学探索",
        font=("Microsoft YaHei UI", 11),
        fg="#5ce0ff",
        bg="#04122c",
    ).pack(anchor=tk.W, padx=28, pady=(0, 14))
    badges = tk.Frame(header, bg="#04122c")
    badges.pack(anchor=tk.W, padx=28, pady=(0, 16))
    for text in ("自然语言解析", "自动化分析", "多图谱联动"):
        tk.Label(
            badges,
            text=text,
            font=("Microsoft YaHei UI", 9),
            fg="#a6c4ff",
            bg="#0a2345",
            padx=12,
            pady=4,
        ).pack(side=tk.LEFT, padx=(0, 10))
    tk.Frame(header, bg=PALETTE["accent"], height=2).pack(fill=tk.X, padx=24, pady=(0, 0))

    content = ttk.Frame(root, padding=18, style="Background.TFrame")
    content.pack(fill=tk.BOTH, expand=True)

    pane = ttk.Panedwindow(content, orient=tk.HORIZONTAL)
    pane.pack(fill=tk.BOTH, expand=True)

    left = ttk.Frame(pane, padding=(6, 0), style="Background.TFrame")
    right = ttk.Frame(pane, padding=(12, 0), style="Background.TFrame")
    pane.add(left, weight=3)
    pane.add(right, weight=2)

    text_var = tk.StringVar()
    input_var = tk.StringVar()
    groups_var = tk.StringVar()
    batch_var = tk.StringVar()
    fmap_var = tk.StringVar()
    covar_var = tk.StringVar()
    padj_var = tk.StringVar(value="0.05")
    lfc_var = tk.StringVar(value="1")
    sets_var = tk.StringVar()
    pairs_var = tk.StringVar()
    contrast_var = tk.StringVar()
    topn_var = tk.StringVar(value="50")
    meta_var = tk.StringVar()
    acc_var = tk.StringVar()
    sra_var = tk.StringVar()
    ml_input = tk.StringVar()
    ml_labels = tk.StringVar()
    ml_task = tk.StringVar(value="classify")
    ml_algo = tk.StringVar(value="logistic")
    ml_fs = tk.StringVar(value="topde")
    ml_topn = tk.StringVar(value="100")
    ml_cv = tk.StringVar(value="5")
    ml_test = tk.StringVar(value="0.2")
    ml_search = tk.StringVar()
    rna_dir = tk.StringVar()
    rna_mode = tk.StringVar(value="NumReads")

    def render_output(payload, headline="✅ 完成") -> None:
        output.delete("1.0", tk.END)
        output.insert(tk.END, _format_payload(payload))
        status_var.set(headline)

    def copy_output() -> None:
        text = output.get("1.0", tk.END).strip()
        if not text:
            return
        root.clipboard_clear()
        root.clipboard_append(text)
        status_var.set("📋 输出已复制")

    def clear_output() -> None:
        output.delete("1.0", tk.END)
        status_var.set("🧽 输出窗口已清空")

    def pick_file(var: tk.StringVar) -> None:
        path = filedialog.askopenfilename()
        if path:
            var.set(path)

    def pick_folder(var: tk.StringVar) -> None:
        path = filedialog.askdirectory()
        if path:
            var.set(path)

    def guard_float(value: str, label: str):
        if not value.strip():
            return None
        try:
            return float(value.strip())
        except ValueError:
            messagebox.showerror("参数错误", f"{label} 需要为数字")
            return None

    def guard_int(value: str, label: str):
        if not value.strip():
            return None
        try:
            return int(value.strip())
        except ValueError:
            messagebox.showerror("参数错误", f"{label} 需要为整数")
            return None

    def render_error(msg: str) -> None:
        messagebox.showerror("出现错误", msg)
        status_var.set(f"⚠️ {msg}")

    def on_parse() -> None:
        query = text_var.get().strip()
        if not query:
            messagebox.showinfo("提示", "请先输入自然语言描述")
            return
        try:
            intent = parse_query(query)
            render_output(intent, "🧠 NL 解析完成")
        except Exception as err:
            render_error(str(err))

    def on_search() -> None:
        query = text_var.get().strip()
        if not query:
            messagebox.showinfo("提示", "请先输入自然语言描述")
            return
        try:
            results = search_datasets(query)
            render_output(results, "🔎 GEO 检索完成")
        except Exception as err:
            render_error(str(err))

    def on_run_pipeline() -> None:
        exp = input_var.get().strip()
        if not exp:
            messagebox.showinfo("提示", "请选择表达矩阵 CSV 文件")
            return
        config = {}
        if groups_var.get().strip():
            config["groups_file"] = groups_var.get().strip()
        if batch_var.get().strip():
            config["batch_file"] = batch_var.get().strip()
        if fmap_var.get().strip():
            config["feature_map_file"] = fmap_var.get().strip()
        if covar_var.get().strip():
            config["covariates_file"] = covar_var.get().strip()
        if padj_var.get().strip():
            value = guard_float(padj_var.get(), "padj 阈值")
            if value is None:
                return
            config["padj_cutoff"] = value
        if lfc_var.get().strip():
            value = guard_float(lfc_var.get(), "|log2FC| 阈值")
            if value is None:
                return
            config["lfc_cutoff"] = value
        if sets_var.get().strip():
            config["enrich_sets"] = [s.strip() for s in sets_var.get().split(",") if s.strip()]
        if pairs_var.get().strip():
            config["pairs_file"] = pairs_var.get().strip()
        if contrast_var.get().strip():
            config["contrast"] = contrast_var.get().strip()
        if topn_var.get().strip():
            value = guard_int(topn_var.get(), "Top N")
            if value is None:
                return
            config["top_n"] = value
        try:
            result = run_pipeline(exp, config)
            render_output(result, "🔬 差异分析完成")
            messagebox.showinfo("完成", "分析已完成，结果可在 outputs 目录查看")
        except Exception as err:
            render_error(str(err))

    def on_open(path: str, headline: str) -> None:
        webbrowser.open(path, new=2)
        status_var.set(headline)

    def on_run_meta() -> None:
        meta_path = meta_var.get().strip()
        if not meta_path:
            messagebox.showinfo("提示", "请选择元分析配置 YAML")
            return
        try:
            from .meta import run_meta

            result = run_meta(meta_path)
            render_output(result, "🧩 元分析完成")
        except Exception as err:
            render_error(str(err))

    def on_package() -> None:
        try:
            from .pack import zip_outputs

            archive = zip_outputs()
            messagebox.showinfo("打包完成", archive)
            status_var.set("📦 结果目录已打包")
        except Exception as err:
            render_error(str(err))

    def on_download_geo() -> None:
        accession = acc_var.get().strip()
        if not accession:
            messagebox.showinfo("提示", "请输入 GSE Accession")
            return
        try:
            from .geo import build_expression_for_gse, build_feature_map_for_gse, download_series_matrix

            payload = {
                "download": download_series_matrix(accession),
                "expression": build_expression_for_gse(accession),
                "feature_map": build_feature_map_for_gse(accession),
            }
            render_output(payload, "☁️ GEO 下载完成")
        except Exception as err:
            render_error(str(err))

    def on_sra_search() -> None:
        keyword = sra_var.get().strip()
        if not keyword:
            messagebox.showinfo("提示", "请输入关键字")
            return
        try:
            from .sra import search_sra

            result = search_sra(keyword)
            render_output(result, "🧬 SRA 搜索完成")
        except Exception as err:
            render_error(str(err))

    def _run_ml(task: str) -> None:
        if not ml_input.get().strip() or not ml_labels.get().strip():
            messagebox.showinfo("提示", "请提供特征矩阵与标签 CSV")
            return
        try:
            from .ml import run_ml

            result = run_ml(
                ml_input.get().strip(),
                ml_labels.get().strip(),
                task,
                ml_algo.get().strip(),
                ml_fs.get().strip(),
                int(ml_topn.get().strip() or 100),
                int(ml_cv.get().strip() or 5),
                float(ml_test.get().strip() or 0.2),
                search=ml_search.get().strip(),
            )
            render_output(result, "🤖 机器学习完成" if task != "survival" else "⏳ 生存分析完成")
        except Exception as err:
            render_error(str(err))

    def on_run_ml() -> None:
        _run_ml(ml_task.get().strip() or "classify")

    def on_run_survival() -> None:
        _run_ml("survival")

    def on_run_rna() -> None:
        folder = rna_dir.get().strip()
        if not folder:
            messagebox.showinfo("提示", "请选择 RNA-seq 定量目录")
            return
        mode = (rna_mode.get().strip() or "NumReads").lower()
        try:
            from .rnaseq import load_featurecounts, load_salmon_quants

            if mode in ("numreads", "tpm"):
                value_col = "NumReads" if mode == "numreads" else "TPM"
                result = load_salmon_quants(folder, value_col=value_col)
            else:
                result = load_featurecounts(folder)
            render_output(result, "🧪 RNA-seq 数据载入完成")
        except Exception as err:
            render_error(str(err))

    notebook = ttk.Notebook(left, style="TNotebook")
    notebook.pack(fill=tk.BOTH, expand=True)

    # 智能助手 Tab
    ai_tab = ttk.Frame(notebook, padding=16, style="Background.TFrame")
    notebook.add(ai_tab, text="智能助手")

    ttk.Label(ai_tab, text="自然语言提问", style="Title.TLabel").pack(anchor=tk.W)
    ai_entry = ttk.Entry(ai_tab, textvariable=text_var)
    ai_entry.pack(fill=tk.X, pady=(8, 10))
    chips = ttk.Frame(ai_tab, style="Background.TFrame")
    chips.pack(anchor=tk.W, pady=(0, 12))
    sample_queries = [
        "寻找三阴乳腺癌免疫治疗公开数据",
        "比较肺腺癌对照与肿瘤样本的表达差异",
        "我有批次信息和分组，请推荐分析策略",
    ]
    for query in sample_queries:
        ttk.Button(
            chips,
            text=query,
            style="Ghost.TButton",
            command=lambda q=query: text_var.set(q),
        ).pack(side=tk.LEFT, padx=(0, 8))

    ai_actions = ttk.Frame(ai_tab, style="Background.TFrame")
    ai_actions.pack(anchor=tk.W, pady=(0, 12))
    ttk.Button(ai_actions, text="解析实验意图", style="Accent.TButton", command=on_parse).pack(side=tk.LEFT)
    ttk.Button(ai_actions, text="检索 GEO 数据集", command=on_search).pack(side=tk.LEFT, padx=(12, 0))

    ttk.Label(
        ai_tab,
        text="所有结果将在右侧的“分析输出 / 日志”中展示，便于复制粘贴到报告。",
    ).pack(anchor=tk.W)

    # 差异分析 Tab
    analysis_tab = ttk.Frame(notebook, padding=16, style="Background.TFrame")
    analysis_tab.columnconfigure(1, weight=1)
    notebook.add(analysis_tab, text="差异分析")

    inputs_frame = ttk.LabelFrame(analysis_tab, text="输入文件", style="Section.TLabelframe", padding=12)
    inputs_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
    inputs_frame.columnconfigure(1, weight=1)

    file_rows = [
        ("表达矩阵 CSV", input_var, True),
        ("分组 CSV (sample,group)", groups_var, True),
        ("批次 CSV (sample,batch)", batch_var, True),
        ("Feature Map CSV", fmap_var, True),
        ("协变量 CSV", covar_var, True),
        ("配对 CSV (sample,pair)", pairs_var, True),
        ("对比 (格式: A,B)", contrast_var, False),
        ("元分析配置 YAML", meta_var, True),
    ]
    for idx, (label, var, allow_pick) in enumerate(file_rows):
        ttk.Label(inputs_frame, text=label).grid(row=idx, column=0, sticky=tk.W, pady=3)
        ttk.Entry(inputs_frame, textvariable=var).grid(row=idx, column=1, sticky="ew", pady=3, padx=(6, 0))
        if allow_pick:
            ttk.Button(inputs_frame, text="选择", command=lambda v=var: pick_file(v)).grid(row=idx, column=2, padx=6, pady=3)
        else:
            ttk.Label(inputs_frame, text="直接填写").grid(row=idx, column=2, padx=6, pady=3)

    params_frame = ttk.LabelFrame(analysis_tab, text="分析参数", style="Section.TLabelframe", padding=12)
    params_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    for idx, (text, var) in enumerate(
        [
            ("padj 阈值", padj_var),
            ("|log2FC| 阈值", lfc_var),
            ("Top N", topn_var),
            ("富集基因集 (逗号分隔)", sets_var),
        ]
    ):
        ttk.Label(params_frame, text=text).grid(row=0, column=idx * 2, sticky=tk.W, padx=(0, 4))
        ttk.Entry(params_frame, textvariable=var, width=12 if idx < 2 else 24).grid(
            row=0,
            column=idx * 2 + 1,
            sticky=tk.W,
            padx=(0, 12),
        )

    run_frame = ttk.LabelFrame(analysis_tab, text="流程控制 & 可视化", style="Section.TLabelframe", padding=12)
    run_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    ttk.Button(run_frame, text="运行差异分析", style="Accent.TButton", command=on_run_pipeline).grid(
        row=0, column=0, sticky=tk.W, pady=(0, 8)
    )
    ttk.Button(run_frame, text="运行元分析", command=on_run_meta).grid(row=0, column=1, padx=8, pady=(0, 8))
    ttk.Button(run_frame, text="打包结果目录", command=on_package).grid(row=0, column=2, padx=8, pady=(0, 8))
    preview_buttons = [
        ("打开报告", lambda: on_open("outputs/report.html", "📄 已打开 HTML 报告")),
        ("火山图", lambda: on_open("outputs/figures/volcano.png", "🌋 火山图预览")),
        ("PCA", lambda: on_open("outputs/figures/pca.png", "🧭 PCA 预览")),
        ("聚类热图", lambda: on_open("outputs/figures/heatmap.png", "🔥 热图预览")),
        ("UMAP", lambda: on_open("outputs/figures/umap.png", "🌀 UMAP 预览")),
        ("Top 基因热图", lambda: on_open("outputs/figures/top_heatmap.png", "🎯 Top 基因热图")),
        ("GSEA Top 图", lambda: on_open("outputs/gsea/gsea_top.png", "📈 GSEA 预览")),
    ]
    for idx, (label, command) in enumerate(preview_buttons):
        ttk.Button(run_frame, text=label, command=command).grid(row=1 + idx // 4, column=idx % 4, padx=6, pady=4, sticky="ew")

    # 数据资源 Tab
    lab_tab = ttk.Frame(notebook, padding=16, style="Background.TFrame")
    notebook.add(lab_tab, text="资源与采集")
    lab_tab.columnconfigure(0, weight=1)

    geo_frame = ttk.LabelFrame(lab_tab, text="GEO 下载", style="Section.TLabelframe", padding=12)
    geo_frame.grid(row=0, column=0, sticky="ew")
    ttk.Label(geo_frame, text="GSE Accession").grid(row=0, column=0, sticky=tk.W)
    ttk.Entry(geo_frame, textvariable=acc_var).grid(row=0, column=1, sticky="ew", padx=(6, 0))
    ttk.Button(geo_frame, text="下载并构建矩阵", command=on_download_geo).grid(row=0, column=2, padx=6)
    geo_frame.columnconfigure(1, weight=1)

    sra_frame = ttk.LabelFrame(lab_tab, text="SRA 检索", style="Section.TLabelframe", padding=12)
    sra_frame.grid(row=1, column=0, sticky="ew", pady=(12, 0))
    ttk.Label(sra_frame, text="关键词").grid(row=0, column=0, sticky=tk.W)
    ttk.Entry(sra_frame, textvariable=sra_var).grid(row=0, column=1, sticky="ew", padx=(6, 0))
    ttk.Button(sra_frame, text="搜索", command=on_sra_search).grid(row=0, column=2, padx=6)
    sra_frame.columnconfigure(1, weight=1)

    # 机器学习 Tab
    ml_tab = ttk.Frame(notebook, padding=16, style="Background.TFrame")
    notebook.add(ml_tab, text="机器学习 & RNA")
    ml_tab.columnconfigure(1, weight=1)

    ml_inputs = ttk.LabelFrame(ml_tab, text="数据配置", style="Section.TLabelframe", padding=12)
    ml_inputs.grid(row=0, column=0, columnspan=2, sticky="ew")
    ml_inputs.columnconfigure(1, weight=1)
    ttk.Label(ml_inputs, text="特征 CSV").grid(row=0, column=0, sticky=tk.W)
    ttk.Entry(ml_inputs, textvariable=ml_input).grid(row=0, column=1, sticky="ew", padx=(6, 0))
    ttk.Button(ml_inputs, text="选择", command=lambda: pick_file(ml_input)).grid(row=0, column=2, padx=6)
    ttk.Label(ml_inputs, text="标签 CSV").grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
    ttk.Entry(ml_inputs, textvariable=ml_labels).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(6, 0))
    ttk.Button(ml_inputs, text="选择", command=lambda: pick_file(ml_labels)).grid(row=1, column=2, padx=6, pady=(6, 0))

    ml_params = ttk.LabelFrame(ml_tab, text="算法参数", style="Section.TLabelframe", padding=12)
    ml_params.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
    ttk.Label(ml_params, text="任务").grid(row=0, column=0, sticky=tk.W)
    ttk.Combobox(ml_params, textvariable=ml_task, values=["classify", "regress", "survival"], state="readonly").grid(
        row=0, column=1, sticky="ew", padx=(6, 0)
    )
    ttk.Label(ml_params, text="算法").grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
    ttk.Combobox(
        ml_params,
        textvariable=ml_algo,
        values=["logistic", "random_forest", "svm", "xgboost"],
        state="readonly",
    ).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(6, 0))
    ttk.Label(ml_params, text="特征选择").grid(row=2, column=0, sticky=tk.W, pady=(6, 0))
    ttk.Combobox(
        ml_params,
        textvariable=ml_fs,
        values=["topde", "lasso", "boruta"],
        state="readonly",
    ).grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=(6, 0))
    ttk.Label(ml_params, text="Top N").grid(row=3, column=0, sticky=tk.W, pady=(6, 0))
    ttk.Entry(ml_params, textvariable=ml_topn, width=6).grid(row=3, column=1, sticky=tk.W, padx=(6, 0), pady=(6, 0))
    ttk.Label(ml_params, text="CV").grid(row=3, column=2, sticky=tk.W, pady=(6, 0))
    ttk.Entry(ml_params, textvariable=ml_cv, width=6).grid(row=3, column=3, sticky=tk.W, padx=(6, 0), pady=(6, 0))
    ttk.Label(ml_params, text="测试集").grid(row=3, column=4, sticky=tk.W, pady=(6, 0))
    ttk.Entry(ml_params, textvariable=ml_test, width=6).grid(row=3, column=5, sticky=tk.W, padx=(6, 0), pady=(6, 0))
    ttk.Label(ml_params, text="搜索空间").grid(row=3, column=6, sticky=tk.W, pady=(6, 0))
    ttk.Entry(ml_params, textvariable=ml_search, width=12).grid(row=3, column=7, sticky=tk.W, padx=(6, 0), pady=(6, 0))
    for col in range(8):
        if col % 2 == 1:
            ml_params.columnconfigure(col, weight=1)

    ml_actions = ttk.LabelFrame(ml_tab, text="运行与可视化", style="Section.TLabelframe", padding=12)
    ml_actions.grid(row=1, column=1, sticky="nsew", padx=(12, 0), pady=(12, 0))
    ttk.Button(ml_actions, text="运行机器学习", style="Accent.TButton", command=on_run_ml).grid(row=0, column=0, sticky="w")
    ttk.Button(ml_actions, text="一键生存分析", command=on_run_survival).grid(row=0, column=1, padx=8)
    ml_figures = [
        ("ROC", "outputs/figures/ml_roc.png"),
        ("PR", "outputs/figures/ml_pr.png"),
        ("混淆矩阵", "outputs/figures/ml_confusion.png"),
        ("特征重要性", "outputs/figures/ml_importance.png"),
        ("聚类图", "outputs/figures/ml_cluster.png"),
        ("KM 曲线", "outputs/figures/survival_km.png"),
    ]
    for idx, (label, path) in enumerate(ml_figures):
        ttk.Button(
            ml_actions,
            text=f"预览 {label}",
            command=lambda p=path, l=label: on_open(p, f"📊 {l} 预览"),
        ).grid(row=1 + idx // 3, column=idx % 3, padx=6, pady=6, sticky="ew")

    rna_frame = ttk.LabelFrame(ml_tab, text="RNA-seq 快速加载", style="Section.TLabelframe", padding=12)
    rna_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    rna_frame.columnconfigure(1, weight=1)
    ttk.Label(rna_frame, text="定量目录").grid(row=0, column=0, sticky=tk.W)
    ttk.Entry(rna_frame, textvariable=rna_dir).grid(row=0, column=1, sticky="ew", padx=(6, 0))
    ttk.Button(rna_frame, text="选择", command=lambda: pick_folder(rna_dir)).grid(row=0, column=2, padx=6)
    ttk.Label(rna_frame, text="模式").grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
    ttk.Combobox(rna_frame, textvariable=rna_mode, values=["NumReads", "TPM", "featurecounts"], state="readonly").grid(
        row=1,
        column=1,
        sticky=tk.W,
        padx=(6, 0),
        pady=(6, 0),
    )
    ttk.Button(rna_frame, text="载入 RNA-seq 数据", command=on_run_rna).grid(row=1, column=2, padx=6, pady=(6, 0))

    # 输出面板
    ttk.Label(right, text="分析输出 / 日志", style="Title.TLabel").pack(anchor=tk.W, pady=(0, 8))
    output = tk.Text(
        right,
        height=30,
        background=PALETTE["console_bg"],
        foreground=PALETTE["text_bright"],
        insertbackground=PALETTE["accent"],
        font=("Cascadia Code", 11),
        relief="flat",
        wrap=tk.WORD,
    )
    output.pack(fill=tk.BOTH, expand=True)
    output.configure(highlightbackground=PALETTE["panel_highlight"], highlightcolor=PALETTE["accent"], highlightthickness=1)

    output_actions = ttk.Frame(right, style="Background.TFrame")
    output_actions.pack(anchor=tk.E, pady=(10, 0))
    ttk.Button(output_actions, text="复制输出", command=copy_output).pack(side=tk.LEFT, padx=6)
    ttk.Button(output_actions, text="清空", command=clear_output).pack(side=tk.LEFT, padx=6)

    status_bar = tk.Label(
        root,
        textvariable=status_var,
        anchor="w",
        fg=PALETTE["muted"],
        bg=PALETTE["root"],
        font=("Segoe UI", 9),
        padx=20,
        pady=6,
    )
    status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    ai_entry.focus()
    root.mainloop()
