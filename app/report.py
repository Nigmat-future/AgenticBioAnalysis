from pathlib import Path

def write_html(summary: dict, out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    title = summary.get("title", "GEO分析报告")
    status = summary.get("status", "")
    top = summary.get("top_genes", [])
    body = "".join([f"<li>{g}</li>" for g in top])
    volcano = summary.get("volcano_path", "")
    enr = summary.get("enrichment_paths", {})
    enr_list = "".join([f"<li>{k}: <a href='{v}'>{v}</a></li>" for k, v in enr.items()])
    enr_figs = summary.get("enrichment_figs", {})
    enr_imgs = "".join([f"<div><h3>{k}</h3><img src='{v}' style='max-width:640px'></div>" for k, v in enr_figs.items()])
    img = f"<img src='{volcano}' style='max-width:640px'>" if volcano else ""
    de_link = summary.get("de_path", "")
    de_html = f"<p>差异结果: <a href='{de_link}'>{de_link}</a></p>" if de_link else ""
    gsea_paths = summary.get("gsea_paths", {})
    gsea_fig = summary.get("gsea_fig", "")
    gsea_list = "".join([f"<li>{k}: <a href='{v}'>{v}</a></li>" for k, v in gsea_paths.items()])
    gsea_img = f"<img src='{gsea_fig}' style='max-width:640px'>" if gsea_fig else ""
    pca_img = summary.get("pca_path", "")
    heat_img = summary.get("heatmap_path", "")
    umap_img = summary.get("umap_path", "")
    theat_img = summary.get("top_heatmap_path", "")
    pca_html = f"<img src='{pca_img}' style='max-width:640px'>" if pca_img else ""
    heat_html = f"<img src='{heat_img}' style='max-width:640px'>" if heat_img else ""
    umap_html = f"<img src='{umap_img}' style='max-width:640px'>" if umap_img else ""
    theat_html = f"<img src='{theat_img}' style='max-width:640px'>" if theat_img else ""
    atype = summary.get("analysis_type", "")
    ainfo = f"<p>分析类型: {atype}</p>" if atype else ""
    meta_link = summary.get("meta_path", "")
    meta_vol = summary.get("meta_volcano", "")
    meta_html = f"<p>Meta结果: <a href='{meta_link}'>{meta_link}</a></p>" if meta_link else ""
    meta_img = f"<img src='{meta_vol}' style='max-width:640px'>" if meta_vol else ""
    mstats = summary.get("meta_stats", {})
    mstats_html = "".join([f"<li>{k}: {v}</li>" for k, v in mstats.items()])
    mstats_block = f"<h2>Meta统计</h2><ul>{mstats_html}</ul>" if mstats else ""
    html = f"<html><head><meta charset='utf-8'><title>{title}</title></head><body><h1>{title}</h1><p>Status: {status}</p>{ainfo}{de_html}{meta_html}{mstats_block}<h2>Top genes</h2><ul>{body}</ul><h2>Top Heatmap</h2>{theat_html}<h2>PCA</h2>{pca_html}<h2>Sample Heatmap</h2>{heat_html}<h2>UMAP</h2>{umap_html}<h2>Volcano</h2>{img}<h2>Meta Volcano</h2>{meta_img}<h2>Enrichment</h2><ul>{enr_list}</ul>{enr_imgs}<h2>GSEA</h2>{gsea_img}<ul>{gsea_list}</ul></body></html>"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path

def write_ml_html(summary: dict, out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    title = "机器学习分析报告"
    task = summary.get("task", "")
    algo = summary.get("algo", "")
    fs = summary.get("feature_select", "")
    metrics = summary.get("metrics", {})
    auc = metrics.get("auc", "")
    acc = metrics.get("accuracy", "")
    f1 = metrics.get("f1", "")
    roc = metrics.get("roc_path", "")
    pr = metrics.get("pr_path", "")
    cm = metrics.get("cm_path", "")
    imp = metrics.get("imp_path", "")
    bpp = metrics.get("best_params_path", "")
    meta = f"<p>任务: {task} 算法: {algo} 特征选择: {fs}</p>"
    figs = ""
    if roc:
        figs += f"<h2>ROC</h2><img src='{roc}' style='max-width:640px'>"
    if pr:
        figs += f"<h2>PR</h2><img src='{pr}' style='max-width:640px'>"
    if cm:
        figs += f"<h2>混淆矩阵</h2><img src='{cm}' style='max-width:640px'>"
    if imp:
        figs += f"<h2>特征重要性</h2><img src='{imp}' style='max-width:640px'>"
    bp_html = f"<p>AutoML最佳参数: <a href='{bpp}'>{bpp}</a></p>" if bpp else ""
    html = f"<html><head><meta charset='utf-8'><title>{title}</title></head><body><h1>{title}</h1>{meta}{bp_html}<p>AUC: {auc} Accuracy: {acc} F1: {f1}</p>{figs}</body></html>"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path

def write_survival_html(summary: dict, out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    title = "生存分析报告"
    metrics = summary.get("metrics", {})
    km = metrics.get("km_path", "")
    cind = metrics.get("cindex", "")
    lr = metrics.get("logrank_p", "")
    cox = metrics.get("cox_table", "")
    figs = f"<h2>KM曲线</h2><img src='{km}' style='max-width:640px'>" if km else ""
    cox_html = f"<p>Cox结果: <a href='{cox}'>{cox}</a></p>" if cox else ""
    html = f"<html><head><meta charset='utf-8'><title>{title}</title></head><body><h1>{title}</h1><p>C-index: {cind} Log-rank P: {lr}</p>{cox_html}{figs}</body></html>"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
