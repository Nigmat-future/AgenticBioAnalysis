from typing import List, Dict
from pathlib import Path

def run_meta(config_path: str) -> Dict:
    import pandas as pd
    import numpy as np
    import json
    with open(config_path, "r", encoding="utf-8") as f:
        import yaml
        cfg = yaml.safe_load(f)
    cohorts = cfg.get("cohorts", [])
    results = []
    for c in cohorts:
        from .pipeline import run_pipeline
        res = run_pipeline(input_path=c.get("input"), config={
            "groups_file": c.get("groups"),
            "batch_file": c.get("batch"),
            "feature_map_file": c.get("feature_map_file"),
            "covariates_file": c.get("covariates_file"),
        })
        results.append({"name": c.get("name", c.get("input")), "de_path": res.get("de_path", "")})
    des = []
    for r in results:
        if not r["de_path"]:
            continue
        df = pd.read_csv(r["de_path"])
        df = df.rename(columns={df.columns[0]: "feature"})
        df["cohort"] = r["name"]
        des.append(df)
    if not des:
        return {"status": "error", "error": "no cohort results"}
    all_df = pd.concat(des, axis=0)
    piv_p = all_df.pivot_table(index="feature", values="pvalue", aggfunc=list)
    piv_l = all_df.pivot_table(index="feature", values="log2FC", aggfunc=list)
    feats = piv_p.index
    comb_p = []
    comb_lfc = []
    tau2_list = []
    i2_list = []
    for i, f in enumerate(feats):
        pvals = np.array(piv_p.iloc[i])
        lfcs = np.array(piv_l.iloc[i])
        k = len(pvals)
        se = []
        for j in range(k):
            try:
                from scipy.stats import norm
                z = norm.ppf(1 - pvals[j] / 2.0)
                se.append(abs(lfcs[j]) / (abs(z) + 1e-12))
            except Exception:
                se.append(1.0)
        w = 1.0 / (np.array(se) ** 2 + 1e-12)
        fixed = np.sum(w * lfcs) / np.sum(w)
        Q = np.sum(w * (lfcs - fixed) ** 2)
        c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        tau2 = max((Q - (k - 1)) / (c + 1e-12), 0.0)
        w_star = 1.0 / (np.array(se) ** 2 + tau2 + 1e-12)
        re = np.sum(w_star * lfcs) / np.sum(w_star)
        se_re = np.sqrt(1.0 / np.sum(w_star))
        try:
            from scipy.stats import norm
            z_re = re / (se_re + 1e-12)
            p_comb = 2 * (1 - norm.cdf(abs(z_re)))
        except Exception:
            p_comb = float(np.minimum(1.0, np.exp(-np.abs(re))))
        comb_p.append(p_comb)
        comb_lfc.append(float(re))
        i2 = max((Q - (k - 1)) / Q, 0.0) if Q > 0 else 0.0
        tau2_list.append(float(tau2))
        i2_list.append(float(i2))
    out = pd.DataFrame({"feature": feats, "log2FC": comb_lfc, "pvalue": comb_p})
    out["padj"] = _fdr_bh(out["pvalue"].values)
    out = out.sort_values("padj")
    out_path = Path("outputs") / "meta_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    fig = _meta_volcano(out)
    stats = {
        "k": int(k),
        "tau2_median": float(np.median(tau2_list)) if tau2_list else 0.0,
        "I2_median": float(np.median(i2_list)) if i2_list else 0.0,
    }
    return {"status": "ok", "meta_path": str(out_path), "meta_volcano": fig, "meta_stats": stats}

def _fdr_bh(pvals):
    import numpy as np
    p = np.array(pvals)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(q, 0, 1)
    return out

def _meta_volcano(de_df):
    from pathlib import Path
    import numpy as np
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    x = de_df["log2FC"].values
    y = -np.log10(de_df["pvalue"].values + 1e-300)
    sig = (de_df["padj"].values < 0.05) & (np.abs(de_df["log2FC"].values) > 1.0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x[~sig], y[~sig], s=8, c="#999999")
    ax.scatter(x[sig], y[sig], s=10, c="#d62728")
    ax.set_xlabel("meta log2FC")
    ax.set_ylabel("-log10(meta p)")
    ax.axvline(0, color="#666666", lw=1)
    out_path = Path("outputs") / "figures" / "meta_volcano.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)

