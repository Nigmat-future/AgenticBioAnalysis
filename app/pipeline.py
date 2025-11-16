from typing import Dict, List
from pathlib import Path

def _read_matrix(path: str):
    import pandas as pd
    df = pd.read_csv(path)
    if df.columns[0].lower() in ["id_ref", "probe", "gene", "feature"]:
        df = df.rename(columns={df.columns[0]: "feature"})
    if "feature" not in df.columns:
        df.insert(0, "feature", [f"f{i}" for i in range(len(df))])
    df = df.set_index("feature")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(how="all")
    return df

def _read_mapping(path: str, key: str, value: str):
    import pandas as pd
    m = pd.read_csv(path)
    m = m[[key, value]].astype(str)
    return dict(zip(m[key], m[value]))

def _fold_by_gene(df, fmap: Dict[str, str], agg: str = "mean"):
    import pandas as pd
    import numpy as np
    if not fmap:
        return df
    idx = pd.Series(df.index)
    genes = idx.map(lambda x: fmap.get(str(x), None))
    df2 = df.copy()
    df2["__gene__"] = genes.values
    df2 = df2.dropna(subset=["__gene__"])
    if agg == "mean":
        gdf = df2.groupby("__gene__").mean()
    elif agg == "max":
        gdf = df2.groupby("__gene__").max()
    else:
        gdf = df2.groupby("__gene__").mean()
    return gdf

def _log2_transform(df):
    import numpy as np
    return np.log2(df + 1.0)

def _batch_centering(df, batches: Dict[str, str]):
    import pandas as pd
    b = pd.Series(batches)
    common = [s for s in df.columns if s in b.index]
    df2 = df[common].copy()
    groups = b[common].groupby(b[common]).groups
    for _, idx in groups.items():
        sub = df2[idx]
        df2[idx] = sub.sub(sub.mean(axis=1), axis=0)
    return df2

def _combat_batch(df, batches: Dict[str, str], covars_df=None):
    try:
        import pandas as pd
        import numpy as np
        from neuroCombat import neuroCombat
        b = pd.Series(batches)
        common = [s for s in df.columns if s in b.index]
        data = df[common].astype(float)
        covars = pd.DataFrame({"batch": b[common].values})
        if covars_df is not None:
            covars = pd.concat([covars.reset_index(drop=True), covars_df.loc[common].reset_index(drop=True)], axis=1)
        res = neuroCombat(dat=data.values, batch=covars["batch"].values, covars=covars.drop(columns=["batch"]))
        corrected = pd.DataFrame(res["data"], index=data.index, columns=data.columns)
        return corrected
    except Exception:
        return _batch_centering(df, batches)

def _ttest(df, groups: Dict[str, str]):
    import numpy as np
    import pandas as pd
    g = pd.Series(groups)
    common = [s for s in df.columns if s in g.index]
    df2 = df[common]
    levels = list(pd.unique(g[common]))
    if len(levels) != 2:
        raise ValueError("groups must have exactly 2 levels")
    a_idx = [s for s in common if g[s] == levels[0]]
    b_idx = [s for s in common if g[s] == levels[1]]
    a = df2[a_idx].values
    b = df2[b_idx].values
    mean_a = a.mean(axis=1)
    mean_b = b.mean(axis=1)
    var_a = a.var(axis=1, ddof=1)
    var_b = b.var(axis=1, ddof=1)
    n_a = a.shape[1]
    n_b = b.shape[1]
    se = np.sqrt(var_a / n_a + var_b / n_b)
    t = (mean_a - mean_b) / se
    df_welch = (var_a / n_a + var_b / n_b) ** 2 / ((var_a ** 2) / (n_a ** 2 * (n_a - 1)) + (var_b ** 2) / (n_b ** 2 * (n_b - 1)))
    try:
        from scipy.stats import t as t_dist
        p = 2 * (1 - t_dist.cdf(np.abs(t), df=df_welch))
    except Exception:
        p = np.minimum(1.0, np.exp(-np.abs(t)))
    lfc = np.log2((mean_a + 1e-9) / (mean_b + 1e-9))
    res = pd.DataFrame({"feature": df2.index, "log2FC": lfc, "pvalue": p})
    res = res.set_index("feature")
    return res

def _paired_ttest(df, groups: Dict[str, str], pairs: Dict[str, str]):
    import numpy as np
    import pandas as pd
    g = pd.Series(groups)
    p = pd.Series(pairs)
    common = [s for s in df.columns if s in g.index and s in p.index]
    df2 = df[common]
    levels = list(pd.unique(g[common]))
    if len(levels) != 2:
        raise ValueError("groups must have exactly 2 levels")
    pair_ids = pd.unique(p[common])
    diffs = []
    for pid in pair_ids:
        idx = [s for s in common if p[s] == pid]
        a_idx = [s for s in idx if g[s] == levels[0]]
        b_idx = [s for s in idx if g[s] == levels[1]]
        if not a_idx or not b_idx:
            continue
        a = df2[a_idx].mean(axis=1)
        b = df2[b_idx].mean(axis=1)
        diffs.append(b - a)
    if not diffs:
        return _ttest(df, groups)
    import scipy.stats as st
    D = np.vstack([d.values for d in diffs])
    mean_diff = D.mean(axis=0)
    sd = D.std(axis=0, ddof=1)
    n = D.shape[0]
    se = sd / np.sqrt(n)
    t = mean_diff / (se + 1e-12)
    pval = 2 * (1 - st.t.cdf(np.abs(t), df=n - 1))
    lfc = mean_diff
    res = pd.DataFrame({"feature": df2.index, "log2FC": lfc, "pvalue": pval})
    res = res.set_index("feature")
    return res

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

def run_pipeline(input_path: str, config: Dict) -> Dict:
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    result = {
        "input": str(p),
        "config": config,
        "status": "pending",
        "artifacts": {},
    }
    import pandas as pd
    df = _read_matrix(str(p))
    result["shape_raw"] = [int(df.shape[0]), int(df.shape[1])]
    fmap = {}
    if "feature_map_file" in config and config["feature_map_file"]:
        fmap = _read_mapping(config["feature_map_file"], "feature", "gene")
        df = _fold_by_gene(df, fmap)
    df = _log2_transform(df)
    result["normalized"] = True
    groups_map = {}
    if "groups_file" in config and config["groups_file"]:
        groups_map = _read_mapping(config["groups_file"], "sample", "group")
    batch_map = {}
    if "batch_file" in config and config["batch_file"]:
        batch_map = _read_mapping(config["batch_file"], "sample", "batch")
    covars_df = None
    if "covariates_file" in config and config["covariates_file"]:
        import pandas as pd
        covars_df = pd.read_csv(config["covariates_file"]).set_index("sample")
    if batch_map:
        if covars_df is not None:
            df = _combat_batch(df, batch_map, covars_df)
        else:
            df = _combat_batch(df, batch_map, None)
        result["batch_corrected"] = True
    padj_cut = float(config.get("padj_cutoff", 0.05))
    lfc_cut = float(config.get("lfc_cutoff", 1.0))
    enrich_sets = config.get("enrich_sets", ["KEGG_2021_Human", "GO_Biological_Process_2021"])
    local_gmts = [s for s in enrich_sets if isinstance(s, str) and s.lower().endswith(".gmt")]
    if groups_map:
        use_covars = covars_df is not None or bool(batch_map)
        analysis_type = ""
        contrast = str(config.get("contrast", ""))
        pairs_file = str(config.get("pairs_file", ""))
        pairs_map = {}
        if pairs_file:
            pairs_map = _read_mapping(pairs_file, "sample", "pair")
        if pairs_map:
            de = _paired_ttest(df, groups_map, pairs_map)
            analysis_type = "paired_ttest"
        elif use_covars:
            de = _de_ols(df, groups_map, batch_map, covars_df)
            analysis_type = "covariate_ols"
        else:
            if contrast:
                import pandas as pd
                a, b = [x.strip() for x in contrast.split(",")]
                g = pd.Series(groups_map)
                sub_cols = [s for s in df.columns if g.get(s, None) in [a, b]]
                df_sub = df[sub_cols]
                g_sub = {s: g[s] for s in sub_cols}
                de = _ttest(df_sub, g_sub)
                analysis_type = "contrast_ttest"
            else:
                de = _ttest(df, groups_map)
                analysis_type = "ttest"
        de["padj"] = _fdr_bh(de["pvalue"].values)
        de = de.sort_values("padj")
        out_csv = Path("outputs") / "de_results.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        de.to_csv(out_csv)
        result["de_path"] = str(out_csv)
        result["top_genes"] = [str(x) for x in list(de.index[:20])]
        result["analysis_type"] = analysis_type
        try:
            if local_gmts:
                enr_paths, enr_figs = _ora_local(de, padj_cut, lfc_cut, local_gmts)
            else:
                enr_paths, enr_figs = _enrich(de, padj_cut, lfc_cut, enrich_sets)
            result["enrichment_paths"] = enr_paths
            result["enrichment_figs"] = enr_figs
        except Exception:
            result["enrichment_paths"] = {}
            result["enrichment_figs"] = {}
        try:
            gsea_paths, gsea_fig = _gsea(de)
            result["gsea_paths"] = gsea_paths
            result["gsea_fig"] = gsea_fig
        except Exception:
            result["gsea_paths"] = {}
            result["gsea_fig"] = ""
        try:
            volcano = _volcano(de, padj_cut, lfc_cut)
            result["volcano_path"] = volcano
        except Exception:
            result["volcano_path"] = ""
        try:
            pca = _pca_plot(df, groups_map, batch_map)
            result["pca_path"] = pca
        except Exception:
            result["pca_path"] = ""
        try:
            heat = _sample_heatmap(df)
            result["heatmap_path"] = heat
        except Exception:
            result["heatmap_path"] = ""
        try:
            umap = _umap_plot(df, groups_map)
            result["umap_path"] = umap
        except Exception:
            result["umap_path"] = ""
        try:
            topn = int(config.get("top_n", 50))
            theat = _top_gene_heatmap(df, de)
            result["top_heatmap_path"] = theat
        except Exception:
            result["top_heatmap_path"] = ""
        result["status"] = "done"
    else:
        result["status"] = "ready"
    return result

def _de_ols(df, groups: Dict[str, str], batches: Dict[str, str], covars_df):
    import pandas as pd
    import numpy as np
    try:
        import statsmodels.api as sm
    except Exception:
        return _ttest(df, groups)
    g = pd.Series(groups)
    common = [s for s in df.columns if s in g.index]
    Y = df[common]
    levels = list(pd.unique(g[common]))
    if len(levels) < 2:
        raise ValueError("groups must have >=2 levels")
    ref = levels[0]
    tgt = levels[1]
    group_bin = (g[common] == tgt).astype(int)
    X = pd.DataFrame({"group": group_bin.values}, index=common)
    if batches:
        b = pd.Series(batches)
        if all(s in b.index for s in common):
            X["batch"] = b[common].astype("category").cat.codes.values
    if covars_df is not None:
        for c in covars_df.columns:
            X[c] = covars_df.loc[common, c].values
    X = sm.add_constant(X)
    coefs = []
    pvals = []
    lfc = []
    for gene in Y.index:
        y = Y.loc[gene].values
        try:
            model = sm.OLS(y, X.astype(float), missing="drop").fit()
            coefs.append(model.params.get("group", np.nan))
            pvals.append(model.pvalues.get("group", 1.0))
        except Exception:
            coefs.append(np.nan)
            pvals.append(1.0)
        m_ref = Y.loc[gene, [s for s in common if g[s] == ref]].mean()
        m_tgt = Y.loc[gene, [s for s in common if g[s] == tgt]].mean()
        lfc.append(np.log2((m_tgt + 1e-9) / (m_ref + 1e-9)))
    res = pd.DataFrame({"feature": Y.index, "log2FC": lfc, "pvalue": pvals})
    res = res.set_index("feature")
    return res

def _enrich(de_df, padj_cutoff: float, lfc_cutoff: float, libs=None):
    from pathlib import Path
    try:
        import numpy as np
        import pandas as pd
        import gseapy as gp
    except Exception:
        return {}, {}
    sig = de_df[(de_df["padj"] < padj_cutoff) & (np.abs(de_df["log2FC"]) > lfc_cutoff)]
    genes = [str(x) for x in sig.index]
    if not genes:
        return {}, {}
    libs = libs or ["KEGG_2021_Human", "GO_Biological_Process_2021"]
    out = {}
    figs = {}
    for lib in libs:
        try:
            enr = gp.enrichr(gene_list=genes, description="geo", gene_sets=lib, organism="Human")
            res = enr.results
            res = res.sort_values("Adjusted P-value")
            out_path = Path("outputs") / f"enrichment_{lib}.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            res.to_csv(out_path, index=False)
            out[lib] = str(out_path)
            try:
                import matplotlib.pyplot as plt
                import numpy as np
                top = res.head(10)
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh(top["Term"], -np.log10(top["Adjusted P-value"].values + 1e-300))
                ax.set_xlabel("-log10(FDR)")
                ax.set_ylabel("Term")
                fig.tight_layout()
                img = Path("outputs") / "figures" / f"enrich_{lib}.png"
                img.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(img, dpi=150)
                plt.close(fig)
                figs[lib] = str(img)
            except Exception:
                pass
        except Exception:
            pass
    return out, figs

def _volcano(de_df, padj_cutoff: float, lfc_cutoff: float):
    from pathlib import Path
    import numpy as np
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    x = de_df["log2FC"].values
    y = -np.log10(de_df["pvalue"].values + 1e-300)
    sig = (de_df["padj"].values < padj_cutoff) & (np.abs(de_df["log2FC"].values) > lfc_cutoff)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x[~sig], y[~sig], s=8, c="#999999")
    ax.scatter(x[sig], y[sig], s=10, c="#d62728")
    ax.set_xlabel("log2FC")
    ax.set_ylabel("-log10(p)")
    ax.axvline(0, color="#666666", lw=1)
    out_path = Path("outputs") / "figures" / "volcano.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)

def _gsea(de_df):
    try:
        import pandas as pd
        import gseapy as gp
        from pathlib import Path
    except Exception:
        return {}, ""
    rnk = pd.Series(de_df["log2FC"].values, index=de_df.index)
    outdir = Path("outputs") / "gsea"
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        pre = gp.prerank(rnk=rnk, gene_sets="Hallmark_2020", processes=4, permutation_num=100, outdir=str(outdir))
        res = pre.res2d
        res = res.sort_values("fdr")
        out_csv = outdir / "gsea_prerank.csv"
        res.to_csv(out_csv)
        fig_path = outdir / "gsea_top.png"
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            top = res.head(10)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(top.index, -np.log10(top["fdr"].values + 1e-300))
            ax.set_xlabel("-log10(FDR)")
            fig.tight_layout()
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
            return {"gsea_prerank": str(out_csv)}, str(fig_path)
        except Exception:
            return {"gsea_prerank": str(out_csv)}, ""
    except Exception:
        return {}, ""

def _pca_plot(df, groups: Dict[str, str], batches: Dict[str, str]):
    from pathlib import Path
    import numpy as np
    try:
        from sklearn.decomposition import PCA
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    common = list(df.columns)
    X = df[common].T.values
    try:
        from sklearn.preprocessing import StandardScaler
        X = StandardScaler().fit_transform(X)
    except Exception:
        pass
    pca = PCA(n_components=2)
    comp = pca.fit_transform(X)
    g = None
    if groups:
        import pandas as pd
        gs = pd.Series(groups)
        g = [gs.get(s, "?") for s in common]
    fig, ax = plt.subplots(figsize=(6, 4))
    if g:
        import pandas as pd
        cats = pd.unique(g)
        cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for i, c in enumerate(cats):
            idx = [j for j, lab in enumerate(g) if lab == c]
            ax.scatter(comp[idx, 0], comp[idx, 1], s=12, label=str(c), c=cols[i % len(cols)])
        ax.legend(fontsize=8)
    else:
        ax.scatter(comp[:, 0], comp[:, 1], s=12, c="#777777")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    out = Path("outputs") / "figures" / "pca.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)

def _sample_heatmap(df):
    from pathlib import Path
    import numpy as np
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    import pandas as pd
    corr = df.corr(method="pearson")
    dist = 1.0 - corr
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(dist, cmap="viridis", ax=ax)
    ax.set_title("Sample distance (1-corr)")
    out = Path("outputs") / "figures" / "heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)

def _top_gene_heatmap(df, de_df, top_n: int):
    from pathlib import Path
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
    except Exception:
        return ""
    top = list(de_df.sort_values("padj").index[:top_n])
    sub = df.loc[top]
    sub = (sub - sub.mean(axis=1).values.reshape(-1, 1))
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(sub, cmap="RdBu_r", center=0, ax=ax)
    ax.set_title(f"Top {top_n} DE genes")
    out = Path("outputs") / "figures" / "top_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)

def _umap_plot(df, groups: Dict[str, str]):
    from pathlib import Path
    try:
        import umap
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    import numpy as np
    common = list(df.columns)
    X = df[common].T.values
    reducer = umap.UMAP(n_components=2)
    emb = reducer.fit_transform(X)
    g = None
    if groups:
        import pandas as pd
        gs = pd.Series(groups)
        g = [gs.get(s, "?") for s in common]
    fig, ax = plt.subplots(figsize=(6, 4))
    if g:
        import pandas as pd
        cats = pd.unique(g)
        cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for i, c in enumerate(cats):
            idx = [j for j, lab in enumerate(g) if lab == c]
            ax.scatter(emb[idx, 0], emb[idx, 1], s=12, label=str(c), c=cols[i % len(cols)])
        ax.legend(fontsize=8)
    else:
        ax.scatter(emb[:, 0], emb[:, 1], s=12, c="#777777")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    out = Path("outputs") / "figures" / "umap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)
    rnk = pd.Series(de_df["log2FC"].values, index=de_df.index)
    outdir = Path("outputs") / "gsea"
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        pre = gp.prerank(rnk=rnk, gene_sets="Hallmark_2020", processes=4, permutation_num=100, outdir=str(outdir))
        res = pre.res2d
        res = res.sort_values("fdr")
        out_csv = outdir / "gsea_prerank.csv"
        res.to_csv(out_csv)
        fig_path = outdir / "gsea_top.png"
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            top = res.head(10)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(top.index, -np.log10(top["fdr"].values + 1e-300))
            ax.set_xlabel("-log10(FDR)")
            fig.tight_layout()
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
            return {"gsea_prerank": str(out_csv)}, str(fig_path)
        except Exception:
            return {"gsea_prerank": str(out_csv)}, ""
    except Exception:
        return {}, ""
