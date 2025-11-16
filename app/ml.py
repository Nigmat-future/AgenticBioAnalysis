from pathlib import Path
from typing import Dict

def _read_labels(path: str):
    import pandas as pd
    df = pd.read_csv(path)
    if "label" not in df.columns:
        df.columns = [c.strip() for c in df.columns]
    return dict(zip(df[df.columns[0]].astype(str), df[df.columns[1]].astype(str)))

def _intersect_df_labels(df, labels: Dict[str, str]):
    cols = [c for c in df.columns if c in labels]
    df2 = df[cols]
    y = [labels[c] for c in cols]
    return df2, y, cols

def _select_features(df, y, method: str, top_n: int):
    import numpy as np
    import pandas as pd
    if method == "variance":
        v = df.var(axis=1)
        top = list(v.sort_values(ascending=False).index[:top_n])
        return df.loc[top]
    if method == "topde":
        import scipy.stats as st
        ys = pd.Series(y)
        a = ys.unique()
        if len(a) < 2:
            return df
        g1 = [i for i, t in enumerate(y) if t == a[0]]
        g2 = [i for i, t in enumerate(y) if t == a[1]]
        m = []
        for f in df.index:
            x1 = df.loc[f].values[g1]
            x2 = df.loc[f].values[g2]
            try:
                p = st.ttest_ind(x1, x2, equal_var=False).pvalue
            except Exception:
                p = 1.0
            m.append((f, p))
        top = [k for k, _ in sorted(m, key=lambda x: x[1])[:top_n]]
        return df.loc[top]
    if method == "lasso":
        try:
            from sklearn.linear_model import LogisticRegressionCV
            from sklearn.preprocessing import StandardScaler
        except Exception:
            return df
        import numpy as np
        import pandas as pd
        X = df.T.values
        X = StandardScaler().fit_transform(X)
        ys = pd.Series(y).astype("category").cat.codes.values
        try:
            clf = LogisticRegressionCV(penalty="l1", solver="liblinear", cv=3, max_iter=1000).fit(X, ys)
            coef = np.abs(clf.coef_[0])
            idx = np.argsort(coef)[::-1][:top_n]
            feats = list(df.index[idx])
            return df.loc[feats]
        except Exception:
            return df
    return df

def _train_classifier(df, y, algo: str, cv: int, test_size: float, search: str = ""):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, roc_curve, precision_recall_curve, confusion_matrix
    import numpy as np
    import pandas as pd
    import joblib
    import matplotlib.pyplot as plt
    X = df.T.values
    ys = pd.Series(y).astype("category").cat.codes.values
    X_train, X_test, y_train, y_test = train_test_split(X, ys, test_size=test_size, stratify=ys, random_state=42)
    if algo == "logistic":
        from sklearn.linear_model import LogisticRegression
        model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    elif algo == "svm":
        from sklearn.svm import SVC
        model = Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True))])
    elif algo == "rf":
        from sklearn.ensemble import RandomForestClassifier
        model = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
    else:
        try:
            import xgboost as xgb
            model = Pipeline([("scaler", StandardScaler()), ("clf", xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8))])
        except Exception:
            from sklearn.ensemble import RandomForestClassifier
            model = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
    if search in ["random", "grid"]:
        try:
            from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
            param_grid = {}
            if algo == "logistic":
                from numpy import logspace
                param_grid = {"clf__C": logspace(-3, 3, 10), "clf__penalty": ["l2"], "clf__solver": ["lbfgs"]}
            elif algo == "svm":
                from numpy import logspace
                param_grid = {"clf__C": logspace(-3, 3, 10), "clf__gamma": ["scale", "auto"], "clf__kernel": ["rbf", "linear"]}
            elif algo == "rf":
                param_grid = {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [None, 5, 10, 20]}
            else:
                try:
                    import xgboost as xgb
                    param_grid = {"clf__n_estimators": [100, 200, 300], "clf__learning_rate": [0.05, 0.1, 0.2], "clf__max_depth": [3, 5, 7]}
                except Exception:
                    param_grid = {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [None, 5, 10]}
            searcher = RandomizedSearchCV(model, param_distributions=param_grid, n_iter=10, cv=cv, n_jobs=-1, random_state=42) if search == "random" else GridSearchCV(model, param_grid=param_grid, cv=cv, n_jobs=-1)
            searcher.fit(X_train, y_train)
            model = searcher.best_estimator_
            bp = Path("outputs") / "ml" / "best_params.json"
            bp.parent.mkdir(parents=True, exist_ok=True)
            import json
            with open(bp, "w", encoding="utf-8") as f:
                json.dump(getattr(searcher, "best_params_", {}), f)
        except Exception:
            pass
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1] if hasattr(model.named_steps["clf"], "predict_proba") else None
    pred = model.predict(X_test)
    auc = roc_auc_score(y_test, prob) if prob is not None else float("nan")
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    fig_dir = Path("outputs") / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    roc_path = ""
    pr_path = ""
    cm_path = ""
    imp_path = ""
    if prob is not None:
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr)
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        rp = fig_dir / "ml_roc.png"
        plt.tight_layout()
        plt.savefig(rp, dpi=150)
        plt.close()
        roc_path = str(rp)
        pr, rc, _ = precision_recall_curve(y_test, prob)
        plt.figure(figsize=(6, 4))
        plt.plot(rc, pr)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        pp = fig_dir / "ml_pr.png"
        plt.tight_layout()
        plt.savefig(pp, dpi=150)
        plt.close()
        pr_path = str(pp)
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.title("Confusion")
    cp = fig_dir / "ml_confusion.png"
    plt.tight_layout()
    plt.savefig(cp, dpi=150)
    plt.close()
    cm_path = str(cp)
    try:
        import numpy as np
        if hasattr(model.named_steps["clf"], "feature_importances_"):
            imp = model.named_steps["clf"].feature_importances_
            feats = np.array(df.index)
            top_idx = np.argsort(imp)[::-1][:50]
            top_feats = list(feats[top_idx])
        elif hasattr(model.named_steps["clf"], "coef_"):
            coef = np.abs(model.named_steps["clf"].coef_)
            if coef.ndim > 1:
                coef = coef[0]
            feats = np.array(df.index)
            top_idx = np.argsort(coef)[::-1][:50]
            top_feats = list(feats[top_idx])
        else:
            from sklearn.inspection import permutation_importance
            res = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
            imp = res.importances_mean
            feats = np.array(df.index)
            top_idx = np.argsort(imp)[::-1][:50]
            top_feats = list(feats[top_idx])
        plt.figure(figsize=(6, 5))
        plt.barh(range(len(top_idx)), np.array(top_idx))
        ip = fig_dir / "ml_importance.png"
        plt.tight_layout()
        plt.savefig(ip, dpi=150)
        plt.close()
        imp_path = str(ip)
    except Exception:
        top_feats = []
    out_dir = Path("outputs") / "ml" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / "model.pkl"
    joblib.dump(model, mp)
    feats_path = Path("outputs") / "ml" / "top_features.csv"
    feats_path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame({"feature": top_feats}).to_csv(feats_path, index=False)
    return {
        "auc": float(auc) if not np.isnan(auc) else None,
        "accuracy": float(acc),
        "f1": float(f1),
        "roc_path": roc_path,
        "pr_path": pr_path,
        "cm_path": cm_path,
        "imp_path": imp_path,
        "model_path": str(mp),
        "top_features_path": str(feats_path),
        "best_params_path": str(Path("outputs")/"ml"/"best_params.json") if search in ["random", "grid"] else "",
    }

def _cluster_kmeans(df, k: int):
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    X = df.T.values
    km = KMeans(n_clusters=k, random_state=42).fit(X)
    labels = km.labels_
    sil = silhouette_score(X, labels)
    pca = PCA(n_components=2).fit_transform(X)
    fig_dir = Path("outputs") / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    import numpy as np
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for c in range(k):
        idx = np.where(labels == c)[0]
        plt.scatter(pca[idx, 0], pca[idx, 1], s=12, c=cols[c % len(cols)])
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    cp = fig_dir / "ml_cluster.png"
    plt.tight_layout()
    plt.savefig(cp, dpi=150)
    plt.close()
    lab_path = Path("outputs") / "ml" / "clusters.csv"
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample": list(df.columns), "cluster": list(labels)}).to_csv(lab_path, index=False)
    return {"silhouette": float(sil), "cluster_path": str(lab_path), "cluster_plot": str(cp)}

def _read_survival(path: str):
    import pandas as pd
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if len(df.columns) < 3:
        return {}
    return {str(df.iloc[i, 0]): (float(df.iloc[i, 1]), int(df.iloc[i, 2])) for i in range(len(df))}

def _cindex(times, events, scores):
    import numpy as np
    n = len(times)
    conc = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if events[i] == 1 and times[i] < times[j]:
                total += 1
                if scores[i] > scores[j]:
                    conc += 1
                elif scores[i] == scores[j]:
                    conc += 0.5
            elif events[j] == 1 and times[j] < times[i]:
                total += 1
                if scores[j] > scores[i]:
                    conc += 1
                elif scores[i] == scores[j]:
                    conc += 0.5
    return float(conc / total) if total > 0 else float("nan")

def _km_and_cox(df, surv_map, features):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    cols = [c for c in df.columns if c in surv_map]
    if not cols:
        return {"km_path": "", "cindex": None, "cox_table": ""}
    df2 = df[cols]
    times = np.array([surv_map[c][0] for c in cols])
    events = np.array([surv_map[c][1] for c in cols])
    if not features:
        features = list(df2.index)
    sel = df2.loc[features]
    score = sel.mean(axis=0).values
    med = np.median(score)
    grp = (score >= med).astype(int)
    km_path = ""
    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test
        km = KaplanMeierFitter()
        fig_dir = Path("outputs") / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(6, 4))
        km.fit(times[grp == 0], event_observed=events[grp == 0])
        km.plot(ci_show=False)
        km.fit(times[grp == 1], event_observed=events[grp == 1])
        km.plot(ci_show=False)
        kp = fig_dir / "survival_km.png"
        plt.tight_layout()
        plt.savefig(kp, dpi=150)
        plt.close()
        km_path = str(kp)
        lr = logrank_test(times[grp == 0], times[grp == 1], event_observed_A=events[grp == 0], event_observed_B=events[grp == 1])
        lr_p = float(lr.p_value)
    except Exception:
        lr_p = None
    try:
        from lifelines import CoxPHFitter
        td = sel.T.copy()
        td["time"] = times
        td["event"] = events
        cph = CoxPHFitter()
        cph.fit(td, duration_col="time", event_col="event")
        cox_table_path = Path("outputs") / "ml" / "cox_table.csv"
        cox_table_path.parent.mkdir(parents=True, exist_ok=True)
        cph.summary.to_csv(cox_table_path)
        cind = float(cph.concordance_index_)
        return {"km_path": km_path, "cindex": cind, "logrank_p": lr_p, "cox_table": str(cox_table_path)}
    except Exception:
        cind = _cindex(times, events, score)
        return {"km_path": km_path, "cindex": cind, "logrank_p": lr_p, "cox_table": ""}

def run_ml(input_path: str, labels_path: str, task: str, algo: str, feature_select: str, top_n: int, cv: int, test_size: float, batch_file: str = "", covariates_file: str = "", search: str = "") -> Dict:
    from .pipeline import _read_matrix
    df = _read_matrix(input_path)
    if task == "survival":
        surv = _read_survival(labels_path)
        if not surv:
            return {"task": task, "error": "invalid survival labels"}
        try:
            import pandas as pd
            v = df.var(axis=1)
            feats = list(v.sort_values(ascending=False).index[:top_n])
        except Exception:
            feats = list(df.index[:top_n])
        res = _km_and_cox(df, surv, feats)
        return {"task": task, "metrics": res}
    labels = _read_labels(labels_path)
    df2, y, cols = _intersect_df_labels(df, labels)
    df2 = _select_features(df2, y, feature_select, top_n)
    if task == "classify":
        metrics = _train_classifier(df2, y, algo, cv, test_size, search=search)
        return {"task": task, "algo": algo, "feature_select": feature_select, "metrics": metrics, "search": search}
    if task == "cluster":
        res = _cluster_kmeans(df2, 2)
        return {"task": task, "algo": "kmeans", "metrics": res}
    return {"task": task, "error": "unsupported"}