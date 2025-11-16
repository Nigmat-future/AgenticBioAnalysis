from pathlib import Path
from typing import Dict

def load_salmon_quants(quants_dir: str, value_col: str = "NumReads") -> Dict:
    import pandas as pd
    base = Path(quants_dir)
    samples = [p for p in base.iterdir() if p.is_dir()]
    if not samples:
        raise FileNotFoundError(str(base))
    mats = []
    names = []
    for s in samples:
        q = s / "quant.sf"
        if not q.exists():
            continue
        df = pd.read_csv(q, sep="\t")
        df = df[["Name", value_col]]
        df = df.rename(columns={"Name": "feature", value_col: s.name})
        mats.append(df.set_index("feature"))
        names.append(s.name)
    if not mats:
        raise FileNotFoundError("no quant.sf files")
    mat = pd.concat(mats, axis=1)
    mat = mat.fillna(0)
    out = Path("outputs") / "rnaseq"
    out.mkdir(parents=True, exist_ok=True)
    out_csv = out / ("salmon_" + value_col.lower() + ".csv")
    mat.to_csv(out_csv)
    return {"status": "ok", "path": str(out_csv), "samples": names}

def load_featurecounts(counts_files: str) -> Dict:
    import pandas as pd
    base = Path(counts_files)
    files = list(base.glob("*.txt"))
    if not files:
        raise FileNotFoundError(str(base))
    mats = []
    names = []
    for f in files:
        df = pd.read_csv(f, sep="\t")
        col = df.columns[-1]
        df = df[[df.columns[0], col]]
        df = df.rename(columns={df.columns[0]: "feature", col: f.stem})
        mats.append(df.set_index("feature"))
        names.append(f.stem)
    mat = pd.concat(mats, axis=1).fillna(0)
    out = Path("outputs") / "rnaseq"
    out.mkdir(parents=True, exist_ok=True)
    out_csv = out / "featurecounts_counts.csv"
    mat.to_csv(out_csv)
    return {"status": "ok", "path": str(out_csv), "samples": names}

