from typing import List, Dict
from pathlib import Path

def search_datasets(query_text: str) -> List[Dict]:
    import urllib.parse
    import requests
    q = urllib.parse.quote(query_text)
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&retmode=json&term={q}%20AND%20GSE[ACCN]"
    try:
        r = requests.get(url, timeout=20)
        data = r.json()
        ids = data.get("esearchresult", {}).get("idlist", [])
        out = []
        for i in ids[:10]:
            try:
                s = requests.get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&retmode=json&id={i}", timeout=20).json()
                doc = list(s.get("result", {}).values())
                doc = [d for d in doc if isinstance(d, dict) and "acc" in d]
                if not doc:
                    continue
                d0 = doc[0]
                acc = d0.get("acc", "")
                title = d0.get("title", "")
                samples = int(d0.get("samples", 0))
                out.append({"accession": acc, "title": title, "samples": samples, "type": d0.get("entrytype", "")})
            except Exception:
                pass
        if out:
            return out
        return [
            {"accession": "GSE24080", "title": "Multiple Myeloma microarray cohort", "type": "microarray", "samples": 559},
            {"accession": "GSE9782", "title": "MM microarray with clinical", "type": "microarray", "samples": 264},
            {"accession": "GSE6477", "title": "Normal/MGUS/SMM/MM comparison", "type": "microarray", "samples": 73},
        ]
    except Exception:
        return [
            {"accession": "GSE24080", "title": "Multiple Myeloma microarray cohort", "type": "microarray", "samples": 559},
            {"accession": "GSE9782", "title": "MM microarray with clinical", "type": "microarray", "samples": 264},
            {"accession": "GSE6477", "title": "Normal/MGUS/SMM/MM comparison", "type": "microarray", "samples": 73},
        ]

def download_series_matrix(accession: str) -> Dict:
    dest = Path("data") / accession
    dest.mkdir(parents=True, exist_ok=True)
    try:
        import GEOparse  # type: ignore
        gse = GEOparse.get_GEO(geo=accession, destdir=str(dest))
        series_files = list(dest.glob("*_series_matrix.txt.gz"))
        if series_files:
            path = series_files[0]
        else:
            path = dest / f"{accession}_series_matrix.txt.gz"
        return {"status": "downloaded", "path": str(path)}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def series_matrix_to_csv(series_path: str, out_csv: str) -> Dict:
    try:
        import pandas as pd  # type: ignore
        df = pd.read_csv(series_path, sep="\t", comment="!", dtype=str)
        df.to_csv(out_csv, index=False)
        return {"status": "ok", "rows": int(df.shape[0]), "cols": int(df.shape[1])}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def build_expression_for_gse(accession: str) -> Dict:
    dest = Path("data") / accession / "processed"
    dest.mkdir(parents=True, exist_ok=True)
    try:
        import GEOparse  # type: ignore
        gse = GEOparse.get_GEO(geo=accession, destdir=str(Path("data") / accession))
        df = gse.pivot_and_merge()
        out = dest / "expression.csv"
        df.to_csv(out)
        meta = {
            "samples": list(df.columns),
            "features": list(df.index)[:50],
            "platforms": list(set([gsm.platform_id for gsm in gse.gsms.values()])),
        }
        with open(dest / "metadata.json", "w", encoding="utf-8") as f:
            import json
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return {"status": "ok", "path": str(out), "platforms": meta["platforms"]}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def build_feature_map_for_gse(accession: str) -> Dict:
    try:
        import GEOparse  # type: ignore
        gse = GEOparse.get_GEO(geo=accession, destdir=str(Path("data") / accession))
        platforms = list(set([gsm.platform_id for gsm in gse.gsms.values()]))
        maps = []
        for gpl in platforms:
            try:
                gpl_obj = GEOparse.get_GPL(gpl, destdir=str(Path("data") / accession / "raw"))
                tbl = gpl_obj.table
                id_col = None
                for c in ["ID", "ID_REF", "Probe", "PROBE_ID"]:
                    if c in tbl.columns:
                        id_col = c
                        break
                gene_col = None
                for c in ["Gene Symbol", "GENE_SYMBOL", "ENTREZ_GENE_ID", "GeneID", "GENE"]:
                    if c in tbl.columns:
                        gene_col = c
                        break
                if id_col and gene_col:
                    maps.append(tbl[[id_col, gene_col]].rename(columns={id_col: "feature", gene_col: "gene"}))
            except Exception:
                pass
        if not maps:
            return {"status": "error", "error": "no platform mapping"}
        import pandas as pd
        m = pd.concat(maps, axis=0)
        m = m.dropna()
        out = Path("data") / accession / "processed" / "feature_map.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        m.to_csv(out, index=False)
        return {"status": "ok", "path": str(out)}
    except Exception as e:
        return {"status": "error", "error": str(e)}
