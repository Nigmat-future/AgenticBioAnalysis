import urllib.parse
import requests

def search_sra(query_text: str, retmax: int = 10) -> list:
    q = urllib.parse.quote(query_text)
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=sra&retmode=json&term={q}"
    try:
        r = requests.get(url, timeout=20)
        ids = r.json().get("esearchresult", {}).get("idlist", [])[:retmax]
        out = []
        for i in ids:
            try:
                s = requests.get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=sra&retmode=json&id={i}", timeout=20).json()
                doc = list(s.get("result", {}).values())
                doc = [d for d in doc if isinstance(d, dict) and "expxml" in d]
                if not doc:
                    continue
                d0 = doc[0]
                out.append({"uid": i, "title": d0.get("title", ""), "link": f"https://www.ncbi.nlm.nih.gov/sra/{i}"})
            except Exception:
                pass
        return out
    except Exception:
        return []

