import re

DISEASE_ALIASES = {
    "multiple myeloma": ["multiple myeloma", "mm"],
    "骨髓瘤": ["骨髓瘤", "多发性骨髓瘤", "多发性 骨髓瘤"],
}

PHENOTYPE_ALIASES = {
    "relapsed/refractory": ["rrmm", "relapsed", "refractory", "复发", "难治", "复发难治"],
}

DATA_TYPE_ALIASES = {
    "mutation": ["突变", "变异", "mutation", "mutational", "wes", "wgs", "vcf", "maf"],
    "expression": ["表达", "表达谱", "expression", "rna-seq", "微阵列", "芯片"],
}

GOAL_ALIASES = {
    "mutation_genes": ["突变基因", "mutation genes", "mutated genes"],
    "differential_expression": ["差异表达", "differential expression", "差异基因"],
}

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())

def match_from_aliases(text: str, aliases: dict, default: str = "") -> str:
    for key, vals in aliases.items():
        for v in vals:
            if v in text:
                return key
    return default

def parse_query(text: str) -> dict:
    t = normalize_text(text)
    disease = match_from_aliases(t, DISEASE_ALIASES, "multiple myeloma")
    phenotype = match_from_aliases(t, PHENOTYPE_ALIASES, "")
    data_type = match_from_aliases(t, DATA_TYPE_ALIASES, "expression")
    goal = match_from_aliases(t, GOAL_ALIASES, "differential_expression" if data_type == "expression" else "mutation_genes")
    return {
        "raw_text": text,
        "disease": disease,
        "phenotype": phenotype,
        "data_type": data_type,
        "analysis_goal": goal,
    }

