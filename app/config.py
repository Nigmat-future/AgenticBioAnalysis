import json

def load_config(path: str) -> dict:
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

def merge_cli_config(base: dict, extra: dict) -> dict:
    out = dict(base or {})
    for k, v in extra.items():
        if v:
            out[k] = v
    return out

