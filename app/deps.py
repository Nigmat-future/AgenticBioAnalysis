def has(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False

def available_packages() -> dict:
    names = [
        "pandas",
        "numpy",
        "scipy",
        "matplotlib",
        "gseapy",
        "GEOparse",
    ]
    return {n: has(n) for n in names}

