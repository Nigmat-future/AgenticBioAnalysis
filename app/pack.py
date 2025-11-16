from pathlib import Path
import shutil

def zip_outputs() -> str:
    base = Path("outputs")
    base.mkdir(parents=True, exist_ok=True)
    out = Path("outputs_package.zip")
    if out.exists():
        out.unlink()
    shutil.make_archive("outputs_package", "zip", root_dir=str(base))
    return str(out)

