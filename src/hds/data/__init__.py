from pathlib import Path
import urllib.request

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def fetch(url: str, dest: Path) -> Path:
    """Download url to dest once; later calls reuse the file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url} -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest
