"""Pobiera wybrane miesięczne archiwa Citi Bike z S3 i rozpakowuje pliki CSV."""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spark_app.common import CONFIG, RAW_DIR


def download(url: str, target: Path) -> None:
    if target.exists() and zipfile.is_zipfile(target):
        print(f"Pomijam pobieranie, plik już jest: {target.name}")
        return
    part = target.with_suffix(".part")
    print(f"Pobieram {url}")
    with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
    part.replace(target)


def extract_csv(archive: Path, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = Path(member.filename).name
            # archiwa zawierają też katalogi i śmieci z macOS
            if member.is_dir() or not name.endswith(".csv") or "__MACOSX" in member.filename:
                continue
            out = target_dir / name
            if not out.exists():
                with zf.open(member) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            count += 1
    return count


def main() -> None:
    zip_dir = RAW_DIR / "zip"
    zip_dir.mkdir(parents=True, exist_ok=True)
    for month in CONFIG["data"]["months"]:
        file_name = f"{month}-citibike-tripdata.zip"
        archive = zip_dir / file_name
        download(CONFIG["data"]["download_base_url"] + file_name, archive)
        csv_count = extract_csv(archive, RAW_DIR / "csv" / month)
        print(f"{file_name}: {csv_count} plików CSV w {RAW_DIR / 'csv' / month}")


if __name__ == "__main__":
    main()
