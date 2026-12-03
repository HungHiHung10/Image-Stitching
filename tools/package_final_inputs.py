"""Package the checked-out code, notebook and data for extraction on Colab."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]


def package(dataset, output):
    if dataset.resolve() == output.resolve():
        raise ValueError("Choose a different path for the Colab package.")
    files = [ROOT / name for name in ("README.md", "requirements.txt", "team.json",
                                      "notebooks/Group22_Final.ipynb")]
    for folder in ("src", "tools"):
        files.extend(path for path in (ROOT / folder).rglob("*")
                     if path.is_file()
                     and (path.name == "Makefile" or path.suffix in {".cu", ".cuh", ".cpp", ".h", ".py"}))

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=output.name, suffix=".tmp", delete=False) as temp:
        staged = Path(temp.name)
    try:
        with ZipFile(dataset) as data, ZipFile(staged, "w") as bundle:
            names = set()
            for member in data.infolist():
                name = member.filename
                if (not name.startswith("dataset/") or "\\" in name
                        or any(part in {".", ".."} or ":" in part for part in name.split("/"))
                        or name in names):
                    raise ValueError(f"Invalid dataset archive entry: {name}")
                names.add(name)
                if not member.is_dir():
                    with data.open(member) as source, bundle.open(ZipInfo(name), "w") as dest:
                        copyfileobj(source, dest)
            for path in sorted(files):
                entry = ZipInfo(path.relative_to(ROOT).as_posix())
                bundle.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    with output.open("rb") as stream:
        sha256 = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
    print(f"{output} ({output.stat().st_size:,} bytes)")
    print("SHA-256:", sha256.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dist/Group22_Final_Dataset.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/Group22_Final_Inputs.zip")
    args = parser.parse_args()
    package(args.dataset, args.output)
