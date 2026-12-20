"""Install Julia Pelzer's published DaRUS random-K LGCNN and benchmark data."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


BASE = "https://darus.uni-stuttgart.de/api/access/datafile/"
# Filename, download identifier, published archive MD5, repository destination.
ASSETS = {
    "step1": ("LGCNN_step1_randomK.zip", "382715", "68fd3a2c83e75684972a2e8dc3cac5ec",
              "models/LGCNN_step1_randomK"),
    "step3": ("LGCNN_step3_randomK.zip", "382714", "12b4c1cf242036e444b22762d056a819",
              "models/LGCNN_step3_randomK"),
    "temperature": ("dataset_giant_100hp_varyK inputs_pki outputs_t.zip",
                    ":persistentId/?persistentId=doi:10.18419/DARUS-4467/9",
                    "28a4f81008dc4e82fb0f852a0b3000f9", "data/synthetic_release/prepared_temperature"),
    "velocity": ("dataset_giant_100hp_varyK inputs_pki outputs_xy.zip",
                 ":persistentId/?persistentId=doi:10.18419/DARUS-4467/8",
                 "ff605fc3234e04003d7167a9f10665b2", "data/synthetic_release/prepared_velocity"),
    "raw": ("random_perm_3dp.zip", "388245", "4070f1a472a86507054a38471db90b0c",
            "data/synthetic_release/raw"),
}


def archive_md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install(key, root, source, download):
    name, file_id, checksum, directory = ASSETS[key]
    destination = root / directory
    marker = destination / ".darus-md5"
    if marker.is_file() and marker.read_text().strip() == checksum:
        return destination
    if destination.exists():
        raise FileExistsError(f"Unverified installation already exists at {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "asset"
        stage.mkdir()
        archive = source / name
        if not archive.is_file():
            if not download:
                raise FileNotFoundError(f"{archive} is missing. Supply --archives DIR or --download.")
            archive = Path(tmp) / name
            with urlopen(BASE + file_id, timeout=120) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target, 1024 * 1024)
        if archive_md5(archive) != checksum:
            raise ValueError(f"{name} differs from its published MD5 {checksum}")
        if key == "raw":
            # Preserve the complete PFLOTRAN release and avoid a second expanded copy.
            shutil.copyfile(archive, stage / name)
        else:
            with ZipFile(archive) as z:
                for entry in z.infolist():
                    parts = entry.filename.split("/")
                    if entry.is_dir() or len(parts) < 2:
                        continue
                    relative = Path(*parts[1:])
                    if key in {"step1", "step3"} and relative.as_posix() not in {
                        "model.pt", "info.yaml", "HPS_options.yaml", "command_line_arguments.yaml"
                    }:
                        continue
                    target = (stage / relative).resolve()
                    if not target.is_relative_to(stage.resolve()):
                        raise ValueError(f"Invalid archive member {entry.filename}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(entry) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
            required = ("model.pt", "info.yaml", "HPS_options.yaml") if key.startswith("step") else (
                "info.yaml", "Inputs", "Labels")
            if any(not (stage / item).exists() for item in required):
                raise ValueError(f"Incomplete asset in {name}")
        (stage / marker.name).write_text(checksum + "\n")
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--archives", type=Path, default=Path.cwd())
    parser.add_argument("--download", action="store_true", help="Download missing archives from DaRUS")
    parser.add_argument("--assets", nargs="+", choices=ASSETS, default=list(ASSETS))
    args = parser.parse_args()
    for key in args.assets:
        print(install(key, args.root.resolve(), args.archives, args.download), flush=True)


if __name__ == "__main__":
    main()
