#!/usr/bin/env python3
"""Package a checked CLI binary with examples and license notices."""
import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stem = f"scheduling-solver-v{args.version}-{args.target}"
    args.output.mkdir(parents=True, exist_ok=True)
    archive_path = args.output / f"{stem}.tar.gz"
    guide = "# scheduling-solver\n\nRun `./scheduling-solver --help`, then:\n\n```sh\n./scheduling-solver solve examples/flexible.json -o plan.json\n./scheduling-solver check examples/flexible.json plan.json\n./scheduling-solver validate examples/inventories.json\n```\n\nSource, optional CP-SAT/Metal/CUDA tools and measured limits:\nhttps://github.com/louismarie/scheduling-solver-rs\n"
    entries = [("scheduling-solver", args.binary.read_bytes(), 0o755), ("README.md", guide.encode(), 0o644)]
    entries.extend((name, (ROOT / name).read_bytes(), 0o644) for name in ("LICENSE", "NOTICE"))
    entries.extend((f"examples/{path.name}", path.read_bytes(), 0o644) for path in sorted((ROOT / "examples").glob("*.json")))
    with archive_path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, contents, mode in entries:
                    info = tarfile.TarInfo(f"{stem}/{name}")
                    info.size, info.mode, info.mtime = len(contents), mode, 0
                    archive.addfile(info, io.BytesIO(contents))
    print(json.dumps({"path": str(archive_path), "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
