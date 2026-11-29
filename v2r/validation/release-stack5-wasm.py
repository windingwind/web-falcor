"""Release the committed wasm modules of a certified stack/5 engine commit as a stand-alone, hash-pinned artifact.

The certified source.tar.gz (stage-stack5-driver-gate.sh) never contained packages/falcor/wasm/, so a stage built
from the certified artifacts alone cannot load an imported scene (loadMikkTSpace fails). This writes, without touching
the pin or source.tar.gz:

  OUT/wasm.tar.gz            git archive COMMIT packages/falcor/wasm, gzip -n
  OUT/wasm-manifest.json     engine commit/tree, tar sha256, per-file sha256 and git blob id, and the sha256 of a
                             freshly regenerated source.tar.gz (must equal the certified one, so no pinned sha moves)

  release-stack5-wasm.py ENGINE_REPO COMMIT OUT --certified-source-sha256 SHA [--pin PIN_JSON]
  release-stack5-wasm.py --add STAGE OUT       verify OUT/wasm.tar.gz against its manifest and the stage's engine
                                              commit, copy it into STAGE and pin it in STAGE/identity.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

SOURCE_PATHS = (
    "package.json", "package-lock.json", "tsconfig.base.json", "packages/falcor/src", "packages/falcor/shaders",
    "packages/falcor/package.json", "packages/render-passes/src", "packages/render-passes/package.json",
    "scripts/vite-plugin-dir-listing.mjs", "v2r",
)  # exactly stage-stack5-driver-gate.sh's source.tar.gz list


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive(repo: Path, commit: str, *paths: str) -> bytes:
    """git archive | gzip -n, as the stage script does (gzip -n: no name or timestamp in the header)."""
    raw = subprocess.run(["git", "-C", str(repo), "archive", commit, *paths], check=True, capture_output=True).stdout
    return subprocess.run(["gzip", "-n"], input=raw, check=True, capture_output=True).stdout


def members(tar_bytes: bytes) -> dict[str, str]:
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(tar_bytes))) as tar:
        return {m.name: sha256(tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()}  # type: ignore[union-attr]


def release(arguments: argparse.Namespace) -> None:
    repo, out = arguments.repo, arguments.out
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{arguments.commit}^{{commit}}"],
                            check=True, capture_output=True, text=True).stdout.strip()
    tree = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{commit}^{{tree}}"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if arguments.pin:
        pin = json.loads(arguments.pin.read_text())
        if pin["engine_commit"] != commit or pin["engine_tree"] != tree:
            raise SystemExit("The commit is not the pinned engine commit/tree.")
    source_sha = sha256(archive(repo, commit, *SOURCE_PATHS))
    if source_sha != arguments.certified_source_sha256:
        raise SystemExit(f"Regenerated source.tar.gz {source_sha} differs from the certified one; stop.")
    wasm = archive(repo, commit, "packages/falcor/wasm")
    blobs = dict(
        line.split("\t")[::-1] for line in subprocess.run(
            ["git", "-C", str(repo), "ls-tree", "-r", "--format=%(objectname)\t%(path)", commit, "packages/falcor/wasm"],
            check=True, capture_output=True, text=True).stdout.splitlines()
    )
    files = {path: {"sha256": digest, "git_blob": blobs[path]} for path, digest in sorted(members(wasm).items())}
    out.mkdir(parents=True, exist_ok=False)
    (out / "wasm.tar.gz").write_bytes(wasm)
    manifest = {
        "schema": "v2r.stack5-wasm-release/1",
        "engine_commit": commit,
        "engine_tree": tree,
        "why": "certified source.tar.gz omits packages/falcor/wasm/; imported scenes need MikkTSpace (conductor 2026-11-29)",
        "certified_source_tar_sha256": source_sha,
        "wasm_tar_sha256": sha256(wasm),
        "files": files,
        "pin_unchanged": "stack5-pin.json and its components are untouched; source.tar.gz regenerates byte-identically",
    }
    (out / "wasm-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("engine_commit", "certified_source_tar_sha256", "wasm_tar_sha256")}))


def add(arguments: argparse.Namespace) -> None:
    stage, out = arguments.stage, arguments.out
    manifest = json.loads((out / "wasm-manifest.json").read_text())
    wasm = (out / "wasm.tar.gz").read_bytes()
    if sha256(wasm) != manifest["wasm_tar_sha256"] or members(wasm) != {p: f["sha256"] for p, f in manifest["files"].items()}:
        raise SystemExit("wasm.tar.gz does not match its manifest.")
    identity_path = stage / "identity.json"
    identity = json.loads(identity_path.read_text())
    if identity["engine_commit"] != manifest["engine_commit"]:
        raise SystemExit("The stage's engine commit differs from the wasm release.")
    if identity["inputs"].get("source.tar.gz") != manifest["certified_source_tar_sha256"]:
        raise SystemExit("The stage's source.tar.gz is not the certified one.")
    previous = identity["inputs"].get("wasm.tar.gz")
    if previous not in (None, manifest["wasm_tar_sha256"]):
        raise SystemExit("The stage already pins a different wasm.tar.gz.")
    shutil.copyfile(out / "wasm.tar.gz", stage / "wasm.tar.gz")
    identity["inputs"]["wasm.tar.gz"] = manifest["wasm_tar_sha256"]
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(f"pinned wasm.tar.gz {manifest['wasm_tar_sha256']} in {identity_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--add", type=Path, dest="stage")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--certified-source-sha256")
    parser.add_argument("--pin", type=Path)
    arguments = parser.parse_args()
    if arguments.stage is not None:
        (arguments.out,) = map(Path, arguments.paths)
        add(arguments)
        return
    repo, arguments.commit, out = arguments.paths
    arguments.repo, arguments.out = Path(repo), Path(out)
    if not arguments.certified_source_sha256:
        parser.error("--certified-source-sha256 is required")
    release(arguments)


if __name__ == "__main__":
    main()
