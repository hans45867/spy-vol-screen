"""Build the folder (and zip) to upload to the openJiuwen Agentic Hub.

    python tools/build_skill_folder.py            # -> dist/spy-vol-screen/ and dist/spy-vol-screen-<version>.zip

Copies the files git tracks (plus new, not-ignored files), so run outputs, fetched data,
virtual environments and caches are never included. Then it checks the package rules:
SKILL.md at the root, its `name` equal to the folder name, a description and version, and
the scripts and sample data the quick start needs.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["SKILL.md", "README.md", "LICENSE", "requirements.txt", "scripts/volarb_cli.py",
            "src/volarb/cli.py", "config/example_synthetic.yaml",
            "examples/synthetic/data/spy_option_chain.csv", "examples/synthetic/data/snapshot_meta.json",
            "examples/synthetic/expected/key_numbers.json"]
LEAK = re.compile(r"[A-Za-z]:\\Users\\|/Users/|/home/\w|api[_-]?key\s*[:=]\s*\S|BEGIN [A-Z ]*PRIVATE KEY")


def frontmatter(text: str) -> dict:
    m = re.match(r"\s*---\n(.*?)\n---\n", text, re.S)
    if not m:
        sys.exit("SKILL.md has no YAML frontmatter")
    import yaml

    return yaml.safe_load(m.group(1)) or {}


def main() -> None:
    meta = frontmatter((ROOT / "SKILL.md").read_text(encoding="utf-8"))
    name, version = str(meta.get("name", "")), str(meta.get("version", ""))
    if not name or not str(meta.get("description", "")).strip() or not version:
        sys.exit("SKILL.md frontmatter needs name, description and version")
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                           check=True, capture_output=True, text=True).stdout.split("\n")
    files = sorted(f for f in files if f and (ROOT / f).is_file())
    missing = [f for f in REQUIRED if f not in files]
    if missing:
        sys.exit(f"missing from the package: {missing}")

    dist = ROOT / "dist"
    target = dist / name
    if target.exists():
        shutil.rmtree(target)
    leaks = []
    for f in files:
        dst = target / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
        if dst.suffix in {".py", ".md", ".yaml", ".toml", ".txt", ".json"} and f != "tools/build_skill_folder.py":
            for i, line in enumerate(dst.read_text(encoding="utf-8").splitlines(), 1):
                if LEAK.search(line) and "<you>" not in line:
                    leaks.append(f"{f}:{i}: {line.strip()[:100]}")
    if leaks:
        sys.exit("possible local path or secret in the package:\n" + "\n".join(leaks))
    if target.name != name:
        sys.exit(f"folder {target.name} does not match SKILL.md name {name}")

    zpath = dist / f"{name}-{version}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(target / f, f"{name}/{f}")
    size = sum((target / f).stat().st_size for f in files)
    print(f"built {target} ({len(files)} files, {size / 1024:.0f} KiB) and {zpath.name}")
    print(f"SKILL.md: name={name} version={version}; upload the folder {target}")


if __name__ == "__main__":
    main()
