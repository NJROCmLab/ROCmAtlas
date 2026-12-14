"""Generate the Instinct model list from hardware indexes and check guide coverage."""
import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1] / "Instinct"
INDEX = ROOT / "README.md"
HEADER = "| Hardware | Published models |\n| --- | --- |"


def hardware_row(hw):
    guides = {p.relative_to(hw).as_posix() for p in hw.glob("*/*.md")
              if p.name != "README.md" and not p.name.startswith("_")}
    if not guides and not (hw / "README.md").exists():
        return None
    index = hw / "README.md"
    if not index.exists():
        raise ValueError(f"Missing {index}")
    models = {}
    linked = set()
    for line in index.read_text(encoding="utf-8").splitlines():
        cells = line.strip().strip("|").split("|")
        if len(cells) < 2 or not line.lstrip().startswith("|"):
            continue
        first = re.fullmatch(r"\[([^]]+)\]\((?:\./)?([^/()]+)/?\)", cells[0].strip())
        if not first:
            continue
        label, folder = first.groups()
        paths = re.findall(r"\]\(([^)#]+\.md)(?:#[^)]*)?\)", cells[1])
        if not paths:
            raise ValueError(f"{index}: no guide for {label}")
        if models.setdefault(folder, label) != label:
            raise ValueError(f"{index}: inconsistent labels for {folder}")
        for path in paths:
            path = unquote(path).removeprefix("./")
            if path not in guides or path.split("/")[0] != unquote(folder):
                raise ValueError(f"{index}: invalid guide link {path}")
            linked.add(path)
    if not models:
        return None
    if guides - linked:
        raise ValueError(f"{index}: missing guides {sorted(guides - linked)}")
    links = "; ".join(f"[{label}]({hw.name}/{folder}/)" for folder, label in models.items())
    return f"| [{hw.name}]({hw.name}/) | {links} |"


def tree_lines(tree, prefix=""):
    names = sorted(tree, key=lambda n: (bool(tree[n]), n != "README.md", n.casefold().replace("-results.csv", ".md~")))
    for i, name in enumerate(names):
        last = i == len(names) - 1
        yield prefix + ("└── " if last else "├── ") + name + ("/" if tree[name] else "")
        yield from tree_lines(tree[name], prefix + ("    " if last else "│   "))


def root_layout(old):
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "Instinct", "Radeon", "Ryzen",
         "README.md", "BENCHMARK_RESULTS_FORMAT.md", "CONTRIBUTING.md", "LICENSE"],
        cwd=ROOT.parent,
    ).decode().split("\0")
    tree = {}
    for name in files:
        if not name.endswith((".md", ".csv")) and name != "LICENSE":
            continue
        node = tree
        for part in name.split("/"):
            node = node.setdefault(part, {})
    start = "## Layout\n\n```text\nROCmAtlas/\n"
    if old.count(start) != 1:
        raise ValueError("Expected a single Layout tree in README.md")
    before, body = old.split(start)
    _, end, after = body.partition("\n```")
    if not end:
        raise ValueError("Missing closing fence for Layout in README.md")
    return before + start + "\n".join(tree_lines(tree)) + end + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    old = INDEX.read_text(encoding="utf-8")
    if old.count(HEADER) != 1:
        parser.error("Expected one hardware table in Instinct/README.md")
    before, after = old.split(HEADER)
    try:
        rows = [hardware_row(p) for p in sorted(ROOT.iterdir()) if p.is_dir()]
    except ValueError as exc:
        parser.error(str(exc))
    table = "\n".join(filter(None, rows))
    if not table:
        parser.error("No published guides found")
    tail = re.sub(r"^(?:\n\|[^\n]*)*", "", after)
    new = before + HEADER + "\n" + table + tail
    root = ROOT.parent / "README.md"
    current = root.read_text(encoding="utf-8")
    updates = {INDEX: new, root: root_layout(current)}
    stale = [p for p, text in updates.items() if p.read_text(encoding="utf-8") != text]
    if args.check and stale:
        names = ", ".join(str(p.relative_to(ROOT.parent)) for p in stale)
        parser.error(f"Outdated: {names}. Run python3 scripts/instinct_index.py")
    for path in stale:
        path.write_text(updates[path], encoding="utf-8")


if __name__ == "__main__":
    main()
