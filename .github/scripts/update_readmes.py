"""Synchronize the repository, product and hardware navigation tables."""
import argparse
from datetime import date
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = ("Instinct", "Radeon", "Ryzen")
MODELS = "| Model | Deployment method | Results |"
LINK = re.compile(r"\[([^]]+)\]\(([^)#]+)(?:#[^)]*)?\)")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def table(text, header):
    """Replace only the data rows, leaving the surrounding prose intact."""
    lines = text.splitlines(keepends=True)
    start = lines.index(header + "\n") + 2
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1

    def render(rows):
        return "".join(lines[:start] + [row + "\n" for row in rows] + lines[end:])

    return [line.rstrip() for line in lines[start:end]], render


def linked_paths(row):
    return [unquote(path).removeprefix("./") for _, path in LINK.findall(row)]


def title(path):
    heading = (ROOT / path).read_text(encoding="utf-8").splitlines()[0]
    return heading.removeprefix("# ").strip().replace("|", "&#124;")


def hardware(hw, guides, updates):
    index = hw / "README.md"
    source = ROOT / index
    if source.exists():
        text = source.read_text(encoding="utf-8")
    else:
        text = (f"# {hw.name}\n\n## Models\n\n{MODELS}\n| --- | --- | --- |\n\n"
                f"[Back to {hw.parent.name}](../README.md)\n")
    previous, render = table(text, MODELS)
    models, rows, seen = {}, [], set()
    for row in previous:
        links = LINK.findall(row)
        if len(links) < 2:
            raise ValueError(f"{index}: invalid deployment row {row}")
        path = hw / linked_paths(row)[1]
        if path not in guides:
            continue
        folder = path.parent.name
        if linked_paths(row)[0].rstrip("/") != folder:
            raise ValueError(f"{index}: wrong model directory for {path}")
        if guides[path].relative_to(hw).as_posix() not in linked_paths(row):
            raise ValueError(f"{index}: expected a link to {guides[path]}")
        label = links[0][0]
        if models.setdefault(folder, label) != label:
            raise ValueError(f"{index}: conflicting model names for {folder}")
        rows.append(row)
        seen.add(path)

    for path in sorted(guides.keys() - seen):
        folder = path.parent.name
        name, _, method = title(path).partition(" — ")
        label = models.setdefault(folder, name if method else folder)
        method = method.removesuffix(" on " + hw.name) or path.stem
        rows.append(f"| [{label}]({folder}/) | [{method}]({path.relative_to(hw)}) "
                    f"| [CSV]({guides[path].relative_to(hw)}) |")
    updates[index] = render(rows)
    return title(index) if source.exists() else hw.name, models


def product(line, devices, guides, updates):
    index = Path(line, "README.md")
    text = (ROOT / index).read_text(encoding="utf-8")
    device_column = "| Hardware | Execution device | Models |" in text
    header = ("| Hardware | Execution device | Models |" if device_column
              else "| Hardware | Published models |")
    old, render = table(text, header)
    details = {}
    if device_column:
        for row in old:
            details[linked_paths(row)[0].split("/")[0]] = row.split("|")[2].strip()
    rows = []
    for hw, (label, models) in devices.items():
        device = f" {details.get(hw.name, '—')} |" if device_column else ""
        entries = []
        for folder, name in models.items():
            methods = sorted(g for g in guides if g.parent == hw / folder)
            if len(methods) == 1:
                entries.append(f"[{name}]({methods[0].relative_to(line)})")
            else:
                links = ", ".join(f"[{g.stem}]({g.relative_to(line)})" for g in methods)
                entries.append(f"{name} ({links})")
        links = "; ".join(entries)
        rows.append(f"| [{label}]({hw.name}/) |{device} {links} |")
    updates[index] = render(rows)


def homepage(devices, guides, files):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    old, render = table(text, "| Added on | Platform | Deployment method |")
    rows, covered = [], set()
    for row in old:
        path = Path(linked_paths(row)[0])
        if path.parts[0] in PRODUCTS and path not in files:
            continue
        rows.append(row)
        covered.add(path)
    for path in sorted(guides.keys() - covered):
        added = git("log", "-1", "--diff-filter=A", "--format=%cs", "--", str(path))
        hw = path.parent.parent
        platform = devices[hw][0].removeprefix(hw.parent.name + " ")
        rows.append(f"| {added or date.today().isoformat()} | {hw.parent.name} / {platform} "
                    f"| [{title(path)}]({path}) |")
    text = render(sorted(rows, key=lambda row: row.split("|")[1], reverse=True))
    _, render = table(text, "| Product line | Hardware | Models |")
    rows = []
    for hw, (label, models) in devices.items():
        links = " · ".join(f"[{name}]({hw}/{folder}/)" for folder, name in models.items())
        rows.append(f"| {hw.parent.name} | [{label}]({hw}/README.md) | {links} |")
    return render(rows)


def generate():
    files = {Path(f) for f in git("ls-files", "-z", "--", *PRODUCTS).split("\0") if f}
    guides, updates, devices = {}, {}, {}
    for path in sorted(files):
        if len(path.parts) != 4 or path.parts[2] == "troubleshooting":
            continue
        if path.name.lower().startswith(("readme", "_")):
            continue
        if path.name.endswith("-results.csv"):
            guide = path.with_name(path.name.removesuffix("-results.csv") + ".md")
            if guide not in files:
                raise ValueError(f"Missing guide for {path}")
        elif path.suffix == ".md":
            csv = path.with_name(path.stem + "-results.csv")
            if csv not in files:
                raise ValueError(f"Missing results for {path}: expected {csv}")
            guides[path] = csv

    for line in PRODUCTS:
        hardware_dirs = {Path(*p.parts[:2]) for p in files if p.parts[0] == line
                         and len(p.parts) >= 3}
        active = {}
        for hw in sorted(hardware_dirs):
            group = {p: csv for p, csv in guides.items() if p.parent.parent == hw}
            if group or hw / "README.md" in files:
                label, models = hardware(hw, group, updates)
                if models:
                    active[hw] = (label, models)
        product(line, active, guides, updates)
        devices.update(active)
    updates[Path("README.md")] = homepage(devices, guides, files)
    return updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        updates = generate()
    except (ValueError, IndexError, OSError) as error:
        parser.error(str(error))
    stale = []
    for path, text in updates.items():
        target = ROOT / path
        if target.is_symlink() or not target.resolve().is_relative_to(ROOT):
            parser.error(f"Unsafe index path {path}")
        if target.exists() and target.read_text(encoding="utf-8") == text:
            continue
        stale.append(str(path))
        if not args.check:
            target.write_text(text, encoding="utf-8")
    if args.check and stale:
        parser.error(f"Outdated: {', '.join(stale)}. Run python3 .github/scripts/update_readmes.py")
    print(f"Checked {len(updates)} indexes. Updated {len(stale)}.")


if __name__ == "__main__":
    main()
