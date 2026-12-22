"""Build the offline ablation gallery from the validated camera recordings and tables."""

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import zipfile

import PIL
from ablation import D_SEEDS, LOGS, METHODS, ORIGINAL, OUT, PRIMARY, ROOT, level
from render_ablation import selection
from score_ablation import frozen, registry
from verify_ablation import check, digest

NAMES = {
    "rule16": "RGB 16 px",
    "rule20": "RGB 20 px",
    "always": "Always Retry Twice",
    "foreground": "Foreground RGB",
    "skydive": "Skydive",
}
FAULTS = {
    "clean": "Normal",
    "reverse": "Reverse tilt",
    "offset": "Off-center tilt",
    "slide": "Sideways slip",
    "reference": "Reference tilt",
}
SOURCES = (
    "ablation-protocol.md",
    "ablation-results.md",
    "verify.py",
    "verify_ablation.py",
)


def link(path, label, title):
    return (
        f'<a data-movie="{path}" href="{path}" title="{html.escape(title)}">{label}</a>'
    )


def table(cols, rows):
    th = "".join(f"<th>{h}</th>" for h in cols)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def tr(method, cells):
    return (
        '<tr class="'
        + ("live" if method == "skydive" else "rule")
        + '">'
        + "".join(f"<td>{v}</td>" for v in cells)
        + "</tr>"
    )


def rates(data, panel):
    lookup = {
        (r["level"], r["method"]): r for r in data["summary"] if r["panel"] == panel
    }
    metric = "clean" if panel == "matched" else "severe"
    columns = [("clean", "Normal"), ("severe", "Severe")]
    if panel == "matched":
        columns.insert(1, ("mild", "Mild"))
    rows = []
    for m in METHODS:
        cells = [NAMES[m]]
        for l, _ in columns:
            r = lookup[l, m]
            cells.append(f"{r['successes']}/{r['n']}")
        for l, k in [
            ("severe", "contained"),
            ("clean", "first_returns"),
            ("severe", "first_returns"),
        ]:
            r = lookup[l, m]
            cells.append(f"{r[k]}/{r['n']}")
        cells.append(f"{lookup[metric, m]['mean_steps']:.1f}")
        rows.append(tr(m, cells))
    cols = (
        ["Method"]
        + [c for _, c in columns]
        + [
            "Severe + contained",
            "Return first · normal",
            "Return first · severe",
            "Steps · normal" if panel == "matched" else "Steps · severe",
        ]
    )
    return "<article>" + table(cols, rows) + "</article>"


def card(group, seed, p, records):
    l = level(p)
    key = (
        str(seed)
        + "-"
        + ("historical" if group == "previous" and seed in D_SEEDS else l)
    )
    title = (
        str(seed)
        + " · "
        + (l.title() + " " if l != "clean" else "")
        + FAULTS[p.removeprefix("mild_")]
    )
    caption = title + (
        " · Original panel" if group == "previous" else " · Matched panel"
    )
    methods = link(
        f"comparisons/rules-{key}.mp4", "16 px / 20 px / Live", caption + " · RGB rules"
    )
    controls = link(
        f"comparisons/{key}.mp4", "Retry / FG / Live", caption + " · New comparators"
    )
    body = [f'<article><h3>{title}</h3><div class="media">{methods}{controls}</div>']
    rows = []
    for m in METHODS:
        r = records[group, seed, p, m]
        run = r["run"]
        label = link(f"films/{run}.mp4", NAMES[m], caption + " · " + NAMES[m])
        value = (
            "Stop"
            if r["score"] is None
            else str(r["score"]) + ("/10" if not r["outside_ids"] else "/10*")
        )
        score = value if r["success"] else f'<span class="loss">{value}</span>'
        href = f'<a href="evidence/{run}/trace.jsonl" title="Open trace {run}">{r["steps"]}</a>'
        rows.append(
            tr(m, [label, score, r["first_choice"].title(), r["returns"], href])
        )
    body.append(table(["Method", "Target", "First", "Returns", "Steps ↗"], rows))
    body.append(
        f'<div class="media"><small>Still frames</small> <a href="comparisons/rules-{key}-lift.png">Rules</a> <a href="comparisons/{key}-lift.png">Controls</a> <a href="comparisons/{key}-result.png">Outcome</a></div></article>'
    )
    return "".join(body)


def page(data):
    template = (ROOT / "ablation-gallery.html").read_text()
    records = {r["run"]: r for r in data["runs"]}
    cells = {
        (r["panel"], r["seed"], r["profile"], r["method"]): records[r["run"]]
        for r in data["assignments"]
    }
    features = [
        ("briefing.mp4", "Presentation cut"),
        ("comparisons/rules-20106-severe.mp4", "20106 · Why the rules miss"),
        ("comparisons/strength-20106.mp4", "20106 · Normal to severe"),
        ("comparisons/20104-severe.mp4", "20104 · Extra retries"),
    ]
    parts = {
        "FEATURES": "".join(link(p, title, title) for p, title in features),
        "STRENGTH": "".join(
            link(
                f"comparisons/strength-{s}.mp4",
                str(s) + " · Three levels",
                f"Three live trials · {s}",
            )
            for s in D_SEEDS
        ),
        "MATCHED": rates(data, "matched"),
        "PREVIOUS": rates(data, "previous"),
        "PRIMARY_CARDS": "".join(card("matched", s, p, cells) for s, p in PRIMARY),
        "PREVIOUS_CARDS": "".join(card("previous", s, p, cells) for s, p in ORIGINAL),
    }
    for k, v in parts.items():
        marker = f"@@{k}@@"
        assert template.count(marker) == 1
        template = template.replace(marker, v)
    assert "@@" not in template
    return template


def version_info(runs):
    def command(*cmd):
        return subprocess.check_output(cmd, text=True, cwd=ROOT.parent).splitlines()[0]

    files = [
        p for p in ROOT.iterdir() if p.suffix in (".py", ".cjs", ".html", ".md", ".sh")
    ]
    return {
        "local_python": sys.version,
        "pillow": PIL.__version__,
        "node": command("node", "--version"),
        "ffmpeg": command("ffmpeg", "-version"),
        "outer_base": command("git", "rev-parse", "HEAD"),
        "simulator": command(
            "git",
            "-C",
            "third_party/a3_dual_arm_sim",
            "rev-parse",
            "HEAD",
        ),
        "state": "Local research extension, including uncommitted code. See hashes for exact versions.",
        "source_sha256": {p.name: digest(p) for p in sorted(files)},
        "raw_stream_sha256": {p.name: digest(p / "stream.jsonl") for p in runs},
    }


def package():
    frozen()
    runs, _ = registry()
    data = json.loads((OUT / "analysis/comparison.json").read_text())
    assert set(runs.values()) == {LOGS / r["run"] for r in data["runs"]}
    (OUT / "films").mkdir(exist_ok=True)
    for p in runs.values():
        folder = OUT / "evidence" / p.name
        folder.mkdir(parents=True, exist_ok=True)
        for file in [p / "trace.jsonl", p / "errors.log", *p.glob("*.jpg")]:
            shutil.copyfile(file, folder / file.name)
        movie = OUT / "films" / (p.name + ".mp4")
        original = p / "edited-4x.mp4"
        if not movie.exists() or digest(original) != digest(movie):
            shutil.copyfile(original, movie)
    for file in SOURCES:
        if file == "ablation-results.md":
            report = (ROOT / file).read_text()
            (OUT / file).write_text(
                report.replace("../outputs/skydive-live/" + OUT.name + "/", "")
            )
        else:
            shutil.copyfile(ROOT / file, OUT / file)
    for key, _ in selection(False):
        for suffix in (".mp4", "-lift.png", "-result.png"):
            assert (OUT / "comparisons" / (key + suffix)).stat().st_size > 1000
    mapping = {key: [runs[k].name for k in group] for key, group in selection(False)}
    (OUT / "analysis/movies.json").write_text(json.dumps(mapping, indent=2) + "\n")
    (OUT / "versions.json").write_text(
        json.dumps(version_info(runs.values()), indent=2) + "\n"
    )
    (OUT / "index.html").write_text(page(data))
    (OUT / "README.md").write_text("""# Visual grasp recovery in A3 MuJoCo

Open index.html after extracting this folder. Select Presentation cut for a short example. Use the two sets of side-by-side recordings for comparisons. Each method name in a trial card plays its own episode. The step count opens the action trace. Read ablation-results.md for the protocol interpretation and talk outline.

## Verification

Run `python3 -B verify_ablation.py` here with Python 3.10 or later. This uses the standard library. It verifies the manifest, the local links, decision images, actions, first state hashes, task outcomes, assignments and rates. The decision JPEGs, recorded traces, edited films and analysis are included. Full raw camera streams stay in the original workspace alongside the gallery. Their SHA-256 hashes are in versions.json.

The 94 physical recordings contribute to two overlapping panels. Use analysis/assignments.csv to identify fresh and retained runs. analysis/movies.json lists each side-by-side film's run IDs in display order. The original 20 px rule reached its 14-command budget on 20120. Its last frame is the saved decision JPEG. The logs contain no result for that run.

All videos use the recorded MuJoCo cameras. Individual clips accelerate motion 4× with edited decision holds. Comparative movies align control steps and freeze completed panels. The briefing is edited. Desktop interaction and server latency are excluded from comparison playback time. See the timestamps in the logs for actual duration.
""")
    inventory = [
        f
        for f in OUT.rglob("*")
        if f.is_file()
        and not any(x.startswith(".") for x in f.relative_to(OUT).parts)
        and f.relative_to(OUT).parts[0] not in {"progress", "SHA256SUMS"}
    ]
    assert len([p for p in inventory if p.suffix == ".mp4"]) == 143
    (OUT / "SHA256SUMS").write_text(
        "".join(
            digest(f) + "  " + str(f.relative_to(OUT)) + "\n" for f in sorted(inventory)
        )
    )
    check(OUT)
    return [*inventory, OUT / "SHA256SUMS"]


def talk_files():
    """Ship every asset linked by the short report plus the first-lift stills."""
    report = OUT / "ablation-results.md"
    paths = {OUT / name for name in re.findall(r"\]\(([^()]+)\)", report.read_text())}
    paths.update(
        {
            report,
            OUT / "results.png",
            OUT / "analysis/rates.csv",
            OUT / "analysis/trials.csv",
            OUT / "comparisons/rules-20106-severe-lift.png",
            OUT / "comparisons/rules-20106-severe-result.png",
        }
    )
    assert all(p.is_file() and p.resolve().is_relative_to(OUT.resolve()) for p in paths)
    return paths


def archive(inventory, name):
    path = LOGS / name
    temp = path.with_suffix(".part.zip")
    with zipfile.ZipFile(temp, "w") as zipf:
        for f in sorted(inventory):
            mode = (
                zipfile.ZIP_STORED
                if f.suffix in (".mp4", ".jpg", ".png")
                else zipfile.ZIP_DEFLATED
            )
            zipf.write(f, f.relative_to(LOGS), compress_type=mode)
    with zipfile.ZipFile(temp) as zipf:
        assert zipf.testzip() is None
    temp.replace(path)
    print("ZIP", len(inventory), "files", path.stat().st_size, "bytes", digest(path))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    files = package()
    if args.zip:
        archive(talk_files(), "A3-Skydive-Talk.zip")
        archive(files, "A3-Skydive-Ablation.zip")
