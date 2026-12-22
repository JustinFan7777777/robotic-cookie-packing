"""Build a portable study gallery and a small talk bundle from audited runs."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile

import PIL
from render_secondary import DISPLAY
from score_secondary import registry
from secondary import CASES, LOGS, NAMES, OUT, ROOT, freeze
from verify_secondary import sha, verify_pack

LABELS = {
    "single": "No new disturbance",
    "lean": "Tilt and shift",
    "reverse": "Reverse tilt",
    "slide": "Sideways slip",
    "shift": "Off-center shift",
    "edge": "Outer tilt",
    "offset": "Offset tilt",
}


def table(headers, values):
    rows = []
    for name, cells in values:
        rows.append(
            '<tr class="'
            + name
            + '">'
            + "".join("<td>" + str(x) + "</td>" for x in cells)
            + "</tr>"
        )
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + x + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def movie(path, title, caption=None):
    return f'<a href="{path}" title="{title}" data-play>{caption or title}</a>'


def card(c, items):
    s, p = c["seed"], c["profile"]
    key = f"{s}-{p}"
    title = f"{s} · {LABELS[p]}"
    clip = f"comparisons/{key}.mp4"
    image = f"comparisons/{key}-replacement.png"
    if not (OUT / image).is_file():
        image = f"comparisons/{key}-result.png"
    tag = (
        "Unique recovery"
        if c["verified_unique"]
        else "Matched third lift"
        if c["third_match"]
        else "Different histories"
    )
    body = f'<article><div class="cardhead"><strong>{title}</strong><span class="tag">{tag}</span></div>'
    body += movie(
        clip,
        title,
        f'<img class="thumb" loading="lazy" src="{image}" alt="Play four synchronized episodes for {title}">',
    )
    rows = []
    for m in DISPLAY:
        r = items[s, p, m]
        run = r["run"]
        name = movie(f"films/{run}.mp4", title + " · " + NAMES[m], NAMES[m])
        step = (
            f'<a href="evidence/{run}/trace.jsonl" title="Open trace">{r["steps"]}</a>'
        )
        score = (
            "Stop"
            if r["score"] is None
            else f"{r['score']}/10" + ("*" if r["outside_ids"] else "")
        )
        if not r["success"]:
            score = f'<span class="miss">{score}</span>'
        rows.append(
            (
                "live" if m == "skydive" else "script",
                [name, (r["third_choice"] or "—").title(), score, r["returns"], step],
            )
        )
    body += table(["Method", "Lift 3", "Score", "Returns", "Steps ↗"], rows)
    body += f'<div class="tools">{movie(clip, title, "Compare")}<a href="{image}">Inspection</a><a href="comparisons/{key}-result.png">Final frame</a></div></article>'
    return body


def gallery(data, focus):
    index = {(x["seed"], x["profile"], x["method"]): x for x in data["trials"]}
    summaries = {(x["condition"], x["method"]): x for x in data["rates"]}
    cases = {(c["seed"], c["profile"]): c for c in data["cases"]}
    rows = []
    for m in DISPLAY:
        control, d = summaries["single", m], summaries["double", m]
        rows.append(
            (
                "live" if m == "skydive" else "script",
                [
                    NAMES[m],
                    f"{control['success']}/6",
                    f"{d['success']}/6",
                    f"{d['contained']}/6",
                    f"{d['third_returns']}/6",
                    f"{d['mean_steps']:.1f}",
                ],
            )
        )
    heading = table(
        [
            "Method",
            "Control",
            "Second fault",
            "With containment",
            "Return on lift 3",
            "Mean steps",
        ],
        rows,
    )
    cards = {k: [] for k in ("SINGLE", "DOUBLE")}
    seeds = [focus, *[s for s in CASES if s != focus]]
    for s in seeds:
        cards["SINGLE"].append(card(cases[s, "single"], index))
        cards["DOUBLE"].append(card(cases[s, CASES[s][1]], index))
    count = sum(x["verified_unique"] for x in data["cases"])
    tag = CASES[focus][1]
    links = movie("briefing.mp4", "Presentation cut")
    for p in [tag, "single"]:
        links += movie(f"comparisons/{focus}-{p}.mp4", f"{focus} · {LABELS[p]}")
    d = summaries["double", "skydive"]
    headline = f"Skydive completed {d['success']}/6 trials with a scheduled second fault. It alone recovered {count} of the {sum(c['exposed_match'] for c in cases.values())} matched cases."
    template = (ROOT / "secondary-gallery.html").read_text()
    parts = {
        "POSTER": f"comparisons/{focus}-{tag}-replacement.png",
        "FEATURED": links,
        "RATES": heading,
        "HEADLINE": headline,
        **{k: "".join(v) for k, v in cards.items()},
    }
    for key, value in parts.items():
        assert template.count("@@" + key + "@@") == 1
        template = template.replace("@@" + key + "@@", value)
    assert "@@" not in template
    return template


def metadata(paths):
    def cmd(*args):
        return subprocess.check_output(args, cwd=ROOT.parent, text=True).splitlines()[0]

    files = [
        p for p in ROOT.iterdir() if p.suffix in {".py", ".html", ".cjs", ".md", ".sh"}
    ]
    return {
        "workspace_base": cmd("git", "rev-parse", "HEAD"),
        "local_state": "Source hashes describe the current working files.",
        "simulation": cmd(
            "git",
            "-C",
            "third_party/a3_dual_arm_sim",
            "rev-parse",
            "HEAD",
        ),
        "python": sys.version,
        "pillow": PIL.__version__,
        "node": cmd("node", "--version"),
        "ffmpeg": cmd("ffmpeg", "-version"),
        "source_sha256": {p.name: sha(p) for p in sorted(files)},
        "streams": {p.name: sha(p / "stream.jsonl") for p in paths},
    }


def package():
    freeze()
    paths, skipped = registry()
    data = json.loads((OUT / "analysis/comparison.json").read_text())
    assert {r["run"] for r in data["trials"]} == {p.name for p in paths.values()}
    assert skipped == data["excluded"]
    focus = json.loads((OUT / "focus.json").read_text())["seed"]
    (OUT / "films").mkdir(exist_ok=True)
    for p in paths.values():
        folder = OUT / "evidence" / p.name
        folder.mkdir(parents=True, exist_ok=True)
        for f in [p / "trace.jsonl", p / "errors.log", *p.glob("*.jpg")]:
            shutil.copyfile(f, folder / f.name)
        clip = p / "edited-4x.mp4"
        dest = OUT / "films" / (p.name + ".mp4")
        if not dest.exists() or sha(clip) != sha(dest):
            shutil.copyfile(clip, dest)
    for name in ("secondary-protocol.md", "verify.py", "verify_secondary.py"):
        shutil.copyfile(ROOT / name, OUT / name)
    report = (
        (ROOT / "secondary-results.md")
        .read_text()
        .replace("../outputs/skydive-live/" + OUT.name + "/", "")
    )
    (OUT / "secondary-results.md").write_text(report)
    (OUT / "versions.json").write_text(
        json.dumps(metadata(paths.values()), indent=2) + "\n"
    )
    (OUT / "index.html").write_text(gallery(data, focus))
    (OUT / "README.md").write_text("""# A3 replacement grasp study

Extract the complete archive before opening index.html. Choose a thumbnail for the four-way replay or a method name to see its individual recording. Select the step count to see the original trace. The presentation cut is silent. Read secondary-results.md for interpretation and speaker notes.

Run `python3 -B verify_secondary.py` from this folder with Python 3.10 or newer. The check uses the standard library and recomputes the counts from the packaged traces. The gallery includes all decision pictures and final images, plus individual clips and synchronized comparisons. Original camera streams are retained in the workspace. Their digests are in versions.json. The exact trial schedule and disturbance definitions are in secondary-protocol.md. The local simulator adapter is included as a reference and requires the original course environment.

The fixed policy and one-look policy always run in different episodes. Identical actions can make the recordings look alike. Each comparison has a companion JSON file listing its individual run IDs and cue times. Video timing compresses waits. The step counts refer to physical controller updates.
""")
    files = [
        f
        for f in OUT.rglob("*")
        if f.is_file()
        and not any(x.startswith(".") for x in f.relative_to(OUT).parts)
        and f.relative_to(OUT).parts[0] not in {"progress", "SHA256SUMS"}
    ]
    assert len([f for f in files if f.suffix == ".mp4"]) == 61
    (OUT / "SHA256SUMS").write_text(
        "".join(sha(f) + "  " + str(f.relative_to(OUT)) + "\n" for f in sorted(files))
    )
    verify_pack(OUT)
    talk = {OUT / n for n in re.findall(r"\]\(([^()]+)\)", report)}
    talk.update(
        OUT / n
        for n in [
            "secondary-results.md",
            "secondary-protocol.md",
            "briefing.mp4",
            "results.png",
            "diagnosis.png",
            "cases.png",
            "analysis/rates.csv",
            "analysis/cases.csv",
            "analysis/pairs.csv",
            "analysis/trials.csv",
            "focus.json",
        ]
    )
    for p in ("single", CASES[focus][1]):
        for suffix in (".mp4", "-replacement.png", "-result.png", ".json"):
            talk.add(OUT / "comparisons" / (str(focus) + "-" + p + suffix))
    assert all(f.is_file() and f.resolve().is_relative_to(OUT.resolve()) for f in talk)
    return [*files, OUT / "SHA256SUMS"], talk


def archive(files, label):
    z = LOGS / ("A3-Secondary-" + label + ".zip")
    tmp = z.with_suffix(".part.zip")
    with zipfile.ZipFile(tmp, "w") as writer:
        for p in sorted(files):
            mode = (
                zipfile.ZIP_STORED
                if p.suffix in {".jpg", ".png", ".mp4"}
                else zipfile.ZIP_DEFLATED
            )
            writer.write(p, p.relative_to(LOGS), compress_type=mode)
    with zipfile.ZipFile(tmp) as reader:
        assert reader.testzip() is None
    tmp.replace(z)
    print(z.name, len(files), z.stat().st_size, sha(z))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    files, talk = package()
    if args.zip:
        archive(talk, "Talk")
        archive(files, "Full")
