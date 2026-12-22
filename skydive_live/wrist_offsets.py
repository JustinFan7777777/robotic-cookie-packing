"""Post-hoc image measurement for column C, seed 20000. Never used for control."""

import argparse
import json
import statistics
from pathlib import Path

from PIL import Image


def edge_rows(file, contrast):
    with Image.open(file) as image:
        assert image.size == (256, 256)

        def edge(x):
            # The region behind this group is neutral gray or white on the C view.
            for y in range(90, 145):
                r, g, b = image.getpixel((x, y))
                if r - b >= contrast and g > b:
                    return y
            raise ValueError("No edge within the calibrated region")

        return [
            statistics.median(edge(i) for i in range(x - 2, x + 3))
            for x in (107, 117, 128, 138, 148)
        ]


def offsets(folder):
    for row in map(json.loads, (folder / "trace.jsonl").read_text().splitlines()):
        if row.get("gate") != "lift" or row["column"] != "C":
            continue
        file = folder / f"decision-{row['ticket']:02d}-wrist.jpg"
        values = {}
        for contrast in (50, 70, 90):
            edges = edge_rows(file, contrast)
            diff = edges[2] - statistics.median(edges[:2] + edges[3:])
            values[contrast] = {"rows": edges, "center_minus_neighbors_px": diff}
        yield {"run": folder.name, "step": row["step"], "edges_by_contrast": values}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    print(json.dumps([row for f in parser.parse_args().folders for row in offsets(f)], indent=2))
