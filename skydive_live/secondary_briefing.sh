#!/bin/sh
# Concatenate the chosen recorded four-way movie and two independently recounted figures.
set -eu
out=${1:-outputs/skydive-live/secondary-20261217}
casefile=$(python3 -B - "$out" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
data=json.loads((root/'analysis/comparison.json').read_text())
assert len(data["cases"])==12
eligible={r["seed"] for r in data["trials"] if r["method"]=="skydive" and r["exposed"] and r["override"] and r.get("third_column") and len(r["attempts"])>3}
options=[c for c in data["cases"] if c["condition"]=="double" and c["exposed_match"] and c["seed"]in eligible]
matched={x["seed"] for x in data["pairs"] if x["unique_with_controls"]}
focus=max(options,key=lambda x:(x["seed"]in matched,x["verified_unique"],x["skydive_score"]==10,x["seed"]==20208))
(root/"focus.json").write_text(json.dumps(focus,indent=2)+"\n")
print(str(focus["seed"])+"-"+focus["profile"])
PY
)
node skydive_live/secondary_figures.cjs "$out"
ffmpeg -nostdin -v error -threads 2 -y -i "$out/comparisons/$casefile.mp4" \
  -loop 1 -framerate 16 -t 7 -i "$out/diagnosis.png" \
  -loop 1 -framerate 16 -t 10 -i "$out/results.png" \
  -filter_complex_threads 2 -filter_complex \
  '[0:v]setsar=1,setpts=PTS-STARTPTS[v0];
   [1:v]format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v1];
   [2:v]format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v2];
   [v0][v1][v2]concat=n=3:v=1:a=0[v]' \
  -map '[v]' -c:v libx264 -threads 2 -crf 16 -preset veryfast -pix_fmt yuv420p \
  -movflags +faststart "$out/briefing.part.mp4"
mv "$out/briefing.part.mp4" "$out/briefing.mp4"
ffprobe -v error -select_streams v:0 -show_entries stream=duration,nb_frames -of csv "$out/briefing.mp4"
