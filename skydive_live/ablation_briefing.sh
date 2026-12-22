#!/bin/sh
# Build a silent presentation cut from the matched 20106 comparison and the figures.
set -eu
out=${1:-outputs/skydive-live/ablation-20261217}
node skydive_live/ablation_slides.cjs "$out"
ffmpeg -nostdin -v error -threads 2 -y -i "$out/comparisons/rules-20106-severe.mp4" \
  -loop 1 -framerate 16 -t 7 -i "$out/mechanism.png" \
  -loop 1 -framerate 16 -t 10 -i "$out/results.png" \
  -loop 1 -framerate 16 -t 9 -i "$out/historical.png" \
  -filter_complex_threads 2 -filter_complex \
  '[0:v]setsar=1,setpts=PTS-STARTPTS[v0];
   [1:v]scale=1600:900:flags=lanczos,format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v1];
   [2:v]scale=1600:900:flags=lanczos,format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v2];
   [3:v]scale=1600:900:flags=lanczos,format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v3];
   [v0][v1][v2][v3]concat=n=4:v=1:a=0[v]' \
  -map '[v]' -c:v libx264 -threads 2 -crf 15 -preset veryfast -pix_fmt yuv420p \
  -movflags +faststart "$out/briefing.part.mp4"
mv "$out/briefing.part.mp4" "$out/briefing.mp4"
ffprobe -v error -select_streams v:0 -show_entries stream=duration,nb_frames -of csv "$out/briefing.mp4"
