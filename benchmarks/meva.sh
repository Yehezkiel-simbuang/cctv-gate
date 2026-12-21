#!/usr/bin/env bash
# Download the MEVA clips (CC BY 4.0), join them without re-encoding, and run the benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/09
dir=data/meva
mkdir -p "$dir"

# usage: join <camera> <split> <clip> <clip>
join() {
  local out="$dir/$1-$2.mkv" list="$dir/$1-$2.txt" clip
  [ -s "$out" ] && return
  : > "$list"
  for clip in "$3" "$4"; do
    clip="2018-03-07.$clip.school.$1.r13.avi"
    if [ ! -s "$dir/$clip" ]; then
      curl -f --retry 3 -o "$dir/$clip.part" "$base/$clip"
      mv "$dir/$clip.part" "$dir/$clip"
    fi
    echo "file '$clip'" >> "$list"
  done
  ffmpeg -v error -y -fflags +genpts -f concat -safe 0 -i "$list" -c copy -an "$out"
}

join G420 tune 09-15-00.09-20-00 09-20-00.09-25-00
join G420 test 09-25-00.09-30-00 09-30-00.09-35-00
for camera in G421 G423; do
  join $camera tune 09-15-01.09-20-01 09-20-01.09-25-01
  join $camera test 09-25-01.09-30-01 09-30-01.09-35-01
done

python -m cctvgate label benchmarks/meva.json --cache out/meva
python -m cctvgate bench benchmarks/meva.json --cache out/meva
