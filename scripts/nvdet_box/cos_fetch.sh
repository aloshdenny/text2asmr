#!/bin/bash
set -u
W=~/alosh/t2a; OUT=$W/nv/coswara/audio; mkdir -p $OUT $W/cos_dl/done
curl -sfL "https://api.github.com/repos/iiscleap/Coswara-Data/git/trees/master?recursive=1" > $W/cos_dl/tree.json
python3 -c "
import json;t=json.load(open('$W/cos_dl/tree.json'))
for x in sorted(x['path'] for x in t['tree'] if 'tar.gz' in x['path']): print(x)" > $W/cos_dl/parts.txt
echo "parts: $(wc -l < $W/cos_dl/parts.txt)"
for d in $(cut -d/ -f1 $W/cos_dl/parts.txt | sort -u); do
  [ -f $W/cos_dl/done/$d ] && continue
  ( for p in $(grep "^$d/" $W/cos_dl/parts.txt); do curl -sfL --retry 8 --retry-delay 5 "https://raw.githubusercontent.com/iiscleap/Coswara-Data/master/$p" || exit 9; done ) \
    | tar -xzf - -C $OUT --wildcards "*/breathing-deep.wav" "*/breathing-shallow.wav" "*/cough-heavy.wav" "*/cough-shallow.wav"
  touch $W/cos_dl/done/$d; echo "$(date +%T) done $d $(find $OUT/$d -name '*.wav' | wc -l)"
done
echo COS_DONE
