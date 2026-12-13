#!/bin/bash
# Pack nvdet_cache into ~1 GB tar shards (cache_shards/) for the Hub backup.
cd ~/alosh/t2a && rm -rf cache_shards && mkdir cache_shards
find nvdet_cache -type f | sort > cache_shards/.list
split -n l/14 -d -a 2 cache_shards/.list cache_shards/.part
for p in cache_shards/.part*; do tar -cf cache_shards/nvdet_cache_${p##*.part}.tar -T $p; done
rm cache_shards/.list cache_shards/.part*; ls cache_shards | wc -l; echo SHARDS_DONE
