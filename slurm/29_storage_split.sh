#!/bin/bash
#SBATCH -J storage_split
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x_%j.out
# Splits the archive cost of a KCUSUM update (0.67 s from the NetCDF files on CFS) into its
# file-system part and its format part.  The same twelve monthly NetCDF files (2011) are read
# 1) where they live, on CFS (disk-based), and 2) from a copy on all-flash scratch, with the
# same reader and the same random access pattern.
#   CFS NetCDF  vs  scratch NetCDF   -> cost of the file system
#   scratch NetCDF vs scratch flat file (job 03: 4.8 ms per update) -> cost of the format
# The copy is written with O_DIRECT and dropped from the page cache, so the scratch reads are
# first touches of the device, as in job 03.  About 19 GB on $SCRATCH (deleted at the end).
# An eighth of a CPU node in the shared QOS: at most 0.09 node-hours.
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
OUT="$RUN/storage_split"
COPY="$SCRATCH/memscale_nc_copy"
mkdir -p "$OUT/cfs" "$OUT/scratch" "$COPY"
lfs setstripe -c 4 "$COPY" 2>/dev/null || true

# Subset index for 2011 on CFS, and the same files with their paths moved to the scratch copy
python - "$RUN/inventory/index.json" "$OUT" "$COPY" <<'PY'
import json, os, sys
src, out, copy = sys.argv[1:4]
idx = json.load(open(src))
keep, seen = [], set()
for f in idx["files"]:
    b = os.path.basename(f["path"])
    if f.get("first", "").startswith("2011-") and "T_1" in f.get("vars", []) and b not in seen:
        keep.append(f); seen.add(b)
if len(keep) != 12:
    print(f"WARNING: expected 12 monthly files for 2011, found {len(keep)}; continuing")
assert keep, "no 2011 files with the frame variables in the index"
cfs = dict(idx, files=keep, nfiles=len(keep))
json.dump(cfs, open(os.path.join(out, "index_cfs_2011.json"), "w"))
scr = dict(cfs, files=[dict(f, path=os.path.join(copy, os.path.basename(f["path"]))) for f in keep])
json.dump(scr, open(os.path.join(out, "index_scratch_2011.json"), "w"))
open(os.path.join(out, "files.txt"), "w").write("\n".join(f["path"] for f in keep) + "\n")
print("files:", len(keep), "GB:", round(sum(f["size_bytes"] for f in keep) / 1e9, 1))
PY

BENCH="--tiers netcdf --threads 1 4 16 --patterns rand --reads 4000 --kcusum-steps 1000"
# 1) CFS first, while the files are cold on this node
python storage_bench.py $BENCH --index "$OUT/index_cfs_2011.json" --out "$OUT/cfs"
# 2) copy to scratch with direct I/O, then drop the copies from the page cache
while read -r f; do
  dd if="$f" of="$COPY/$(basename "$f")" bs=16M oflag=direct status=none
done < "$OUT/files.txt"
python - "$COPY" <<'PY'
import os, sys
for n in sorted(os.listdir(sys.argv[1])):
    fd = os.open(os.path.join(sys.argv[1], n), os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
PY
python storage_bench.py $BENCH --index "$OUT/index_scratch_2011.json" --out "$OUT/scratch"
rm -rf "$COPY"

python - "$OUT" <<'PY'
import json, os, sys
o = sys.argv[1]
for t in ("cfs", "scratch"):
    s = json.load(open(os.path.join(o, t, "storage.json")))["kcusum"]["netcdf"]
    print(f"NetCDF on {t:8s}: update p50 {s['step_latency']['p50_us']/1e3:8.1f} ms, "
          f"fetch p50 {s['fetch_latency']['p50_us']/1e3:8.1f} ms")
print("compare: flat file on scratch (job 03) 4.8 ms per update; memory 1.7 ms")
PY
