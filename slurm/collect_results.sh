#!/bin/bash
# Pack the small result files (no multi-GB arrays, no E3SM fields) into one archive.
source slurm/env.sh 2>/dev/null || true
cd "$RUN"
[ -d msrt ] && (cd "$BUNDLE" && python -m memscale_rt report --runs "$RUN/msrt" --out "$RUN/msrt/report") || true
(cd "$BUNDLE" && python paper_numbers.py --run "$RUN" --out "$RUN/paper_numbers" > /dev/null) || true
tar czf "$HOME/eamv3_cpd_results_$(date +%Y%m%d_%H%M).tgz" \
  --exclude='*.f32' --exclude='means_w.f64' --exclude='*.f64' --exclude='pool_stats.npz' --exclude='stream_meta.npz' --exclude='series.npz' --exclude='eofs.npz' --exclude='climatology.npz' \
  --exclude='pass2_accumulators.npz' --exclude='ckpt' --exclude='msrt_stage' --exclude='*_frames.npz' --exclude='index.json' \
  inventory char_debug char_full node.json storage storage_split workload stream_sweep inject msrt moisture detect paper_numbers 2>/dev/null
ls -lh "$HOME"/eamv3_cpd_results_*.tgz
