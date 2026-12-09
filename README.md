# MemScale: scale-out real-time change-point detection for climate simulation output

Code and result summaries for the paper *Scale-Out Real-Time Change-Point Detection for
Climate Simulation Output with MemScale*.

MemScale monitors running climate simulations with kernel CUSUM (KCUSUM) detectors on
full-resolution output. Each six-hourly E3SM snapshot (13 channels on a 180 by 360 grid,
842,400 values) is cut into regions; MPI ranks own the regions, keep their reference data,
climatology and detector statistics resident in memory (GPU memory on GPU nodes), and only
the incoming snapshots move (one `MPI_Alltoallv` per output instant, two `MPI_Allreduce`
calls to combine the results).

**No E3SM data are included.** The repository holds code, job scripts and small summary
files of our runs (timings, storage latencies, detection delays and false-alarm rates).
It contains no model fields and no arrays derived from them.

## Repository layout

| Path | Contents |
|---|---|
| `memscale_rt/` | The MemScale runtime: region layout, reference stores, KCUSUM on CPU (NumPy) or GPU (CuPy), MPI exchange (`mpi4py`), timing, checkpoint and recovery, self-tests, report. `spark_baseline.py` runs the same detectors as a Spark implementation of MemScale. Entry point: `python -m memscale_rt {selftest,stage,calibrate,run,spark,report}` |
| `detect_eval.py` | Detection replay on 2011-2020: fixed and rolling references, three false-alarm targets, KCUSUM (global and regional, on full values and on channel means), MCUSUM and OCD baselines, mean and balanced shifts |
| `characterize.py`, `inventory.py`, `common.py` | Reading the dataset, the seasonal and diurnal climatology (1970-1999) used to standardize every value, shared code |
| `storage_bench.py`, `node_probe.py` | Snapshot latency from memory, all-flash scratch and the NetCDF archive; KCUSUM update with its reference fetched from each tier; node memory bandwidth |
| `moisture_check.py` | Counts of the negative total-water values in the dataset |
| `inject_eval.py`, `stream_bench.py`, `workload_model.py`, `figures.py`, `enso_eval.py` | Earlier single-node experiments and dataset diagnostics (kept because some job scripts call them) |
| `make_synthetic.py` | Synthetic NetCDF files with the dataset's layout, for dry runs without the data |
| `paper_numbers.py` | Recomputes the paper's numbers from the collected results |
| `paper_figures.py` | Draws Figs. 2 to 5 of the paper from `results/` |
| `slurm/` | Job scripts and environment setup for NERSC Perlmutter (Slurm) |
| `results/` | Summary files of the runs reported in the paper (see below) |

## Requirements

- Python 3.11 with NumPy, SciPy, pandas, Matplotlib, netCDF4, cftime and psutil
  (`slurm/setup_env.sh` creates the conda environment `memscale-cpd`).
- Multi-node runs: `mpi4py` built against the system MPI; GPU runs: CuPy for CUDA 12
  (`slurm/setup_msrt.sh`).
- Spark baseline: Java 17 and PySpark 4.0.1 (`slurm/setup_spark.sh`).

## Checks that need neither the data nor a supercomputer

```bash
python -m memscale_rt selftest                  # synthetic data; about a minute on one core
python paper_figures.py --out figs              # Figs. 2-5 from the summary files in results/
python paper_numbers.py --run results --out pn  # the paper's numbers from the same files
```

The self-test checks that the incremental KCUSUM statistic equals a direct implementation
of the formula (T1); that one process, virtual partitions and, where `mpiexec` exists, three
MPI ranks raise identical alarms (T2); that injected regional shifts are found and localized
(T3); that failure plus resume reproduces the uninterrupted run (T4); and that the real-time
verdict separates a stable queue from a growing one (T5). `--quick` runs T1 and T4 only.
`paper_numbers.py` lists the results it cannot find (the ENSO table and the archive-split
benchmark are not in `results/`).

## Data

We use the EAMv3 AI-training dataset distributed by the E3SM project (51 years, 1970-2020,
six-hourly snapshots on a 180 by 360 Gaussian grid), documented at
<https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html>.
That page gives the disk copy at NERSC
(`/global/cfs/cdirs/m4492/gsharing/e3sm-v3-amip-180x360-gaussian`, the default `DATA` in
`slurm/env.sh`) and the long-term copy on HPSS. Readers set negative total water to zero
(set `EAMV3_CLIP_NONNEG=0` to keep raw values).

## Reproducing the paper on Perlmutter

```bash
bash slurm/setup_env.sh && bash slurm/setup_msrt.sh && bash slurm/setup_spark.sh
mkdir -p logs
sed -i 's/ACCOUNT_EDIT_ME/<your project>/' slurm/*.sh   # GPU jobs use <your project>_g
# edit DATA and RUN in slurm/env.sh if needed; submit every job from the repository root
```

| Paper result | Jobs (in order) | Output read by `paper_figures.py` / `paper_numbers.py` |
|---|---|---|
| Data properties, climatology | `00_inventory.sh`, `02_characterize_full.sh`, `28_moisture_check.sh` | `$RUN/inventory`, `$RUN/char_full/climatology.npz` (not distributed) |
| Fig. 2 (storage tiers), node bandwidth | `03_node_storage.sh` | `storage/storage.json`, `node.json` |
| Table III (false alarms), Table IV and Fig. 3 (detection delays) | `07_detect_gram.sh`, then `08_detect_eval.sh` and `09_detect_ocd.sh`, then `34_detect_dipole.sh` | `detect/false_alarm_summary*.csv`, `detect/detect_table*.csv` |
| Runtime preparation | `20_msrt_selftest.sh`, `21_msrt_stage.sh`, `22_msrt_calibrate.sh` | staged snapshots and calibration on `$SCRATCH` |
| Fig. 4 and Table V (capacity), GPU nodes | `sbatch -N n slurm/33_gpu_ranks.sh` for n = 1, 2, 4, 8, then `35_repeat_gpu.sh` | `msrt/cap_gpu18r_E{64,256}_N*/metrics.json` |
| Fig. 4 and Table V, CPU nodes | `sbatch -N n slurm/26_msrt_cpu_scaling.sh` for n = 1, 2, 4, then `36_repeat_cpu.sh` | `msrt/cap_cpu_E64_N*/metrics.json` |
| Fig. 4 and Table V, Spark | `sbatch -N n slurm/30_spark_cpu.sh` for n = 1, 2, 4, then `sbatch -N n slurm/37_repeat_spark.sh` | `msrt/spark_cpu_E64_N*/metrics.json` |
| Fig. 5 (time per stage) | the GPU runs above | `msrt/report/runs.csv` |
| Paced real-time checks | inside `26` and `33` | `msrt/paced_*/metrics.json`, `lag.csv` |
| Live detection run | `32_live_detect.sh` | `msrt/detect_gpu1_{noshift,pacific10,pacific05}/alarms.json` |

`bash slurm/collect_results.sh` builds `msrt/report/runs.csv`, runs `paper_numbers.py` and
packs the small result files (it excludes staged snapshots, arrays and the climatology).

## Definitions

- **Service time** *t*: wall time to process one output instant (one snapshot from each
  monitored simulation), averaged over 200 instants after 8 warm-up instants.
- **Capacity** *S\** = 86,400 / (1,460 *t*): the highest simulation speed, in simulated years
  per day (SYPD), at which every monitored simulation could run while detection keeps up
  (1,460 six-hourly snapshots per simulated year).
- **Real time** (paced runs): snapshots arrive every 86,400 / (1,460 *S*) seconds; a
  simulation is monitored in real time when the 99th percentile of its lag (completion minus
  arrival) stays below the output interval and does not grow.

## `results/`

Summary files from the runs reported in the paper, as written by the jobs:
`storage/` (Fig. 2), `node.json` (memory bandwidth), `detect/` (Tables III and IV, Fig. 3;
one row per detector, reference mode, false-alarm target, centre, changed area and shift),
`msrt/<run>/` (`config.json`, `metrics.json` with service times, stage times and capacity,
`lag.csv` per instant, `alarms.json`), and `msrt/report/runs.csv` (one row per run).
Scratch paths are written as `$SCRATCH` and node names are masked. Per-update statistic
traces, staged snapshots, reference pools and the climatology are not included.
