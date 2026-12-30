# Quantum–Classical Berth Allocation via Hierarchical Lagrangian Relaxation

## Reconstructed computational supplement

This package implements the block bounds and projected sampling experiments described in Section VI. The code and outputs were reconstructed from the manuscript and an earlier block-dual reference implementation. The original execution logs and held-out sampling stream were unavailable. All numerical outputs here come from new calculations. The reference columns in comparison.csv were transcribed from the manuscript solely for verification.

**Scope.** The controlled block values (Tables V and VI), the lower bounds in Table VII, the Busan scheduling means (Table IX), the selected angles, and the deterministic scheduling means in Table X agree to the reported precision. The stochastic scheduling values in Tables X and XI differ. This archive documents a separate run and cannot establish the exact historical draws.

## Running the experiments

Tested with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on Linux. Only a CPU is needed. From the extracted directory, in a fresh virtual environment, run

    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python blocks.py
    python recovery.py
    python verify.py

The export command sets thread counts in a POSIX shell. On Windows set the corresponding environment variables before launching Python. The scripts write into results/ beside the source files and replace the files they generate. To check the included outputs alone, run verify.py. The checker raises an error for invalid schedules or internally inconsistent results. It records differences from the manuscript in comparison.csv without treating a new random draw as a program error. Timings depend on hardware, software and thread settings.

## Methods and conventions

- blocks.py generates Table II and synthetic inputs, forms partitions, enumerates endpoint strings, separates violated linear-program constraints with up to 16 cuts per iteration, and solves both fractional occupancy LPs using HiGHS. Pair ownership follows the smaller original vessel index. The solver stops when the upper estimate differs from the evaluated minimum by less than 1e-7 per block. The b=4 column uses all three vessels for N=3.
- Instances B, R, C and W denote baseline Busan, reduced quay, clustered and weighted clustered. Test seeds 100 through 131 and training seeds 0 through 7 use NumPy default_rng. Arrays are drawn in arrival, duration, length and weight order. All vessel and position indices in these files start at zero. Add one to a berth coordinate to obtain the manuscript's v. Service and occupancy intervals exclude their right endpoints.
- recovery.py runs Algorithm 2. Within each group, vessels are sorted by original index. Conflict groups retain their construction order. Bit strings are lexicographic in interleaved time and side bits. Each stored code is 2t+r. The first minimum breaks ties. The mixer applies an X rotation to each bit after the projected phase. The statevector has 4^b amplitudes. The two angles in training.json are beta/pi and gamma/pi, in that order. Training uses the 54 angle pairs for each width, reusing the index angles on conflict groups.
- Busan uses default_rng(seed).random(10) for each seed 0 through 29. The manuscript does not identify the held-out inverse-sampling stream. This reconstruction uses default_rng([instance_seed, 2026]).random((12,2)) independently of instance generation. The same entries are shared across generators and partitions. The full block uses the first column. This choice is specific to the reconstruction. The bootstrap seed alone does not determine these draws.
- For each trial, try arrival and subsequent completion events and the first feasible edge in the requested scan direction. Test the initial ordering and every single swap. Retain the first lowest-cost trial. The arrival control is shared across partitions. The 32 tests thus give 32 × (1 + 3 × (1 + 4 × 12)) = 4,736 final schedules. Four Busan scenarios give 368 more.
- The bootstrap uses 10,000 paired resamples of instance means. Draw 16 even and 16 odd test seeds with replacement in separate arrays using default_rng(2026). Percentiles are pointwise. A negative difference favors the first method. Times in milliseconds include setup plus mean draw and repair time, excluding training, generation of shared random variates, LP solves and file operations.
- verify.py uses a separate hour-by-metre occupancy grid to verify every final schedule, recomputes objectives, checks that repair does not worsen cost, and checks replicate means and paired intervals. No historical MILP incumbents, Algorithm 1 trials or six-qubit angle searches were reconstructed (Tables III, IV and VIII). Table VII's feasible incumbent column and historical CPU times are outside the comparison. No hardware experiment is implied.

## Output files in results/

| File | Contents |
|---|---|
| instances.json | Busan scenarios and synthetic training and test inputs |
| controlled.json | Rows keyed by N-length, ordered b=1, b=2, b=4, primal optimum |
| bounds.json | Partitions, processing costs, LP results and individual times |
| training.json | Grid, mean costs, selected angles and training times keyed by block size |
| schedules.json.gz | Gzip-compressed JSON by case and method, with groups, normalized energies, total variation distances, timings and draws. Each draw includes codes, costs, swap positions and final (start, berth) pairs in vessel order. |
| means.json | Per-instance initial and repaired means |
| scheduling.csv | Held-out aggregate means, median times and counts against arrival order |
| paired.json | Paired means and lower and upper 95% percentile limits |
| comparison.csv | Manuscript and computed values by table, with rounding checks |

## Interpretation of the new run

On the held-out instances the optimized full block gives 172.25 weighted vessel-hours after repair versus 173.3125 for arrival order. The paired mean is −1.0625 with a 95% interval of [−2.75, 0.51]. The comparison remains inconclusive. With prescribed angles the mean is 174.9193. The optimized-minus-prescribed difference is −2.6693 with interval [−4.34, −0.99]. The pattern is consistent with the manuscript, although the numerical estimates differ. The optimized full block wins, ties and loses against arrival order on 17, 2 and 13 instances and against prescribed angles on 24, 0 and 8 instances, respectively.
