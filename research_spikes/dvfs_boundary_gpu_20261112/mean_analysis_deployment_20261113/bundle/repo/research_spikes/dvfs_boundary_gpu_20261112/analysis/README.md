# Statistics preparation only

`paired_stats.py` computes effects from an already paired five-block table. It is **not** a formal analyser: it does
not check binary/source/plan/profile identities, exit codes, numerical verification or clocks. Every result is
therefore labelled `STATISTICS_ONLY_NOT_FORMAL`, even when the supplied times satisfy a strict deadline.

Each row has `time_ms` and `energy_j` for a physical plan, already averaged within a counter window if needed.
Five blocks, rather than inner replays, are the paired units. Exactly matching plan sets are required in every block.
Time feasibility uses the unrounded ratio of medians; paired block pass counts are reported separately.

For a dynamic/static pair fixed before timing, positive `energy_difference_pct` means the dynamic plan consumes less
energy. The estimate is `100*(1-median(E_dynamic)/median(E_static))`. Its pointwise interval enumerates all 3125 paired
size-five bootstrap resamples, using linear percentile interpolation. Late blocks are not filtered. Raw signed effects
remain visible if either plan is late, but `feasible_energy_difference_pct` is null in that case.

The measured static-pool minimum is a separate descriptive comparator. Every timed static control meeting the same
strict deadline is eligible, including a `mu=0` choice that misses a separate `mu=.02` prediction-margin threshold.
No confidence interval is assigned after picking that observed winner as though its identity had been fixed beforehand.
The wrapper that will read the real campaign must establish completeness of the static set from the frozen manifest.

There is no expected/measured energy-improvement cutoff and no MAPE-based detection threshold. Small positive, zero,
negative and inconclusive effects are all retained. Multiple fixed contrasts use pointwise, unadjusted intervals;
this helper does not provide familywise inference or a universal phase-length boundary.

Run the targeted CPU tests:

```sh
python3 -B -m unittest discover -s research_spikes/dvfs_boundary_gpu_20261112/analysis -p 'test_*.py'
```

The tests include a cheap strictly feasible static control that would be improperly removed by a safety-margin filter,
ratio-of-medians versus paired-pass disagreement, and missing/invalid evidence. Their synthetic data are not GPU results.
