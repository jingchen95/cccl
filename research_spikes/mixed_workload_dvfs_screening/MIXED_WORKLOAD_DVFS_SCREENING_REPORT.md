# Mixed-workload DVFS heterogeneity screening

Date: 2026-09-04  
Status: **COMPLETE**  
Authoritative sweep: Slurm job `257108`, Uranus, 4×L40S, `--exclusive`  
Clock diagnostic: Slurm job `257115`, Uranus, 4×L40S, `--exclusive`  
Recommendation: **USE DLRM**

## Result

All three candidate families show substantially stronger operator-level DVFS
heterogeneity than the earlier Cholesky/LU/QR task sets. DLRM is the strongest
and cleanest next full-DAG candidate: its embedding gather saturates by
720 MHz, while its dense GEMM continues to benefit from higher requested
settings and has a 9.18× low-to-high speedup. The two DLRM operators differ by
4.87× in frequency sensitivity, versus the roughly 11–12× and closely grouped
speedups observed within Cholesky/LU/QR.

| Family | Classification | Operator speedup range | Speedup contrast | Energy-optimum span | EDP-optimum span |
|---|---|---:|---:|---:|---:|
| GNN | **STRONG HETEROGENEITY** | 2.10–9.22× | 4.40× | 720–1500 MHz | 720–2520 MHz |
| DLRM | **STRONG HETEROGENEITY** | 1.88–9.18× | **4.87×** | 720–1755 MHz | 720–2265 MHz |
| Transformer | **STRONG HETEROGENEITY** | 3.34–8.97× | 2.68× | 975–2010 MHz | 975–2010 MHz |

For this screening, **strong** means the fastest-scaling operator's 210→2520
speedup is at least 2× the slowest-scaling operator's speedup. **Moderate**
means a ratio of at least 1.35× or an energy-optimum separation of at least two
supported 255-MHz steps. These are screening thresholds rather than a fitted
performance model. Every family clears the stronger speedup-ratio criterion.

The high-frequency GEMM rows need one qualification: “frequency” there is the
requested locked-clock control setting, not always the achieved physical
clock. A follow-up diagnostic proved that the difference is caused by the
L40S 350 W software power cap. This does not invalidate the heterogeneity
classification, but it limits the precision with which a high-load physical
clock optimum can be named. Details are below.

## Existing-code audit and selected operators

The current checkout was searched across `cudax/`, `examples/`, `benchmarks/`,
and `test/` for SpMM, embedding/gather, softmax, layernorm, and attention
implementations. CUDASTF graph-algorithm examples exist, but none provides a
suitable GNN SpMM+MLP, DLRM embedding+MLP, or Transformer-block benchmark.
No complete application was therefore ported.

The fallback consists only of standalone, real operator microbenchmarks:

| Family | Operator | Implementation | Configuration |
|---|---|---|---|
| GNN | sparse aggregation | `cusparseSpMM`, FP32 CSR×dense | 262144 rows, 32 nnz/row, 128 features |
| GNN | dense MLP | `cublasSgemm`, FP32 | 262144×512×512 |
| DLRM | embedding gather | CUDA gather kernel, FP32 | 1M-row table, 1M lookups, width 128 |
| DLRM | dense MLP | `cublasSgemm`, FP32 | 65536×1024×512 |
| Transformer | dense projection | `cublasSgemm`, FP32 | 8192×4096×4096 |
| Transformer | softmax | CUDA row-reduction kernel, FP32 | 65536 rows × 1024 columns |
| Transformer | layernorm | CUDA row-reduction kernel, FP32 | 65536 rows × 1024 columns |
| Transformer | attention QK | `cublasSgemmStridedBatched`, FP32 | 64 heads, sequence 1024, head dimension 64 |

The source audit is retained in `results/source_audit.txt`.

## Measurement protocol

Job `257108` requested `--nodelist=uranus`, four L40S GPUs, and
`#SBATCH --exclusive`. Its retained allocation shows:

- `SLURM_JOB_GPUS=0,1,2,3`;
- `AllocTRES=cpu=128,gres/gpu=4`;
- `OverSubscribe=NO`; and
- no GPU process before or after the sweep.

The 80 operator/frequency points cover 210, 465, 720, 975, 1230, 1500, 1755,
2010, 2265, and 2520 MHz. Each point used five warm-ups, 25 CUDA-event latency
samples, and five NVML total-energy batches adaptively sized to about 500 ms.
CUDA devices were mapped to NVML by PCI bus ID. Output samples were checked
for finite values, and locked clocks were reset on normal and error paths.

The earlier direct-SSH runs are retained only under `results/nonexclusive_*`
and are not used in the tables, classifications, or recommendation.

## Per-operator results

| Operator | Min-energy requested setting | Min-EDP requested setting | 210→2520 speedup | Latency at 210 / 2520 MHz (ms) |
|---|---:|---:|---:|---:|
| GNN SpMM | 720 | 720 | 2.10× | 7.319 / 3.493 |
| GNN GEMM | 1500 | 2520 | 9.22× | 25.610 / 2.777 |
| DLRM embedding | 720 | 720 | 1.88× | 3.021 / 1.603 |
| DLRM GEMM | 1755 | 2265 | 9.18× | 12.965 / 1.412 |
| Transformer GEMM | 2010 | 2010 | 8.97× | 52.392 / 5.843 |
| Transformer softmax | 975 | 975 | 3.41× | 2.775 / 0.814 |
| Transformer layernorm | 975 | 1230 | 3.34× | 2.718 / 0.813 |
| Transformer QK | 975 | 1230 | 4.76× | 2.219 / 0.466 |

The values above describe the measured response to each requested control
setting. All eight complete ten-point curves—including dispersion, requested
and observed clocks, GPU UUID/PCI identity, batch size, and measurement
method—are in the per-operator `*_frequency.csv` files. Normalized plots are
`gnn_dvfs_curves.svg`, `dlrm_dvfs_curves.svg`, and
`transformer_dvfs_curves.svg`.

### GNN

SpMM gains almost nothing beyond 720 MHz: latency is 3.545 ms at 720 and
3.493 ms at requested 2520, a further improvement of only 1.5%. Its minimum
energy and EDP both occur at 720 MHz. GEMM, by contrast, improves from
25.610 ms at 210 to 2.777 ms at the 2520 setting. Its minimum-energy setting
is around the power-cap onset (1500 in the main sweep), while its requested
high setting minimizes EDP. The exact energy ordering between 1500 and 1755
varied in the diagnostic, so the family contrast is strong but the exact GEMM
energy optimum should be remeasured in a full application context.

### DLRM

Embedding latency saturates earliest: 1.607 ms at 720 versus 1.603 ms at
2520, while energy rises from 320.0 to 424.6 mJ. Both energy and EDP therefore
select 720 MHz. DLRM GEMM improves from 12.965 to 1.412 ms and consistently
selects requested 1755 MHz for energy in both the main and diagnostic runs.
This gives the largest within-family speedup contrast and a stable,
application-relevant low-versus-higher-frequency decision.

### Transformer

Softmax and layernorm saturate near 975 MHz; QK saturates near 1230 MHz.
Transformer GEMM remains strongly frequency-sensitive until it reaches the
power ceiling. This is also strong heterogeneity, but a full Transformer block
would introduce more operator types and dataflow than needed for the next
proof-of-concept.

## Why the observed high clocks were below the request

Job `257115` repeated the affected high-load points under another exclusive
four-GPU allocation while sampling every 100 ms:

- graphics and SM clocks;
- instantaneous and one-second-average board power;
- requested and enforced power limits;
- temperature and P-state; and
- software-power, software/hardware-thermal, and hardware-power-brake event
  reasons.

The diagnosis is unambiguous:

| Operator | Last fully sustained request | First power-capped request | Example requested setting | Steady clock median | Power-cap-active samples | Maximum temperature |
|---|---:|---:|---:|---:|---:|---:|
| GNN GEMM | 1500 | 1755 | 2520 | 1538 MHz | 32/32 | 51°C |
| DLRM GEMM | 1500 | 1755 | 2520 | 1635 MHz | 32/32 | 54°C |
| Transformer GEMM | 1755 | 2010 | 2520 | 1815 MHz | 28/28 | 47°C |
| Transformer QK | 2010 | 2265 | 2520 | 2235 MHz | 23/24 | 43°C |

At the last sustained settings, the requested clock is held exactly and no
power-cap reason is active. Above the threshold, `sw_power_cap=Active` in
86–100% of steady-load samples; instantaneous power medians are approximately
350–360 W against an enforced 350 W limit. Across all 17 diagnostic points:

- software thermal slowdown samples: zero;
- hardware thermal slowdown samples: zero;
- hardware power-brake samples: zero; and
- maximum observed temperature: 54°C.

Therefore this is neither thermal throttling nor a failure of
`nvmlDeviceSetGpuLockedClocks`. The lock sets an upper requested operating
point, but the GPU's device-global 350 W constraint has higher authority and
reduces the achieved clock under these GEMMs.

The diagnostic data are in `clock_diagnostic_summary.csv` and
`results/clock_diagnostic_257115/`. The latter includes every raw telemetry
sample and repeated profiler point.

## Interpretation for region-aware DVFS

Two frequency concepts must remain separate in future models:

1. **requested locked-clock setting**, which the runtime controls; and
2. **achieved workload-dependent clock**, which can be lower because of power
   or thermal constraints.

The optimizer may enumerate requested settings, but execution-time and energy
models must be learned or tabulated from achieved behavior under each
operator—not from requested MHz alone. A “2520 MHz” plan is therefore a
2520-MHz request, not a promise that a power-intensive region executes at that
clock.

The main scientific result survives this correction. SpMM, embedding,
softmax, and layernorm sustain their requested clocks and saturate at
720–975 MHz. GEMMs exhibit much stronger latency sensitivity and independently
hit the 350 W ceiling. That contrast is larger, not smaller, after separating
requested and achieved clocks. Exact high-load frequency optima remain
workload/power-limit-specific and should not be generalized beyond Uranus.

## Completeness and reproducibility

The mechanical audit reports:

- 80/80 exclusive operator/frequency points;
- 25 latency samples and five energy batches per point;
- 80 PASS logs and zero nonempty stderr logs;
- observed clocks recorded for 80/80 points;
- 67/80 exact requested/observed matches, with all mismatches explained by
  the power-cap diagnostic;
- eight opposite-GPU optimum spot checks in exclusive job `257109`;
- maximum spot-check latency difference 4.795% and energy difference 3.132%
  (both on Transformer GEMM; the other seven were within 2.52%); and
- 17/17 clock-diagnostic points with no thermal or hardware-brake event.

Run locally after copying the raw job directories:

```bash
python3 research_spikes/mixed_workload_dvfs_screening/scripts/analyze_profiles.py \
  --input-dir research_spikes/mixed_workload_dvfs_screening/results/exclusive_257108/workers \
  --output-dir research_spikes/mixed_workload_dvfs_screening
python3 research_spikes/mixed_workload_dvfs_screening/scripts/analyze_clock_diagnostic.py
python3 research_spikes/mixed_workload_dvfs_screening/scripts/audit_results.py
python3 research_spikes/mixed_workload_dvfs_screening/scripts/plot_profiles.py
```

## Final recommendation

**USE DLRM.**

DLRM provides the largest measured within-family frequency-sensitivity
contrast, a stable low-frequency embedding optimum, and a consistent
higher-setting GEMM energy optimum. GNN is a strong runner-up and Transformer
also passes the heterogeneity screen, but neither is necessary to establish
the next full-DAG proof of concept. This study stops here: no complete DAG,
CUDASTF application port, or optimizer was started.
