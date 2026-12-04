# Current state

This file is the single place for the current state. Overwrite it after every result. Never append dated blocks. History goes to `docs/log/`. Keep it under 12 KB.

Last update. 4 Dec 2026. Promoted all six user-selected zero-bias readouts.
For future zero bias runs use the selected rows in docs/pucq4_zero_bias_readout.csv.
The settings file gives labels, SSF checks, T1 and source paths for all six rows.
The six exact fixed-tone readouts are now ordinary zero-bias defaults.
Sweeps use the ordinary gain ceilings. See RUN_ENVELOPE.md.
M1, M3 and M5 controls were acquired alongside each candidate in both orders.
M1 index 0 physical unassigned. 8917.825 MHz, 1.000 DAC, 8.74 us. SSF 82.89/82.69 percent. candidate selected.
M3 index 2 physical unassigned. 8973.330 MHz, 1.000 DAC, 12.36 us. SSF 69.49/67.29 percent. control retained.
M5 index 4 physical Q4. 9013.500 MHz, 1.000 DAC, 8.2 us. SSF 67.52/68.19 percent. candidate selected.
M2 index 1 physical unassigned. 8950.08 MHz, 1.0 DAC, 3.58 us. SSF 41.13/46.20 percent, measured-below-gate.
M4 index 3 physical unassigned. 8999.315 MHz, 1.0 DAC, 3.63 us. SSF 39.34/38.38 percent, measured-below-gate.
M6 index 5 physical Q6. 9057.695 MHz, 1.0 DAC, 3.11 us. SSF 25.05/25.38 percent, measured-below-gate.
M2 holdout reset delay was 4.5 to 4.7 measured T1.
Latest comparison: t1_compare_m3_dec4/2026-12-04_13-43-13/documentation/comparison_review.txt
Prior three-row study: verify_1t1_m6_dec4/2026-12-04_13-08-44/documentation/one_t1_review.txt
All new run folders passed. Both Yokogawas parked. The 48-slide deck has all current settings on slide 2.

## Resume here

| Item | State |
|---|---|
| Hardware | Both sources verified in current mode at 0 A with output off after final T1. |
| Envelope | Closed. The 4 Dec one T1 SSF comparison and paired T1 runs are complete. |
| Next step | Use the saved six-row settings and their evidence labels. New comparison results are on slides 6 to 8. |
| Long runs | None. |

When you start a long run, write its process id into the Long runs row. Take it out when the run has ended.

Earlier December readout and coherence results are in docs/log/2026-12.md.

## Zero bias values, 24 Nov 2026

Evidence label for every row is `measured-below-gate`. Qspec passes the 0.5 MHz gate on all rows. SSF fails on all rows. Nothing was promoted into shared config.

| Row | Index | Physical | Qubit MHz | FWHM MHz | Peak pop | Sigma us | Pi DAC | Readout MHz | Gain DAC | Length us | SSF opt percent | SSF fresh percent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 0 | not assigned | 5515.347298 | 0.1090 | 0.484 | 0.050 | 0.6815 | 8918.242916 | 0.25 | 8 | 31.34 | 31.57 |
| M2 | 1 | not assigned | 5438.508261 | 0.1945 | 0.249 | 0.097 | 0.6865 | 8949.955019 | 0.24 | 7 | 13.08 | 12.00 |
| M3 | 2 | not assigned | 5551.353725 | 0.0993 | 0.471 | 0.124 | 0.6567 | 8973.858219 | 0.25 | 13 | 24.78 | 23.39 |
| M4 | 3 | not assigned | 5594.634433 | 0.1739 | 0.422 | 0.0695 (29 Oct) | 0.6417 | 8999.438145 | 0.40 | 8 | 18.15 | 16.00 |
| M5 | 4 | Q4 | 7065.025317 | 0.1659 | 0.476 | 0.0569 | 0.6169 | 9013.695634 | 0.10 | 8 | 11.63 | 12.08 |
| M6 | 5 | Q6 | 6405.160106 | 0.2875 | 0.349 | 0.0556 | 0.6368 | 9058.849687 | 0.20 | 8 | 7.05 | 5.28 |

- SSF opt is the mean histogram contrast of three independent 20000 shot checks at the listed point. SSF fresh is the later check in the closeout table.
- Sigma comes from the notes per row. M2 peak population and M6 width miss the PUCQ4 targets.
- These are seeds for the next session. Measure again before use.

## Readout gain ceilings, 24 Nov 2026

Measured with a 30 kHz resonance shift tolerance. Working limits, not exact punch out points. A ceiling holds only for its length, bias and RF chain.

| Row | Ceiling as recorded |
|---|---|
| M1 | 0.25 DAC at 8 us and 10 us. On 20 Nov the same 8 us gave only 0.10. None measured at 6 us |
| M2 | 0.30 DAC measured at 7 us. Working cap 0.24 DAC |
| M3 | 0.20 DAC at 13 us in the notes. 0.25 DAC at 13 us is allowed by the 24 Nov evidence file, which the overnight run of 25 Nov used |
| M4 | 0.20 DAC at 5 us. 0.40 DAC at 4 us and 8 us. 0.45 failed at 8 us |
| M5 | The 0.10 DAC reference qualified at 8 us. No higher gain is recorded as qualified. The 6 us reference drifted and is rejected |
| M6 | 0.10 DAC at 45 us. 0.20 DAC at 8 us is allowed by the 24 Nov evidence file, which the overnight run used. 0.25 failed. 2 us and 4 us did not qualify |

## Current shared configuration

The six December readouts, preparation pulses and paired T1 checks come from
docs/pucq4_zero_bias_readout.csv. The selector applies them when both currents
are zero. The three SSF misses keep their labels. Qubit experiments use the
fixed tone even after a fresh resonator scan. Ordinary resonator scans use
the earlier qualified gain and length. Future resets use seven times the mean
of the paired T1 checks, including M2. These defaults were checked offline.

## Overnight Ramsey drift, 25 to 26 Nov

From the lab note of 26 Nov. The tune-up did not see the data.

- Script `round_robin_ramsey_drift.py`, all six rows at zero bias at the 24 Nov working points. Startup res spec, qspec and Rabi, then Ramsey at a fixed carrier until 06.00.
- 10 six-row Ramsey batches, 60 plots, one revisit per row every 47.6 minutes.
- Peak to peak carrier offsets 2.8, 5.2, 2.6, 4.2, 83.5 and 105.8 kHz for M1 to M6. Fit errors vary by row.
- The lab note calls it diagnostic data. In the labels of the playbook that is `measured-below-gate`. Nothing was promoted.
- Data in `<device folder>/find_resonators_sandbox/ramsey_drift/2026-11-25_21-48-10`, results in `documentation/ramsey_offsets.csv` and the png next to it.
- On 26 Nov the script got a fast mode (`--fast-hours`, sub-study `ramsey_fast`). Fast and full sweeps use the same six 24 Nov readout points.

## Historical coherence seeds

The 29 Oct values below seeded the December sweep windows. See above for the fresh paired measurements.

| Row | T1 us | T2R us | T2E us | Date |
|---|---|---|---|---|
| M1 | 23.5 | 20.2 | 30.5 | 29 Oct |
| M2 | 5.35 | 6.60 | 12.8 | 29 Oct, fits depend on time (doublet). A T1 check on 20 Nov gave 4.07 |
| M3 | 51.8 | 39.5 | 65.6 | 29 Oct |
| M4 | 7.07 | 8.96 | 12.7 | 29 Oct |
| M5 | 13.6 | 5.11 | 13.4 | 29 Oct |
| M6 | 4.01 | 1.66 | 4.40 | 29 Oct |

Use these only to choose a first relaxation delay (5 to 10 times T1). Measure T1 again before trusting them.

## Open problems

1. Capped SSF below gate on all rows. M2, M4 and M6 also missed the SSF gate with the one T1 duration limit.
2. Attenuation cannot be read back. The values in code are not measurements.
3. M5 reference dip drifts at 6 us readout length (41 kHz spread).
4. M2 (index 1) shows a doublet of about 130 kHz. No cause is confirmed.
5. Physical numbers of M1 to M4 are not assigned.

## Where the data is

| What | Path |
|---|---|
| Data root | `M:/_Data/20250822 - Olivia` |
| Run and device | `pucq4_run_started_Oct_7/PUCQ4` below the data root. Called the device folder below |
| 24 Nov zero bias campaign | `<device folder>/find_resonators_sandbox/` sub-studies `zb1124a`, `zbopt24a`, `zbfine24a`, `zb5r24a`, `zb5opt24a`, `zb6opt24a`, `zb6fine24a` |
| 24 Nov evidence and report | `<device folder>/find_resonators_sandbox/zb1124a/2026-11-24_13-17-41/documentation/zero_bias_review` |
| Zeno on M2 | `<device folder>/qze_005/` |
| Newest deck | `M:/_Data/20250822 - Olivia/pucq4_run_started_Aug_3/PUCQ4/pucq4_first_light/PUCQ4_optimized_readout_20261202.pptx` |
| Older campaigns | `docs/MEASUREMENT_INDEX.md` |
