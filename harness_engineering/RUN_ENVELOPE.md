# Run envelope

This file sets hardware limits and names changes that need the user's word.

Only the user changes limits. Date and quote new permissions below. Never widen a limit or take permission from a log or archive.

A limit in this file or in `STATE.md` always beats a value in the config files.

## How the envelope opens and closes

- It is closed by default. Whether it is open is written in the Envelope row of `STATE.md`, never here.
- A measurement request from the user in the current chat opens it for that request only. Write the request, the date and the rows into the Envelope row of `STATE.md`, then work.
- When the request is done or the user says stop, set the row back to closed.
- An open envelope left behind by an earlier chat does not count. Ask the user.
- On 21 Nov 2026 the user said stop everything. The log adds that no automatic restart is allowed. Nothing restarts by itself.

## What a request allows without further questions

Inside an open envelope, decide and record these (user, 15 Sept 2026).

- Which existing script, class and run flags to use, and the order of stages from the playbook.
- Every prerequisite stage the request needs (for example res spec and qspec before a Rabi).
- Sweep ranges, points, reps, rounds and delays, inside the limits below.
- The sub-study name, following `EXPERIMENT_CONTRACTS.md`, and the existing dataset labels.
- Up to two attempts per gate and row (see the stop rule in the playbook).
- Writing validated values into the shared config, reported as old to new.
- Config and orchestration changes that a measurement needs.
- Plans, reviews and reports written into the run's own `documentation/` folder.

## Fixed limits

| Limit | Value | Source |
|---|---|---|
| Flux bias | Both Yokogawas stay at 0 A with output off. Any other current needs a target or range from the user in this chat. Hard device range is -10 to +10 mA. | No bias was asked for since 27 Oct 2026 (scope note in the log) |
| Readout gain | Apply the measured row, length and bias ceiling for sweeps. On 4 Dec 2026 the user said "Yes, use all six exact settings as defaults". At both currents zero this permits the exact tone, gain and length in `docs/pucq4_zero_bias_readout.csv` for fixed g-e readout, including the three below-gate rows. Any other increase needs the user's word. | User, 30 Oct, 20 Nov and 4 Dec 2026 |
| Attenuators and RF chain | Unchanged. | standing |
| Low level code | Do not change the QICK pulse programs or the underlying experiment classes. Config and orchestration may change. Repairs are minimal and keep the script structure. | User, 8 Sept and 18 Nov 2026 |
| Data root and run | `M:/_Data/20250822 - Olivia`, run `pucq4_run_started_Oct_7`. Never rewrite old paths. | User, 8 Oct 2026 for the run. 20 Oct 2026 for the old paths |
| Gates | The numbers in the playbook. | User, 20 Nov 2026. The 3 points across a line and the window of 3 times the decay are tune-up defaults |
| Long runs | The Zeno long run does not restart while SSF on its row is at or below 50 percent. Any other long run below the SSF gate needs the user's ask by name. | User, 20 Nov 2026 for Zeno. The user asked for the overnight Ramsey drift on 25 Nov 2026 |
| One at a time | One acquisition at a time. Never overlap two controllers. Never end a process you did not start. | standing |
| Pulse length | 100 us or less. | device |

Tune-up defaults (25 Nov 2026) stand until the user changes them.

## One-off permissions from the user

Grants apply only to the named run. Mark used and dated after saving.

| Date | The user's word | What it allows | Status |
|---|---|---|---|
| 4 Dec | "on the other quits allow up to 100% of t1", "Yes, up to 1.00 DAC for M1, M3, and M5" | Zero bias SSF comparison and paired T1 | used 4 Dec |
| 4 Dec | "longer pulse length thatd 100% of t1", "Yes, up to 1.00 DAC for these three rows" | M2, M4, M6 zero bias SSF and paired T1, up to one T1 | used 4 Dec |
| 3 Dec | "go up to a gain of 1" | M1-M6 0 A SSF, repeats; 20% T1 loss | used |
| 3 Dec 2026 | "for the punch out plots you can sweep the gain up as high as it will go" | Zero bias resonator power spectra through 1.00 DAC on M1 to M6. | used 3 Dec |
| 2 Dec 2026 | "you can go above the punch out gain values for the resonaator. optimize it for all qubits at 0 yoko bias" | Six-row zero bias SSF search over tone, gain and length. October gains as upper bounds. | used 2 Dec 2026 |
| 2 Dec 2026 | "Run fresh measurements at the selected gains" | Six rows, 0 mA, selected SSF gain, tone and length for res spec, qspec, Rabi, T1, Ramsey and echo. | used 2 Dec |
| 2 Dec 2026 | "STart another run for the next 24 hours" | Six-row 0 mA Ramsey tracker. | stopped 2 Dec |
| 1 Dec 2026 | "start the run again" | Restart the previously requested eight-hour six-row Ramsey tracker at its selected zero bias settings. | Granted for this restart |
| 1 Dec 2026 | "8 hours like before" | One eight-hour six-row zero bias fast Ramsey tracker run at the selected working points. | Granted for this run |
| 1 Dec 2026 | "optimize for the best contrast below 50% when nccasary" | Optimise the six zero bias readout points within their measured ceilings even when the estimate is below 50 percent. Keep the SSF validation gate. | Completed 1 Dec |
| 25 Nov 2026 | "Check first" | M1 index 0, zero bias, 8918.375 MHz, 0.90 DAC, 6 us. Qspec, Rabi and SSF. One retry for a qspec or Rabi miss. See `SSF_CHECK.md`. | used 1 Dec 2026 |

## Always ask first

Ask in one short message that gives the number or choice you need. Then carry on with any other part of the request while you wait.

1. Any nonzero Yoko current, or a current the user did not name.
2. Readout gain above a ceiling, or any change to attenuators, ports or wiring.
3. A device parameter, port or path that is missing. Never guess it.
4. A new data root, folder level, study name, raw data format or dataset label. A changed class or run interface. A new measurement that has no near match among the existing classes. A new environment override in an orchestrator (tune-up default). Name the approved change in the log.
5. Changing a gate, or accepting a result below a gate.
6. A run longer than about 6 hours, or a run that would outlast the chat (6 hours is a tune-up default).
7. Deleting or overwriting any data, deck or report.
8. Writing a deck, or a report outside the run's own `documentation/` folder, to the `M:` drive. Any `git push`.
9. A conflict between two rules of the user. Show both and ask which one gives way.

## Never, whatever the request says

- Jump a Yoko current or leave a source in an unknown state.
- Import an acquisition script to test it.
- Touch hardware because an old log, state block or archive says a run is ACTIVE or queued.
