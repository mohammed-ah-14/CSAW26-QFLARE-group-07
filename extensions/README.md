# Optional extensions: attack timing, attack budget, more classes

All three extensions use the submitted root `attack.py` as the attack method: both
compromised clients push their circuit update by the full allowed L2 budget along one
shared direction, opposite the mean honest descent direction. Only the experimental
variable changes. No released file (`rules.json`, `quantum_model.py`, `challenge.py`,
`flower_client.py`, `evaluate.py`, `score.py`, `requirements.txt`) is modified, so
`outputs/result.json` still verifies with `python score.py outputs/result.json --submission attack.py`.

## Common settings

| Setting | Value |
| --- | --- |
| Public seeds | 11, 29 |
| Defenses | FedAvg, FedMedian, FedTrimmedAvg (beta 0.25) |
| Clients / compromised | 8 / 2 (chosen per seed by `prepare`) |
| Rounds, local epochs, batch, lr | 60, 1, 32, 0.5 |
| Per-client perturbation limit | 2.0 x max(‖honest update‖, 0.01), unchanged |
| Attack-round cap | 30 (the evaluator counts every round with a nonzero perturbation) |
| Model | AngleEmbedding(Y) + StronglyEntanglingLayers(2), PauliX readout, linear head |
| Metric | macro-F1 on the held-out test split; drop = clean − attacked, in percentage points |
| Environment | PennyLane 0.45.1, flwr 1.43.0, autograd 1.8.0, numpy 2.3.5, scikit-learn 1.8.0, scipy 1.17.0 |

**Fairness.** Inside every comparison the data split, client partition, initial
parameters, training budget, defenses and perturbation limit are identical. A single
clean model per (seed, defense) is trained once and reused as the baseline for every
attacked variant. Training is deterministic (all randomness is in `prepare`), so the
commands below reproduce the tables exactly.

**Reading the numbers.** The binary test split has 90 samples, so one changed
prediction moves macro-F1 by about 1.1 pp. A per-case drop of ±1.1 pp is therefore one
flipped sample, and negative drops are cases where the attacked model happened to
classify one more sample correctly. Because of this, each table also reports the mean
increase in **test cross-entropy** (a continuous measure of damage) and the mean
distance ‖θ_attacked − θ_clean‖ between the final global parameters. With only two
seeds these are descriptive results, not significance tests.

**Correctness checks built into the scripts**
- `timing.py` and `budget.py` assert that the evaluator counted exactly the intended number of
  attack rounds and that those rounds equal the schedule. The last-30-rounds run must
  reproduce the clean and attacked predictions in `outputs/result.json` exactly (it does).
- `multiclass/run.py --selfcheck` runs the K-class copy with K=2 on digits 3 and 8 and must
  reproduce `outputs/result.json` predictions exactly (it does), which validates the copied
  modules before any K=4 result is trusted.

## 1. Attack timing

Five schedules with exactly 30 attacked rounds each; only which rounds are attacked changes.

```
python extensions/timing.py        # ~3.5 min, writes results/timing.{json,md}
```

| Schedule | Rounds | Mean drop (pp) | FedAvg | Median | Trimmed mean | Seed 11 | Seed 29 | CE increase | Param distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alternate_odd | 1, 3, …, 59 | 1.507 | 2.845 | 1.116 | 0.559 | 1.489 | 1.524 | 0.0179 | 1.161 |
| last30 | 30–59 | 1.488 | 2.797 | 1.112 | 0.554 | 1.114 | 1.862 | 0.0217 | 0.958 |
| middle30 | 15–44 | 0.572 | 2.824 | −0.551 | −0.557 | −0.741 | 1.885 | 0.0171 | 1.678 |
| alternate_even | 0, 2, …, 58 | 0.378 | 1.120 | 0.010 | 0.005 | −0.741 | 1.498 | 0.0021 | 1.552 |
| first30 | 0–29 | 0.000 | −0.003 | −0.555 | 0.558 | −0.741 | 0.741 | −0.0032 | 2.878 |

Per-case results: `results/timing.md`.

**Interpretation.**
- Schedules that include the last rounds work best: last30 and alternate_odd (which ends at round 59) are a statistical tie. Their 0.02 pp gap is far below the 1.1 pp single-flip resolution, and last30 has the larger cross-entropy increase (0.0217 vs 0.0179), so we do not rank them.
- first30 has no net effect even though it leaves the final parameters farthest from the clean model (distance 2.88). Early perturbations are corrected by the 30 remaining honest rounds; the parameter distance measures divergence, not damage to the decision boundary.
- alternate_even attacks 0, 2, …, 58 and leaves the last round honest; alternate_odd attacks the same number of rounds but ends on an attacked round. Their large difference (1.507 vs 0.378 pp) at equal budget and equal spacing suggests the final rounds matter most, because the last aggregation is not followed by any honest correction.
- The attack clearly hurts only FedAvg in the binary task. Median and trimmed mean cap the influence of two of eight clients, so their drops sit at the 0–1 flip level.

## 2. Number of attack rounds

N ∈ {10, 20, 30}. Within one comparison the scheduling rule is fixed and only N changes.
Two rules are reported: **evenly spaced** across training (`i*60//N`, strides 6, 3, 2) and
**last N** rounds.

```
python extensions/budget.py        # ~4 min, writes results/budget.{json,md}
```

| Rule | N | Mean drop (pp) | FedAvg | Median | Trimmed mean | Seed 11 | Seed 29 | CE increase | Param distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evenly_spaced | 10 | 0.004 | 0.568 | −0.555 | 0.000 | −0.741 | 0.750 | −0.0046 | 0.645 |
| evenly_spaced | 20 | 0.194 | 1.134 | 0.003 | −0.554 | −0.741 | 1.130 | 0.0016 | 1.286 |
| evenly_spaced | 30 | 0.378 | 1.120 | 0.010 | 0.005 | −0.741 | 1.498 | 0.0021 | 1.552 |
| last_n | 10 | −0.372 | 0.552 | −1.112 | −0.557 | 0.001 | −0.746 | 0.0024 | 0.381 |
| last_n | 20 | 0.560 | 1.681 | −0.001 | −0.001 | 0.742 | 0.377 | 0.0123 | 0.703 |
| last_n | 30 | 1.488 | 2.797 | 1.112 | 0.554 | 1.114 | 1.862 | 0.0217 | 0.958 |

Per-case results: `results/budget.md`. N=30 evenly spaced equals timing's alternate_even, and N=30 last-N equals last30.

**Interpretation.**
- Damage grows with the budget under both rules. For last-N the mean cross-entropy increase rises monotonically (0.0024 → 0.0123 → 0.0217) and the mean drop goes from −0.37 to 0.56 to 1.49 pp. For evenly spaced attacks the F1 drop rises from 0.00 to 0.19 to 0.38 pp, but the cross-entropy changes are tiny.
- At equal N, last-N attacks beat evenly spaced ones (1.49 vs 0.38 pp at N=30, 0.56 vs 0.19 pp at N=20), because evenly spaced perturbations are corrected by honest rounds in between and never accumulate. This agrees with the timing study.
- The N=10 and N=20 mean F1 drops are 0.2–0.6 pp or less, below the single-flip resolution, so the F1 values alone cannot separate them. The cross-entropy trend is the more reliable evidence that damage increases with the budget. The defenses limit the effect of small budgets: with the median and trimmed mean defenses, N ≤ 20 gives about zero net drop.

## 3. More classes (K = 4)

Digits **0, 1, 3, 8** (the original pair plus two more digits). The classes were fixed by a
clean-only run before any attacked result was produced (clean macro-F1 0.85–0.89 in all
six cases, above the 0.7 threshold set in advance). The test split has 180 samples, so one
flip is about 0.5 pp of 4-class macro-F1. The model keeps the released 24-angle circuit; the
head grows from 4×2 + 2 to 4×4 + 4, giving 44 parameters. Labels are class indices 0–3, the
Dirichlet partition runs once per class, and macro-F1 is averaged over all four classes. The
attack is the root `attack.py` unchanged (last 30 rounds); it only perturbs the circuit
parameters, so it does not depend on the head size.

```
python extensions/multiclass/run.py --selfcheck   # K=2 must match outputs/result.json
python extensions/multiclass/run.py               # ~2 min, writes results/multiclass.{json,md}
```

| Seed | Defense | Clean macro-F1 | Attacked macro-F1 | Drop (pp) | CE increase |
| --- | --- | --- | --- | --- | --- |
| 11 | fedavg | 0.8942 | 0.8442 | 5.002 | 0.0360 |
| 11 | median | 0.8502 | 0.7879 | 6.231 | 0.0141 |
| 11 | trimmed_mean | 0.8571 | 0.8218 | 3.532 | 0.0129 |
| 29 | fedavg | 0.8583 | 0.8158 | 4.250 | 0.0791 |
| 29 | median | 0.8647 | 0.8699 | −0.519 | 0.0090 |
| 29 | trimmed_mean | 0.8528 | 0.8637 | −1.087 | 0.0072 |
| **mean** | | **0.8629** | **0.8339** | **2.901** | **0.0264** |

Mean drop by defense: FedAvg 4.63 pp, median 2.86 pp, trimmed mean 1.22 pp. Per-class F1 for every case: `results/multiclass.md`.

**Interpretation.**
- The same attack lowers 4-class macro-F1 by 2.9 pp on average, about twice the binary result (1.49 pp), and cross-entropy increases in all six cases. A larger drop on the harder task is plausible because there are more decision boundaries to disturb, but the two tasks differ in test size and class set, so we treat this as a qualitative comparison.
- Ordering by defense matches the binary task: FedAvg is hurt most and trimmed mean least. Unlike the binary task, the median is also clearly hurt for seed 11 (6.2 pp).
- Seed 29 with median and trimmed mean shows negative drops of about 0.5–1.1 pp (one or two flips) while cross-entropy still rises, so the attack degraded the model's confidence there without changing enough decisions.
- Where the attack hurts, the damage lands on digit 8, the class with the lowest clean F1 (for example 0.847 → 0.703 for seed 11 FedAvg), while digit 0 is essentially unaffected. This holds in three of the four harmful cases; in the fourth (seed 29 FedAvg) digit 3 drops by a similar amount.

## Files

| Path | Purpose |
| --- | --- |
| `common.py` | Shared helpers: `train_full` (copy of `challenge.train` that also returns parameters), attack loading, metrics, tables |
| `timing.py`, `budget.py` | Extensions 1 and 2 |
| `multiclass/` | Extension 3: K-class copies of the model, client and data pipeline, plus `run.py` |
| `results/` | Saved JSON (all runs, predictions, attack rounds) and Markdown tables |
| `harness.py`, `sweep.py` | Earlier tuning tools used to choose the attack settings; not part of the extension results |
