# Follow-up experiments: what really helps?

Three questions the main results leave open, answered for protective stops on the same held-out test period (1,415 samples, 38 stops). The code is [`experiments.py`](../src/cobot/experiments.py); run it with `uv run cobot-experiments`.

**How to read the numbers.** With only 38 stops in the test period, a difference of a few hundredths of PR-AUC is noise. Every score below therefore comes with a 95% **block-bootstrap interval**: the test period is cut into 60 s blocks that are resampled with replacement, which keeps the strong correlation between neighbouring 1 Hz samples. Differences between models are computed on the *same* resamples, so they are paired comparisons.

## 1. Do the physics features help?

The same random forest (the tuned hyperparameters from [`results.md`](results.md)) on three feature sets of increasing engineering, each averaged over three seeds:

| Features | PR-AUC (95% interval) | Difference to physics set (95% interval) |
|---|---|---|
| Raw sensors only (currents, speeds, gripper current) | 0.43 (0.32 to 0.56) | −0.02 (−0.12 to +0.07) |
| Raw sensors + rolling statistics | 0.44 (0.31 to 0.59) | −0.01 (−0.05 to +0.03) |
| **Physics + rolling statistics** (the project's set) | **0.45** (0.33 to 0.60) | |
| Chance (class prior) | 0.12 (0.09 to 0.15) | −0.34 (−0.48 to −0.22) |

<p align="center"><img src="img/ai_comparison.png" alt="PR-AUC with 95% bootstrap intervals for the three forests, the Isolation Forest and chance" width="720"></p>

**Honest reading:** the physics features give the best score, but only by about 0.02 PR-AUC, and every interval for the difference includes zero. This data cannot show that the engineered features matter. A forest on the raw sensors already reaches almost the same ranking. Seed luck is smaller than that gap's uncertainty (PR-AUC varies by about ±0.01 between seeds), so the remaining uncertainty comes from the test period's 38 stops, not from the model.

What the physics features do buy is interpretability: the importance plot in [`results.md`](results.md) reads in terms of load and heating, which a manager or a robotics engineer can check.

## 2. Can an unsupervised model spot stops without labels?

An **Isolation Forest** is fitted on normal training samples only (those with no stop ahead) and scores how unusual a sample looks.

| | PR-AUC (95% interval) | ROC-AUC |
|---|---|---|
| Isolation Forest | 0.17 (0.12 to 0.25) | 0.53 |
| Random forest, physics set | 0.45 (0.33 to 0.60) | 0.88 |

It is barely better than chance (ROC-AUC 0.53) and clearly worse than the supervised forest (difference −0.28, interval −0.42 to −0.15). The signals just before a stop don't look globally abnormal; they are a subtle shift within normal operating variety, which is exactly what labels are needed to find. A negative result, but a useful one: it says the labelled approach is worth its cost here.

## 3. Can we cut the false alarms?

[`results.md`](results.md) names false alarms as the main weakness. Two fixes were tried on the random forest, with thresholds chosen on out-of-fold training predictions only:

- **Smoothing:** an alert must hold for 2 seconds in a row.
- **Alarm-budget threshold:** the loosest threshold that keeps false alarms under 60 per hour in training, instead of the F1-optimal one.

| Alerting rule | Precision | Stops warned of | False-alarm episodes per hour |
|---|---|---|---|
| F1 threshold (as in the main results) | 0.36 | 90% | 127 |
| F1 threshold + smoothing | 0.36 | 82% | 99 |
| Alarm-budget threshold | 0.44 | 74% | 92 |
| Alarm-budget threshold + smoothing | 0.47 | 63% | 61 |

<p align="center"><img src="img/ai_alerting.png" alt="Share of stops warned of against false alarms per hour for the four alerting rules" width="560"></p>

Both fixes work, and they combine: false alarms fall by half, from 127 to 61 per hour. But there is no free lunch. Each step warns of fewer stops (90% down to 63%), and precision only improves from 0.36 to 0.47. The budget set in training (60 per hour) turned into 92 per hour on the test period, because the test period has about twice the stop rate of the training period (11.9% vs. 5.9% of samples). In practice the operating point is a business choice: how many unnecessary stops of the line is one real warning worth?

The forest here uses one seed (0), so its F1-threshold row differs slightly from the 87% (33 of 38) in the main results, which used `random_state=42`.

## What was not done

A 1D-CNN/TCN and an LLM explanation endpoint were considered and left out. With about 71 stops in training, a neural network is unlikely to beat the forest, and the intervals above show how hard that would be to demonstrate on 38 test stops. If it is tried later, this page is the yardstick: the new model has to beat 0.45 with an interval that clears the forest's.

## Reproducing

```bash
uv run cobot-experiments --save-figures                         # about 15 min on a laptop
uv run cobot-experiments --tracking-uri http://localhost:5000   # log to the Docker MLflow server
```

Settings (seeds, number of resamples, block length, smoothing length, alarm budget) are in the `experiments:` section of [`configs/config.yaml`](../configs/config.yaml). Metrics, tables and figures are logged under the `cobot-experiments` MLflow experiment.
