# How early can sensors warn of a pump failure?

[![CI](https://github.com/piotr-druzdzel/LSTM-for-Time-Series-Sensor-Data/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/LSTM-for-Time-Series-Sensor-Data/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

Five months of minute-by-minute readings from 51 sensors on a water pump, seven failures, and three ways to raise an alarm: a simple change rule, gradient boosting and an LSTM. Each is tested walk-forward, on failures it has never seen, and judged as an operator would judge it: how early does it warn, and how many false alarms does it raise?

![Two sensors over five months with the seven failures marked: sensor_04 collapses at every failure; sensor_21 drops for 9 days in May with the pump running, and again 37 hours before the June failure.](images/five-months.png)

## In short

- **A day ahead, the learned models do not clearly beat random alarms.** At two false alarms a week, gradient boosting warns of 3 of the 6 test failures and the LSTM of 0 to 2, where random alarms would warn of 1.49. Trained on the same failures it is tested on, gradient boosting warns of all 6 without a false alarm: that is memory, not foresight.
- **Within the hour, a simple rule does best.** A change rule with no training on failures warns of 3 of the 6, 1 to 10 minutes ahead. Random alarms would warn of 0.07.
- **The failure is under way before it is logged.** `sensor_04` falls below half its normal level 1 to 11 minutes before four of the seven failures are logged. Minutes may be enough to stop a pump before it is damaged, not to plan a repair.
- **The LSTM does not earn its place.** Within the hour it warns of 1 failure at two false alarms a week, whatever its seed. It catches up with the rule only at ten false alarms a week, and then warns of 3, 6 or 5 failures depending on the seed.
- **Recognising a failure is easy and useless.** Classifying randomly split minutes as normal or not scores 99.99% accuracy, because 99.95% of the abnormal minutes come after the pump has already failed.

The analysis is in [one notebook](pump_failure_warnings.ipynb).

## Findings

### 1. A day ahead, the learned models do not clearly beat random alarms

![Operating curves: failures warned of against false alarms per week. Within a day, gradient boosting and the LSTM cross the random-alarm curve while gradient boosting tested on its own training failures warns of all six. Within an hour, the change rule leads at low false-alarm rates.](images/warnings.png)

Each curve shows what one model buys for each number of false alarms per week. At two false alarms a week, gradient boosting warns of 3 of the 6 failures in the day before them, and the LSTM of 0, 1 or 2 depending on its seed. Random alarms at the same rate would land in that day 1.49 times on average. The change rule warns of 4, but three of those warnings come only minutes before the failure (finding 2).

With more false alarms allowed, the LSTM rises above the random line: at five a week it warns of 4 or 5 failures within the day, where random alarms would warn of 3.1. The change rule reaches 5 there without any training, and six failures are too few to call the margin real.

The dashed line is the same gradient boosting, trained on all the data and then asked about failures it has seen: it warns of all 6, between 1,170 and 1,411 minutes ahead, without a single false alarm. That line measures what the model remembers, not what it can foresee.

### 2. The warnings that work come minutes ahead

![Lead time of the first warning before each test failure: the change rule's warnings come 1 to 10 minutes ahead, the learned models' few hits come many hours ahead, where random alarms would land too.](images/lead-times.png)

The change rule warns 1, 5 and 10 minutes before three failures. Its fourth warning, 340 minutes before the June failure, came when the pump had been down for hours (see finding 3). Gradient boosting's three hits come 1,430 to 1,440 minutes early, at the very start of the one-day window: alarms that were already on when the window opened, which is where random alarms land too. Within the hour before a failure, where random alarms would warn of 0.07 failures, the rule warns of 3.

### 3. The failure is under way before it is logged

![sensor_04 in the hour before each failure: it drops 9, 11, 1 and 4 minutes before four failures, has been low for 6 hours before the June failure, and does not drop before two of them.](images/last-hour.png)

`sensor_04` is the clearest single signal in the data. It falls below half its normal level 9, 11, 1 and 4 minutes before four of the seven logged failures. Before the June failure it had been that low for 362 minutes while the status still read `NORMAL`. Before two failures it does not drop at all. A warning minutes ahead is therefore mostly a fast detection of a failure that has started, not a prediction of one.

### 4. The LSTM does not earn its place

![Failures warned of within the hour at budgets from 0.5 to 10 false alarms a week: up to five a week the rule warns of at least as many as the other models; at ten a week the LSTM's three seeds give 3, 6 and 5.](images/lstm.png)

The LSTM reads the last four hours of all 51 sensors and has to find the warning signs itself. At two false alarms a week it warns of one failure within the hour, whatever its seed, where the rule warns of three. It needs ten false alarms a week to catch up, and then it warns of 3, 6 or 5 failures depending on nothing but its random start.

There is one hint in its favour: all three seeds warn of the 25 July failure 25 to 40 minutes ahead, which the rule misses. One failure cannot show whether that is a pattern or luck. With six test failures, a model whose result swings this much with its seed has not shown that it sees more than the rule, which needs no training at all.

### 5. Why the long view fails: seven failures, each different

The chart at the top shows the problem. Sensors 14 to 33 move together, and `sensor_21` stands for them. It had been below half its usual level for 37 hours when the June failure came, which looks like a warning. But the same drop lasted 9 days in May (7 to 16 May) with the pump running normally, and the next failure came 3 days after it ended. The failures do not share a pattern either: four show a drop of `sensor_04` minutes before they are logged, the June failure the long drop of sensors 14 to 33, and two show neither. With seven failures, no model can learn which departures from normal lead to a failure and which do not.

## Recognising a failure is not predicting it

The usual first model on this data classifies each minute as normal or not, with the minutes split at random into training and test sets. It scores 99.99% accuracy and 99.98% balanced accuracy. That says nothing about prediction: 6.6% of the minutes are not `NORMAL`, and 99.95% of those are `RECOVERING`, after the failure, with the pump visibly down. The random split also tests the model on the neighbours of minutes it was trained on. The walk-forward set-up below avoids both traps.

## What would help

- **More failures.** Six test failures make every count move by one with a different failure. More pumps or more years of the same pump would.
- **The cause of each failure.** Failures with different causes need different warnings; a model that has seen one of each can learn none.
- **The operating log.** Planned stops and maintenance would tell planned changes from faults, and show what the nine days in May were.

## Method

![Walk-forward folds: each failure from the second on is predicted by a model trained only on the data before it; a last fold covers the weeks after the last failure.](images/walk-forward.png)

```mermaid
flowchart LR
    A[sensor.csv<br/>1 row per minute] --> B[5-minute means]
    B --> C1[Change rule<br/>3 sensors vs their last day]
    B --> C2[Gradient boosting<br/>lagged means and changes]
    B --> C3[LSTM<br/>last 4 hours]
    C1 & C2 & C3 --> D[Walk-forward scores<br/>on unseen failures]
    D --> E[Alarms, episodes,<br/>false alarms per week]
    E --> F[Operating curves<br/>and lead times]
```

| | |
|:---|:---|
| Grid | Means over five minutes. A prediction from `[t, t + 5 min)` is available at `t + 5 min`, never earlier. |
| Validation | Walk-forward: fold *k* trains on everything up to the end of the repair after failure *k − 1*. Six folds end in a failure, a seventh covers the weeks after the last one. |
| Warning windows | A warning counts if it comes within the day, or (judged separately) within the hour, before a failure. The supervised models are trained for the window they are judged on. |
| Alarms | Scored only while the pump runs normally. Alarms less than an hour apart are one episode; an episode outside every window is one false alarm. |
| Comparison | Every model at the same budget of two false alarms a week, and on the whole operating curve. Random alarms at the same rate are the yardstick. |
| Change rule | Each sensor against its median over the previous day (ending an hour ago), in units of its spread in the training data; the score is the third-largest change. |
| Gradient boosting | scikit-learn's `HistGradientBoostingClassifier`, 200 trees, on each sensor's value, its means over 1 h, 6 h and 24 h, and the changes from them. |
| LSTM | PyTorch, one layer of 32 units over 48 steps (4 hours), 8 epochs, three seeds. |
| Reproducibility | One seed for everything else, a fixed number of CPU threads, a lockfile, and a SHA-256 check of the data. |

## Limits

- **Six test failures.** Every count in this README can move by one with a different failure, so differences of one failure between models are noise.
- **Choices made on this data.** The five-minute grid, the one-day reference, the three agreeing sensors and the budget of two false alarms a week were chosen while looking at these failures; there is no untouched hold-out. The operating curves show every other budget.
- **Thresholds read off the test curves.** Each model's threshold is read off its operating curve on the test folds, as for a ROC curve, so every count here is the best a threshold could do on these failures. A deployed system would have to set its threshold from the past.
- **The labels are not always right.** Before the June failure `sensor_04` had been below half its normal level for hours while the status still read `NORMAL`.
- **Unnamed sensors.** The readings have no names or units, so the patterns cannot be checked against how a pump works.
- **Small, untuned models.** The LSTM and the gradient boosting are not tuned. A larger or tuned model might do better, but six failures could not show it reliably.

## Data

- **Source:** [pump_sensor_data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) on Kaggle (user `nphantawee`, version 1, March 2019): 220,320 minutes from 1 April to 31 August 2018, 52 sensors (one never reports) and the pump's status. Its author describes it as the readings of a water pump in a small area far from a big town, shared by a friend who looks after the pump.
- **Licence:** Kaggle lists the licence as "Unknown". The data are therefore not part of this repository. On the first run the notebook downloads the archive from Kaggle (no account needed), checks `sensor.csv` against a SHA-256 hash and keeps it in `data/`, which git ignores. If the download fails, download the archive from the Kaggle page by hand and put `sensor.csv` into `data/`; the same check runs on it.
- **Citation:** the description of the data set asks for no particular citation. Cite it as: nphantawee, *pump_sensor_data: Pump sensor data for predictive maintenance*, Kaggle, 2019, https://www.kaggle.com/datasets/nphantawee/pump-sensor-data.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # uv sync --locked: the exact versions of the lockfile
make notebook     # downloads the data on the first run, then two to three minutes on a laptop CPU
make ci           # lint (the notebook included), types and tests
```

Every chart and every result in this README is written by the notebook, to [`images/`](images) and [`results/results.json`](results/results.json); a test checks that the README quotes the results file correctly. On Linux, PyTorch comes from its CPU-only index, so the install stays small.

## Project structure

```
pump_failure_warnings.ipynb   the analysis
src/pumpwatch/data.py         download with a SHA-256 check, loading, failures and their repairs
src/pumpwatch/timeline.py     five-minute grid, warning labels, walk-forward folds
src/pumpwatch/features.py     lagged features, the change score, sequences for the LSTM
src/pumpwatch/alarms.py       alarm episodes, warnings and lead times, operating curves, chance
src/pumpwatch/lstm.py         the LSTM, its training and prediction
tests/                        tests of the helpers, and of the numbers in this README
results/results.json          the numbers quoted above, written by the notebook
images/                       the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The pump sensor data are not covered by it and not included: the notebook downloads them from Kaggle, where they keep their own terms.
