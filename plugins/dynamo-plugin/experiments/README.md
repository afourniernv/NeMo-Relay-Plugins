<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Offline next think time experiments

This tool predicts the idle gap from the end of a response to the next request
in the same session. It replays saved timings without making model calls or
changing Dynamo. The installed Relay plugin still sends its fixed one-second
hint; the predictors below are available only in this development tool.

## Prediction timing

```text
Request N arrives
    -> Score the prediction for the gap after response N-1
    -> Update the predictor using that now-observed gap
    -> Save a prediction and inputs for the gap after response N
Response N finishes successfully
    -> Record its completion time
Request N+1 arrives
    -> Reveal the actual gap after response N
```

The current response's duration and future tool results are unavailable when
its prediction is made. Inputs use the previous valid gap, recent gap average,
number of observations, turn count, session age and previous response duration.
A bias and a history-available flag complete the eight-field input vector.

The core keeps each issued forecast and its inputs until its target is known.
Failed calls and ambiguous overlaps do not create invented labels. The final
request has no observed next gap; it is not assigned a zero-duration label.
Session state is bounded, with a 24-hour idle timeout. The evaluator retains
issued forecasts separately so state expiry or eviction cannot hide long gaps.

## Predictors

| Mode | Estimate |
| --- | --- |
| `fixed` | One second, matching the installed plugin's control. |
| `last_gap` | This session's latest valid gap. |
| `ewma` | A smoothed average of this session's gaps. |
| `linear` | A linear model with Huber loss to limit outlier gradients. |
| `quantile` | A linear model for a chosen percentile; the default is the median. |
| `rls` | Discounted least-squares statistics with a fixed ridge prior. |
| `adaptive_tree` | A bounded histogram tree with loss-drift resets. |

EWMA means exponentially weighted moving average. Its default update is
`estimate += 0.2 * (actual_gap - estimate)`. Last-gap and EWMA history belongs
to each session. The four contextual learners share training across sessions,
while keeping session history as input rather than learning a session ID.

Contextual learners fit `log1p(gap_seconds)` and convert predictions back to
seconds. This estimates a typical gap, not automatically an arithmetic mean.
Training targets and predictions are capped at 86,400 seconds by default;
evaluation retains the actual duration and counts capped training targets.
The least-squares implementation uses a Cholesky solve at its fixed input
width. The adaptive tree has at most four levels of splits and 31 nodes; it
is an experimental bounded tree, not a full adaptive random forest.

## Run a replay

From the repository root:

```sh
cargo +1.96.1 run --locked --release \
  --manifest-path plugins/dynamo-plugin/Cargo.toml \
  --bin think_time_replay -- \
  --input plugins/dynamo-plugin/experiments/example-trace.json \
  --output /tmp/think-time-summary.json
```

The input is a JSON array. Every request needs `session_id`, `request_id`,
`request_received_ms` and `total_time_ms`. Timing values are nonnegative
milliseconds on one shared timeline. Request IDs must be unique within a
session. Independent agent branches need distinct session IDs. For an aborted
request, set `status` to `aborted` and use its abort time for the duration.
Malformed records are rejected rather than silently joining unrelated gaps.

The tool orders arrivals and completions across all sessions. Each prediction
is scored before its actual gap updates the model. Replay updates run
synchronously for repeatable results; there is no background training queue,
network transport or live serving-policy intervention.

Use `--alpha 0.2` and `--min-samples 3` to set smoothing and warmup. Contextual
learners count training observations across sessions. For learner settings,
pass `--learner-config /absolute/path/to/settings.json`, for example:

```json
{"optimizer": "sgd", "learning_rate": 0.02, "quantile": 0.5}
```

The output records the feature schema, complete learner settings, update
counts and prediction metrics. It contains no prompts or model responses.

## Read the results

- **Mean absolute error:** average prediction error in milliseconds.
- **Within 50%:** for positive gaps, `abs(prediction - actual) <= 0.5 * actual`.
- **Coverage:** how often a prediction was available before its label arrived.
- **Signed error:** separates overestimates from underestimates.
- **Common-cohort error:** compares all predictors on the same eligible gaps.
- **All-gap error:** includes the hypothetical one-second fallback during
  warmup. It describes active forecast delivery, not a deployed learned mode.

Report coverage and cold starts alongside error. A predictor should not look
better just because it skipped difficult gaps. Separate failed and overlapping
calls from valid labels. Freeze settings before evaluation, collect independent
sessions and keep related task attempts in the same training or test group.
One repetitive session cannot establish general prediction quality.

Accurate predictions do not by themselves establish cache savings. A serving
consumer must use the hint before we can measure changes to retention,
admission, memory use or request latency.
