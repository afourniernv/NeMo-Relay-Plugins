<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Next think time experiments

Predict the time between the end of a model response and the next request in
the same session. Send the estimate in seconds through
`x-dynamo-next-think-time`.

Bryan's fixed one-second hint is the control. Start by testing whether a simple
predictor improves on it. Callan's simulation results suggest that predictions
within roughly 50% of the actual gap might be useful. That is a hypothesis to
test, not a guarantee that accurate predictions improve cache use.

## What happens each request

```text
Request N arrives with a stable session ID
    -> Measure the gap after response N-1, if its completion is known
    -> Score the prediction saved for that gap
    -> Update the session's gap statistics
    -> Predict the gap AFTER response N, using history available now
    -> Send the hint with request N
    -> Forward the response without changing or buffering its contents
    -> Record successful completion, or discard an aborted observation
    -> Wait for request N+1 to reveal the actual gap
```

The prediction is made before response N exists. Its tool calls and finish
reason cannot be inputs to that prediction. A later version could predict
them, but using their actual values in this experiment would give the
predictor information it did not have when it sent the hint.

Live gaps are measured at Relay's execution boundary: successful response
completion to the next upstream request. Transport and Relay processing can
make this differ from the gap measured inside Dynamo. Streaming completion
means the stream ended successfully, not that its first chunk arrived.

Prediction marks separate the new forecast from the previous forecast and its
observed gap. A previous-call ID links that observation to the earlier hint.
In shadow mode, forecast error measures the learned estimate; the delivered
header is still the fixed control.

## First comparison

| Variant | Prediction | Purpose |
| --- | --- | --- |
| Fixed | One second | Preserve Bryan's control. |
| Last gap | The session's latest valid gap | Check whether recent timing repeats. |
| EWMA | `estimate += 0.2 * (actual_gap - estimate)` | Smooth recent gaps without keeping a trace in memory. |
| Linear | Huber regression on log1p seconds | First shared feature-based learner. |
| Quantile | Linear pinball regression on log1p seconds | Test the median or a selected percentile. |
| RLS | Discounted recursive ridge least squares | Adapt a small linear model without gradient-step tuning. |
| Adaptive tree | Bounded histogram tree with loss-drift resets | Test nonlinear relationships with bounded state. |

EWMA means exponentially weighted moving average. Each new gap changes the
estimate a little; older gaps gradually matter less. The coefficient is fixed
before a run. This is a small online learner, with no LLM training step.

Learned variants require enough valid observations. Until then, or when a
stable session ID is missing, they use the fixed fallback and report that it
was a fallback. Shadow mode records learned predictions while continuing to
send the fixed hint. Enabling learned hints is a separate comparison.

## What to measure

- **Within 50%:** for positive gaps, `abs(prediction - actual) <= 0.5 * actual`.
- **Mean absolute error:** the average error in seconds.
- **Coverage:** how often a learned prediction was available, separate from
  the fixed fallback.
- **Overestimates and underestimates:** report both; they may affect cache
  retention differently.
- **Plugin overhead:** measure separately from model generation and tool time.

Compare methods on the same eligible gaps. A method that predicts only a few
easy gaps should not appear better simply because it skipped the others.
Report cold starts, overlapping calls, failures and expired sessions separately.

The final request has no observed next gap. Do not label it zero. Similarly,
timeouts and discarded state are missing observations. Concurrent calls with
one session ID do not have an unambiguous serial gap, so the initial experiment
skips those observations. Subagents need distinct session IDs when they run
independently.

## Replay saved request timings

From the repository root:

```sh
cargo +1.96.1 run --locked --release \
  --manifest-path plugins/dynamo-plugin/Cargo.toml \
  --bin think_time_replay -- \
  --input /absolute/path/to/dynamo-traces.json \
  --output /absolute/path/to/summary.json
```

The input is a JSON array of completed request records. Each record includes
`session_id`, `request_id`, `request_received_ms` and `total_time_ms`. The replay
orders arrivals and completions across sessions and uses the same predictor
code as the plugin. Results contain timing summaries, not prompts or responses.
Replay applies updates synchronously for repeatable results. It does not
simulate the live training queue, snapshot delay or dropped samples under load.

Replay compares all seven modes. The summary records the full learner
configuration, feature schema, model update counts and capped training targets.
To change settings, add `--learner-config /absolute/path/to/settings.json`.
That JSON object contains the fields inside the plugin's `learner` object,
without the outer `learner` key. For example:

```json
{"optimizer": "sgd", "learning_rate": 0.02, "quantile": 0.5}
```

Scores include forecasts available on the same common cohort, each model's
available forecasts, and hypothetical active hints with the one-second
fallback included. The latter assumes `shadow = false`; it does not describe
the default shadow-mode headers. Evaluation retains issued forecasts through
live state expiry and eviction, so long gaps remain in the denominator.

Our first saved trace contains one session from the cancelled B200/Frontier
smoke run. It is repetitive and useful for checking event ordering. It cannot
establish general prediction quality or task success. Keep raw traces and run
outputs outside the source tree.

The first replay on December 18, 2026 used 119 completed requests, yielding
118 observed gaps. After three warmup gaps, all methods were compared on the
same 115 gaps:

| Variant | Mean absolute error | Within 50% |
| --- | --- | --- |
| Fixed one second | 478 ms | 107/115 (93.0%) |
| Last gap | 456 ms | 96/115 (83.5%) |
| EWMA, alpha 0.2 | 501 ms | 97/115 (84.3%) |

EWMA did not improve this trace. Last gap reduced average absolute error
slightly but met the relative tolerance less often. These are correlated
observations from one session, with no held-out sessions or cache-policy
intervention.

## From prediction to cache benefit

First verify the header, lifecycle timing and prediction scores. Then collect
several independent sessions and compare the predictors with settings fixed
before evaluation. Hold out sessions when tuning settings.

The handoff to Callan is the development plugin, its configuration, predictions
paired with observed gaps, and the evaluation summary. His simulator or a
compatible serving implementation must consume the hint to test retention,
memory use and request latency. Sending a header alone does not keep KV cache
resident or move it between memory tiers.

Thompson sampling is a possible later policy for choosing actions from
feedback. It needs supported actions and a measured reward. The first
experiment only predicts the gap; it does not choose retention actions.
