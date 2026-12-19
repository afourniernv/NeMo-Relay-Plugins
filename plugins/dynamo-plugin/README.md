<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo next think time

This Relay plugin sends `x-dynamo-next-think-time` with outbound model
requests. The value estimates the number of seconds from the end of this
response to the session's next request.

The default is Bryan's fixed one-second hint:

```http
x-dynamo-next-think-time: 1
```

The experimental modes run inside Relay. The four contextual learners share
learning across sessions. They use eight timing-history features captured
before dispatch. No Dynamo Rust dependency or separate prediction server is
required.

| Mode | What it does |
| --- | --- |
| `fixed` | Always sends one second; the default control. |
| `last_gap` | Repeats this session's latest gap. |
| `ewma` | Smooths this session's recent gaps with an exponentially weighted average. |
| `linear` | Learns a linear relationship with Huber loss, which limits outlier gradients. |
| `quantile` | Learns a selected percentile using pinball loss; the default is the median. |
| `rls` | Updates discounted least-squares statistics with a fixed ridge prior. |
| `adaptive_tree` | Uses a bounded histogram tree with drift detection. |

## Configuration

Set these fields in the registered plugin's configuration:

```toml
mode = "linear"
shadow = true
min_samples = 3
training_queue_capacity = 128

[learner]
optimizer = "adagrad"
learning_rate = 0.05
```

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `"fixed"` | One of the seven modes above. |
| `shadow` | `true` | Keep sending one second while recording learned predictions. |
| `alpha` | `0.2` | How much each new gap changes the EWMA estimate; greater than zero and at most one. |
| `min_samples` | `3` | Valid gaps required before using a learned prediction. Contextual learners count samples across sessions. |
| `training_queue_capacity` | `128` | Maximum contextual training jobs, including the running job; 1–65,536. Full queues skip the new sample. |
| `learner` | See schema | Optimizer and model settings in [config.schema.json](config.schema.json). |

With `shadow = false`, learned modes send their prediction once enough
observations exist. Otherwise they send the one-second fallback. Diagnostic
records distinguish a learned prediction from the delivered hint.

The contextual learners predict `log1p(gap_seconds)` and convert the result
back to seconds. This is a typical gap, not an arithmetic expected duration.
`learner.max_target_seconds` caps training targets and predictions at 86,400
seconds by default. Evaluation keeps the actual gap and records capped
training updates. A target cap is different from an unobserved or expired gap.

The eight features are a bias, a history-available flag, last gap, gap EWMA,
gap sample count, turn count, session age and previous response duration.
Counts and times use fixed bounded log transforms. Each request keeps its
own feature vector until the next arrival reveals its label. Current response
length and tool calls are not used as future information.

The least-squares implementation replenishes a fixed prior while forgetting
old observations. It solves an eight-feature system with Cholesky
factorization; updates cost O(d³). The tree uses eight bins per feature,
Hoeffding-style split decisions and Page–Hinkley loss resets. Its maximum
depth is four, or 31 nodes. It is an experimental variant, not River's full
ADWIN-based HATR algorithm.

Learning uses the resolved `x-dynamo-session-id` on Relay's outbound request.
For raw HTTP gateway clients, use `x-nemo-relay-session-id` to identify the
session to Relay; Relay can replace an incoming Dynamo ID with its own scope
ID. Independent sessions or concurrent branches need distinct session IDs.
Missing or ambiguous outbound IDs use the fixed fallback. Overlapping calls,
aborted streams and expired state do not create made-up gap measurements.
Session state is kept in memory for at most
4,096 sessions, with a 24-hour idle timeout. Restarting Relay resets session
state and the pooled models.
An explicit `x-dynamo-session-final: true` clears the session immediately;
this first version discards its pending gap and does not learn from that call.
Ending one session does not erase the contextual model's pooled learning.

Session bookkeeping stays synchronous so arrivals, completions and gap labels
remain ordered. Contextual training uses one background worker owned by the
Relay component. Requests read an immutable copy of the last completed model;
they do not wait for training. Each forecast records that copy's sample count
as its model version.

The queue limit includes the running update. A full queue skips the new
training sample without delaying inference or losing session bookkeeping.
Diagnostic marks report queued, applied, rejected and discarded samples,
queue pressure, worker health and snapshot age. The worker publishes only
completed updates. Shutdown discards waiting work and leaves no detached
training thread. Fixed, last-gap and EWMA modes need no background worker.
Kernel timings alone do not measure Relay contention or serving capacity.

## Adding or swapping a learner

The predictor stores `Box<dyn OnlineLearner>`. Each contextual model implements
the same interface in [learners/mod.rs](src/learners/mod.rs):

```rust
trait OnlineLearner: Send + Sync + std::fmt::Debug + 'static {
    fn predict(&self, features: &Features) -> f64;
    fn learn(&mut self, features: &Features, target: f64);
    fn samples(&self) -> u64;
    fn snapshot(&self) -> Arc<dyn PredictionModel>;
    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome;
}
```

Predictions and training targets use `log1p(seconds)`. `samples()` counts
accepted labels cumulatively. Prediction is read-only; the predictor supplies
the earlier request's saved features only when its target becomes observable.
It also enforces the configured prediction cap and falls back on invalid output.
`snapshot()` returns a frozen predictor with `predict()` and `samples()`.
The default `update()` learns immediately; the live trainer overrides it to
enqueue a label and report whether it was accepted. A queued update is not
reported as an already-applied model change.

To switch an existing model, change `mode` in the plugin configuration. To add
a model, implement the trait, register its name and settings, and add its
constructor to `build_learner`. Session tracking and header delivery use the
trait directly. Rust experiments can inject a model through
`ThinkTimePredictor::with_learner(config, Some(Box::new(model)))`.

The plugin replaces existing think-time headers regardless of capitalization.
It preserves the request body, other headers and response chunks. It applies
to every model destination in its scope, so enable it where you want to send
the hint. A compatible serving system must consume the hint; this plugin
does not itself retain, offload or delete KV cache.

See the [experiment notes](experiments/README.md) for the prediction timing,
formulas, replay command and evaluation measures.

## Build and test

From the repository root, run:

```sh
RUSTUP_TOOLCHAIN=1.96.1 uv run --locked python -m scripts.plugins run dynamo-plugin
```

This builds and tests the Rust plugin in release mode, packages it, and loads
the bundle into an isolated Relay gateway for an upstream header smoke test.
It tests the current machine's platform; it does not publish a release.

## Enable the plugin

From the directory containing the unpacked bundle's manifest, run:

```sh
nemo-relay plugins validate ./relay-plugin.toml
nemo-relay plugins add --user ./relay-plugin.toml
nemo-relay plugins enable nvidia.dynamo
```

Follow [Relay's plugin trust instructions](../../README.md#install-and-enable-a-plugin)
for your build. The plugin starts disabled.
Use `nemo-relay plugins disable nvidia.dynamo` to stop adding the header.
