<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo request headers

Enable `nvidia.dynamo` to send this HTTP header with outbound model requests:

```http
x-dynamo-next-think-time: 1
```

The value is the estimated number of seconds until the session's next request.
This first version always sends one second. It keeps no session history and
requires no Dynamo library or service.

Relay runs the plugin before it sends a model request. The plugin replaces
any existing value for this header, regardless of capitalization. It leaves
the message body and other headers alone. It applies to all model destinations
in its scope, so enable it where you want to send this hint.

## Offline prediction experiments

The development replay tool compares seven ways to predict next think time
from saved request timings: fixed one second, last gap, EWMA, linear regression,
quantile regression, discounted least squares and an adaptive tree.

The target is the gap from one successful response's end to the next request
in the same session. A prediction uses only the history available when its
request arrived. The next arrival reveals the actual gap for scoring and
training.

These predictors run in the replay tool. The installed plugin still sends the
fixed one-second hint and has no prediction settings. The replay tool does not
contact Dynamo or change cache behavior, and is not included in plugin bundles.
See the [experiment guide](experiments/README.md) for input fields, commands and
measurements.

## Build and test

From the repository root, run:

```sh
uv run --locked python -m scripts.plugins run dynamo-plugin
```

The smoke test installs the bundle in an isolated Relay configuration. It
sends a chat request to a local test server and checks the header it receives.

## Enable the plugin

From the directory containing the unpacked bundle's manifest, run:

```sh
nemo-relay plugins validate ./relay-plugin.toml
nemo-relay plugins add --user ./relay-plugin.toml
nemo-relay plugins enable nvidia.dynamo
```

Follow [Relay's plugin trust instructions](../../README.md#install-and-enable-a-plugin)
for your build. The plugin starts disabled and has no extra settings.
Use `nemo-relay plugins disable nvidia.dynamo` to stop adding the header.
