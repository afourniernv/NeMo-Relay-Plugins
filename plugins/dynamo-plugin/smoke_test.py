# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the actual headers received by an upstream model server."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["REPO_DIR"])
from scripts.smoke import installed_relay_gateway, json_http_fixture, post_json


def smoke(bundle: Path, relay: Path):
    response = {
        "id": "smoke",
        "object": "chat.completion",
        "created": 1,
        "model": "fixture-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "bundle-smoke-ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    request = {
        "model": "smoke-model",
        "temperature": 0,
        "messages": [{"role": "user", "content": "hello"}],
    }
    with json_http_fixture(response) as provider:
        upstream = provider.url + "/v1"
        with installed_relay_gateway(
            bundle,
            relay,
            {},
            gateway_args=("--openai-base-url", upstream),
            approve_artifact=True,
        ) as gateway:
            body = post_json(gateway.url + "/v1/chat/completions", request)
            if body["choices"][0]["message"]["content"] != "bundle-smoke-ok":
                raise AssertionError("gateway did not return the fixture response")
            [(payload, headers)] = provider.calls
            if payload["messages"] != request["messages"]:
                raise AssertionError("unexpected change to messages")
            values = headers.get_all("x-dynamo-next-think-time")
            if values != ["1"]:
                raise AssertionError(f"expected a single one-second hint, got {values!r}")


if __name__ == "__main__":
    smoke(Path(os.environ["BUNDLE_DIR"]), Path(os.environ["RELAY_BIN"]))
