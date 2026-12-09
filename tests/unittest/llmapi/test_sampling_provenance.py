# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tensorrt_llm.sampling_params import SamplingParams


def test_sampling_provenance_previews_without_mutation():
    params = SamplingParams(temperature=0.0)
    snapshot = params.sampling_provenance({"temperature": 0.7, "top_p": 0.9})
    assert snapshot["mode"] == "greedy"
    assert snapshot["fields"]["temperature"] == {"value": 0.0, "origin": "request"}
    assert snapshot["fields"]["top_p"] == {"value": 0.9, "origin": "checkpoint"}
    assert params.top_p is None
    assert json.loads(json.dumps(snapshot)) == snapshot


def test_serving_provided_field_wins_and_null_does_not_override():
    params = SamplingParams(temperature=0.7, top_p=0.8)
    params._set_request_provided_fields(["top_p"])
    snapshot = params.sampling_provenance({"temperature": 0.3, "top_p": 0.1, "min_p": None})
    assert snapshot["fields"]["temperature"] == {"value": 0.3, "origin": "checkpoint"}
    assert snapshot["fields"]["top_p"] == {"value": 0.8, "origin": "request"}
    assert snapshot["fields"]["min_p"]["origin"] == "unset_or_default"
    assert params.temperature == 0.7


def test_invalid_checkpoint_default_is_rejected():
    with pytest.raises(ValueError, match="top_p"):
        SamplingParams().sampling_provenance({"top_p": 2.0})
