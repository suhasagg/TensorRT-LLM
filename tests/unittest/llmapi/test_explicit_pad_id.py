# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from tensorrt_llm.sampling_params import SamplingParams


@pytest.mark.parametrize("pad_id", [0, 42])
def test_explicit_pad_id_survives_eos_inference(pad_id):
    params = SamplingParams(pad_id=pad_id)
    params._setup(SimpleNamespace(eos_token_id=2, pad_token_id=7), None, None)
    assert params.end_id == 2
    assert params.pad_id == pad_id


@pytest.mark.parametrize("tokenizer_pad, expected", [(7, 7), (None, 2)])
def test_missing_pad_id_uses_tokenizer_or_eos(tokenizer_pad, expected):
    params = SamplingParams()
    params._setup(SimpleNamespace(eos_token_id=2, pad_token_id=tokenizer_pad), None, None)
    assert params.end_id == 2
    assert params.pad_id == expected
