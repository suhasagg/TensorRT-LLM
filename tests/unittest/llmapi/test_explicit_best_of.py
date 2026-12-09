# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_llm.sampling_params import SamplingParams


def test_default_best_of():
    assert SamplingParams(n=1, best_of=None).best_of == 1


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_explicit_best_of(value):
    with pytest.raises(ValueError, match="cannot be less than n"):
        SamplingParams(n=1, best_of=value)


def test_valid_explicit_best_of():
    assert SamplingParams(n=1, best_of=1).best_of == 1
