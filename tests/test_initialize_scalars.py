# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A variant's ``scalars`` block: names to numbers, an integer staying an integer, anything else refused."""

import pydantic
import pytest

from hpcagent_bench.initialize import as_scalar_map


def test_a_scalars_block_keeps_its_integers_and_an_absent_one_is_empty() -> None:
    scalars = as_scalar_map({"steps": 3, "alpha": 0.5})
    assert scalars == {"steps": 3, "alpha": 0.5}
    assert isinstance(scalars["steps"], int)
    assert as_scalar_map(None) == {}


@pytest.mark.parametrize("raw", [{"alpha": "0.5"}, {"alpha": True}, ["alpha"], 3])
def test_a_scalars_block_that_is_not_names_to_numbers_is_refused(raw: object) -> None:
    with pytest.raises(pydantic.ValidationError):
        as_scalar_map(raw)
