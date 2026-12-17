# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cost cards price a task from its recorded token components, never from engine cache hits."""

import math
import pathlib

import pandas as pd
import pytest

from hpcagent_bench.results.observation_columns import RowKind
from hpcagent_bench.stats import cost
from tests.fresh_module import fresh


def episode_rows(fresh: float, cached: float, output: float) -> pd.DataFrame:
    """One task row and one judge row, the shape an extraction writes."""
    return pd.DataFrame(
        {
            "row_kind": [RowKind.EPISODE.text, RowKind.SUBMISSION.text],
            "tokens": [fresh + output, 5.0],
            "tokens_fresh_input": [fresh, None],
            "tokens_cached_input": [cached, None],
            "tokens_output": [output, None],
        }
    )


@pytest.mark.parametrize(
    ("card", "total"),
    [
        pytest.param("billed", 1000 + 2000 + 300, id="billed"),
        pytest.param("api-priced", 1000 + 2000 + 1500, id="api-priced"),
    ],
)
def test_priced_cards_charge_their_share_of_every_re_sent_prefix(card: str, total: float) -> None:
    """Both cards charge a tenth of every re-sent prefix; ``api-priced`` also weights output five times."""
    priced = cost.priced(episode_rows(fresh=1000.0, cached=20000.0, output=300.0), cost.resolve(card))
    assert priced["tokens"].iloc[0] == pytest.approx(total)


def test_even_the_identity_weights_refuse_a_frame_without_components() -> None:
    """``effective``'s (1, 0, 1) weights are no excuse to keep a raw ``tokens`` value: it could already be priced by
    another card, and a missing component is a re-extraction error, not a free pass."""
    frame = pd.DataFrame({"row_kind": [RowKind.EPISODE.text], "tokens": [42.0]})
    for spec in ("effective", "fresh_input=1,cached_input=0,output=1"):
        with pytest.raises(ValueError, match="re-extract"):
            cost.priced(frame, cost.resolve(spec))


def test_double_pricing_yields_the_second_cards_price() -> None:
    """A second card prices from the recorded components, so applying ``billed`` then ``effective`` yields
    ``effective``'s price (fresh + output), never the first card's tokens."""
    frame = episode_rows(fresh=1000.0, cached=20000.0, output=300.0)
    billed = cost.priced(frame, cost.resolve("billed"))
    assert billed["tokens"].iloc[0] == pytest.approx(1000 + 2000 + 300)
    effective = cost.priced(billed, cost.resolve("effective"))
    assert effective["tokens"].iloc[0] == pytest.approx(1000 + 300)
    assert effective["tokens"].iloc[1] == pytest.approx(5.0)


def test_a_card_that_needs_missing_components_refuses_instead_of_mispricing() -> None:
    frame = pd.DataFrame({"row_kind": [RowKind.EPISODE.text], "tokens": [42.0]})
    with pytest.raises(ValueError, match="re-extract"):
        cost.priced(frame, cost.resolve("billed"))


def test_garbage_in_a_component_is_refused_not_coerced_to_nan() -> None:
    """A NaN is the documented missing measurement; arbitrary text is a broken extraction."""
    frame = episode_rows(fresh=1.0, cached=1.0, output=1.0)
    frame["tokens_fresh_input"] = frame["tokens_fresh_input"].astype(object)
    frame.loc[0, "tokens_fresh_input"] = "many"
    with pytest.raises(ValueError, match="Unable to parse string"):
        cost.priced(frame, cost.resolve("billed"))


def test_a_user_file_adds_cards_and_a_bad_weight_is_refused(tmp_path: pathlib.Path) -> None:
    card = cost.resolve("fresh_input=1,cached_input=0.25,output=4")  # inline weights are a card
    assert (card.fresh_input, card.cached_input, card.output) == (1.0, 0.25, 4.0)
    good = tmp_path / "cards.yaml"
    good.write_text("kimi:\n  name: Kimi List Price\n  fresh_input: 1\n  cached_input: 0.17\n  output: 4.2\n")
    assert cost.resolve("kimi", good).output == pytest.approx(4.2)
    bad = tmp_path / "bad.yaml"
    bad.write_text("broken:\n  fresh_input: 1\n  cached_input: -1\n  output: 1\n")
    with pytest.raises(ValueError, match=r"bad\.yaml:\n  broken\.cached_input: .*greater than or equal to 0"):
        cost.resolve("broken", bad)
    with pytest.raises(ValueError, match="unknown cost model"):
        cost.resolve("no-such-card")


def test_a_missing_component_prices_the_task_as_no_measurement() -> None:
    """R7: a task row that does not state a component cannot be priced; NaN, never its raw ``tokens`` passed off as a
    billed total. The judge row keeps its own count."""
    frame = episode_rows(fresh=1.0, cached=1.0, output=1.0)
    frame.loc[0, "tokens_output"] = math.nan
    priced = cost.priced(frame, cost.resolve("billed"))
    assert math.isnan(priced["tokens"].iloc[0])
    assert priced["tokens"].iloc[1] == pytest.approx(5.0)


def card_price(card: str, fresh: float, cached: float, output: float) -> float:
    """One task's tokens under the shipped ``card``."""
    return float(cost.priced(episode_rows(fresh, cached, output), cost.resolve(card))["tokens"].iloc[0])


def test_the_fold_and_the_cards_agree_on_every_proxy(tmp_path: pathlib.Path) -> None:
    """``agent/hpcagent_agent/driver/token_cost.py`` ships stdlib-only inside the agent image and so spells its three
    readings inline; this pins them to the cards, so the two definitions cannot drift apart."""

    token_cost = fresh("token_cost")
    usage = tmp_path / "usage.jsonl"
    usage.write_text(
        '{"input": 900, "cached_input": 0, "output": 40, "reasoning": 10}\n'
        '{"input": 300, "cached_input": 900, "output": 60, "reasoning": 0}\n',
        encoding="utf-8",
    )
    row = token_cost.usage_episode_cost(usage)
    parts = (float(row["fresh_input"]), float(row["cached_input"]), float(row["output"]))
    assert row["effective"] == pytest.approx(card_price("effective", *parts))
    assert row["effective_provider"] == pytest.approx(card_price("billed", *parts))
    assert row["naive_total"] == pytest.approx(card_price("total", *parts))
