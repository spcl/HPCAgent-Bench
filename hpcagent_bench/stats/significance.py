# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The test registry: every statistical test is a named, versioned entry (five registries: paired, proportion,
paired-proportion, correction, timing; ``docs/measurement_statistics.md#the-test-registry``) reached only through
:func:`paired`, :func:`proportion`, ... Unknown names raise; numpy/scipy are imported lazily (the judge imports
this)."""

import dataclasses
import enum
import functools
import math
import pathlib
import types
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from hpcagent_agent.coded import Coded
from pydantic import BaseModel, ConfigDict, JsonValue

from hpcagent_bench import config, config_codes
from hpcagent_bench.registry import Kind, RegistryError

if TYPE_CHECKING:
    from hpcagent_bench.stats.summary import FloatArray

__all__ = [
    "CORRECTIONS",
    "DEFAULT_RATE_EQUIVALENCE",
    "DETECTABLE_POWER",
    "PAIRED_PROPORTION_TESTS",
    "PAIRED_TESTS",
    "PROPORTION_TESTS",
    "RATE_EQUIVALENCE_TESTS",
    "TIMING_TESTS",
    "Conclusion",
    "Configured",
    "Correction",
    "Discordant",
    "Equivalence",
    "Finding",
    "Leg",
    "PairedProportionTest",
    "PairedTest",
    "ProportionTest",
    "RateEquivalenceTest",
    "Registered",
    "Result",
    "Side",
    "SolveCount",
    "Stratum",
    "TimingTest",
    "Verdict",
    "conclusions",
    "configured",
    "correct",
    "correction",
    "detectable",
    "equivalence",
    "families",
    "level",
    "named",
    "paired",
    "paired_proportion",
    "paired_proportion_test",
    "paired_test",
    "proportion",
    "proportion_test",
    "rate_equivalence",
    "rate_equivalence_test",
    "rate_interval",
    "rate_pvalue",
    "scoped",
    "settings",
    "settings_mismatch",
    "stratified_mannwhitney",
    "tango_equivalence",
    "timing",
    "timing_test",
    "two_sample",
    "variance_components",
    "verdicts",
    "write_settings",
]


@dataclasses.dataclass(frozen=True, slots=True)
class Result:
    """What every registered test returns: the effect it is about, its own statistic, its p value and the
    interval around the effect (NaN ends when the test gives none), over ``n`` values. ``method`` is the
    variant that ran (``sign-flip-exact``, ``underpowered``, ...); ``name`` and ``version`` are the
    registry's, stamped by the call, never by the test."""

    estimate: float
    statistic: float
    pvalue: float
    low: float
    high: float
    n: int
    method: str
    name: str = ""
    version: str = ""

    @property
    def label(self) -> str:
        """``name vVERSION``: what a table prints beside the p value."""
        return f"{self.name} v{self.version}"


class SolveCount(NamedTuple):
    """How many of a setup's graded runs solved."""

    solved: int
    runs: int


class Discordant(NamedTuple):
    """The kernels of a paired comparison that exactly one setup solved; the ones both or neither solved carry
    no information about a difference."""

    only_left: int
    only_right: int


class Side(Coded):
    """The alternative a two-sample test looks at; :attr:`~hpcagent_agent.coded.Coded.text` is scipy's
    ``alternative``."""

    SEPARATOR = enum.nonmember("-")

    LESS = enum.auto()  # the first sample (the candidate) faster
    GREATER = enum.auto()  # the first sample slower
    TWO_SIDED = enum.auto()


#: ``(log_ratios, alpha) -> Result``: finite log ratios, one per kernel.
PairedTest = Callable[["FloatArray", float], Result]
#: ``(left, right) -> Result`` on two setups' solve counts.
ProportionTest = Callable[[SolveCount, SolveCount], Result]
#: ``(discordant) -> Result`` on the kernels exactly one setup solved.
PairedProportionTest = Callable[[Discordant], Result]
#: Finite p values of one family -> their adjusted values, in input order.
Correction = Callable[[Sequence[float]], list[float]]
#: ``(first, second, side) -> Result`` on two independent samples.
TimingTest = Callable[[Sequence[float], Sequence[float], Side], Result]
#: ``(discordant, n, margin, alpha) -> Equivalence``: TOST on two setups' solve rates over the ``n`` kernels both ran.
RateEquivalenceTest = Callable[[Discordant, int, float, float], "Equivalence"]


@dataclasses.dataclass(frozen=True, slots=True)
class Registered[F]:
    """One registry entry: the name configuration picks it by, its version, and the test."""

    name: str
    version: str
    run: F


PAIRED_TESTS: Kind[Registered[PairedTest]] = Kind("paired test")
PROPORTION_TESTS: Kind[Registered[ProportionTest]] = Kind("proportion test")
PAIRED_PROPORTION_TESTS: Kind[Registered[PairedProportionTest]] = Kind("paired proportion test")
CORRECTIONS: Kind[Registered[Correction]] = Kind("correction")
TIMING_TESTS: Kind[Registered[TimingTest]] = Kind("timing test")
RATE_EQUIVALENCE_TESTS: Kind[Registered[RateEquivalenceTest]] = Kind("rate equivalence test")


def registrar[F](kind: Kind[Registered[F]]) -> Callable[..., Callable[[F], F]]:
    """The decorator of ``kind``: ``@decorator(name, version="1")`` registers the function unchanged."""

    def decorator(name: str, *, version: str = "1") -> Callable[[F], F]:
        def apply(run: F) -> F:
            kind.add(name, Registered(name, version, run), slotted=False)
            return run

        return apply

    return decorator


paired_test = registrar(PAIRED_TESTS)
proportion_test = registrar(PROPORTION_TESTS)
paired_proportion_test = registrar(PAIRED_PROPORTION_TESTS)
correction = registrar(CORRECTIONS)
timing_test = registrar(TIMING_TESTS)
rate_equivalence_test = registrar(RATE_EQUIVALENCE_TESTS)

#: The solve-rate equivalence test a comparison runs unless it names another.
DEFAULT_RATE_EQUIVALENCE = "tango-score"


def named[F](kind: Kind[Registered[F]], name: str) -> Registered[F]:
    """The entry of ``kind`` registered as ``name``, or raise listing every registered name."""
    entry = kind.entries.get(name)
    if entry is None:
        raise RegistryError(f"unknown {kind.name} {name!r}; registered: {', '.join(kind.keys())}")
    return entry


@dataclasses.dataclass(frozen=True, slots=True)
class Configured:
    """The reporting tests the configuration names, each resolved. The timing test is not here: the grading
    protocol names it."""

    paired: Registered[PairedTest]
    proportion: Registered[ProportionTest]
    paired_proportion: Registered[PairedProportionTest]
    correction: Registered[Correction]
    two_sample: Registered[TimingTest]


def configured() -> Configured:
    """Every configured test, resolved; raises on the first unknown name, listing what is registered."""
    statistics = config.current().statistics
    return Configured(
        named(PAIRED_TESTS, statistics.paired_test),
        named(PROPORTION_TESTS, statistics.proportion_test),
        named(PAIRED_PROPORTION_TESTS, statistics.paired_proportion_test),
        named(CORRECTIONS, statistics.correction),
        named(TIMING_TESTS, statistics.two_sample_test),
    )


#: Power the minimum detectable effect is stated at (:func:`detectable`).
DETECTABLE_POWER = 0.8


def level(alpha: float | None = None) -> float:
    """``alpha``, else ``statistics.alpha``: the level every reported test is read at."""
    from hpcagent_bench.stats import summary

    return summary.default_alpha() if alpha is None else alpha


def families(legs: Sequence[object]) -> list[list[int]]:
    """The indices of each correction family among tests labelled by ``legs``, as ``statistics.correction_family``
    defines them: one family of every test (``family``), or one per leg (``family-leg``), in first-seen order."""
    each_leg = config.current().statistics.correction_family is config_codes.CorrectionFamily.FAMILY_LEG
    groups: dict[object, list[int]] = {}
    for index, leg in enumerate(legs):
        groups.setdefault(leg if each_leg else None, []).append(index)
    return list(groups.values())


def scoped[T](legs: Sequence[object], values: Sequence[float], adjust: Callable[[list[float]], list[T]]) -> list[T]:
    """``adjust`` (a correction over one family's values) run once per family of :func:`families`, results in
    input order."""
    out: dict[int, T] = {}
    for indices in families(legs):
        out.update(zip(indices, adjust([values[i] for i in indices]), strict=True))
    return [out[index] for index in range(len(values))]


class SettingsSidecar(BaseModel):
    """``<table stem>.settings.json``: the settings a table rests on. The producer's own choices (``used`` of
    :func:`settings`) ride along as extra keys."""

    model_config = ConfigDict(extra="allow", frozen=True)

    statistics: dict[str, JsonValue]
    plotting: dict[str, JsonValue]
    budgets: dict[str, JsonValue]
    tests: dict[str, str]
    interval_level: float
    equivalence_interval_level: float
    detectable_effect: str


def settings(**used: object) -> SettingsSidecar:
    """Every setting a paired comparison's tables rest on: the ``statistics`` and ``budgets`` keys, each
    configured test's registered name and version, the equivalence test's interval, and ``used`` (the caller's
    own: cost card, kernel policy, score rule)."""
    current = config.current()
    tests = configured()
    rate = named(RATE_EQUIVALENCE_TESTS, DEFAULT_RATE_EQUIVALENCE)
    alpha = current.statistics.alpha
    return SettingsSidecar(
        statistics=current.statistics.model_dump(mode="json"),
        plotting=current.plotting.model_dump(mode="json"),
        budgets=current.budgets.model_dump(mode="json"),
        tests={
            "paired": f"{tests.paired.name} v{tests.paired.version}",
            "proportion": f"{tests.proportion.name} v{tests.proportion.version}",
            "paired_proportion": f"{tests.paired_proportion.name} v{tests.paired_proportion.version}",
            "correction": f"{tests.correction.name} v{tests.correction.version}",
            "two_sample": f"{tests.two_sample.name} v{tests.two_sample.version}",
            "rate_equivalence": f"{rate.name} v{rate.version}",
        },
        interval_level=1.0 - alpha,
        equivalence_interval_level=1.0 - 2.0 * alpha,
        detectable_effect="two-sided paired t at alpha, noncentral t (significance.detectable)",
        **used,
    )


def settings_mismatch(table: pathlib.Path) -> list[str]:
    """How the ``statistics``, ``plotting`` and ``budgets`` sections the sidecar of ``table`` records
    (:func:`write_settings`) differ from the current ones, one line per key; ``["no <sidecar>"]`` when it has none."""
    sidecar = table.with_suffix(".settings.json")
    if not sidecar.is_file():
        return [f"no {sidecar.name}"]
    stated = SettingsSidecar.model_validate_json(sidecar.read_text(encoding="utf-8"))
    now = config.current()
    current = {
        "statistics": now.statistics.model_dump(mode="json"),
        "plotting": now.plotting.model_dump(mode="json"),
        "budgets": now.budgets.model_dump(mode="json"),
    }
    recorded = {"statistics": stated.statistics, "plotting": stated.plotting, "budgets": stated.budgets}
    return [
        f"{section}.{key}: {recorded[section].get(key)!r} there, {value!r} here"
        for section in recorded
        for key, value in current[section].items()
        if recorded[section].get(key) != value
    ]


def write_settings(table: pathlib.Path, **used: object) -> pathlib.Path:
    """:func:`settings` as ``<table stem>.settings.json`` beside ``table``; returns its path."""
    sidecar = table.with_suffix(".settings.json")
    sidecar.write_text(settings(**used).model_dump_json(indent=2) + "\n", encoding="utf-8")
    return sidecar


def stamped[F](entry: Registered[F], result: Result) -> Result:
    """``result`` carrying ``entry``'s name and version."""
    return dataclasses.replace(result, name=entry.name, version=entry.version)


def paired(
    log_ratios: "Sequence[float] | FloatArray", *, alpha: float | None = None, test: str | None = None
) -> Result:
    """The paired comparison of per-kernel ``log_ratios`` under ``test`` (default: the configured one), its interval
    at ``1 - alpha`` (default ``statistics.alpha``). Non-finite entries are dropped first: they are missing
    kernels, not changes."""
    import numpy as np  # heavy dependency deferred: see the module docstring

    entry = named(PAIRED_TESTS, test) if test is not None else configured().paired
    x = np.asarray(log_ratios, dtype=np.float64)
    return stamped(entry, entry.run(x[np.isfinite(x)], level(alpha)))


def proportion(left: SolveCount, right: SolveCount, *, test: str | None = None) -> Result:
    """``left`` against ``right`` on their solve counts under ``test`` (default: the configured one)."""
    entry = named(PROPORTION_TESTS, test) if test is not None else configured().proportion
    if left.runs == 0 or right.runs == 0:
        return stamped(entry, Result(math.nan, math.nan, math.nan, math.nan, math.nan, 0, "degenerate"))
    return stamped(entry, entry.run(left, right))


def paired_proportion(pairs: Discordant, *, test: str | None = None) -> Result:
    """The change in kernels solved, on the discordant kernels ``pairs``, under ``test`` (default: the
    configured one)."""
    entry = named(PAIRED_PROPORTION_TESTS, test) if test is not None else configured().paired_proportion
    return stamped(entry, entry.run(pairs))


def correct(pvalues: Sequence[float], *, test: str | None = None) -> list[float]:
    """``pvalues`` adjusted for multiplicity by ``test`` (default: ``statistics.correction``), in input order.
    A non-finite p is a test never performed: it stays NaN and does not count toward the family size."""
    entry = named(CORRECTIONS, test) if test is not None else configured().correction
    tested = [index for index, value in enumerate(pvalues) if math.isfinite(value)]
    out = [math.nan] * len(pvalues)
    for index, adjusted in zip(tested, entry.run([pvalues[i] for i in tested]), strict=True):
        out[index] = adjusted
    return out


class Finding(Coded):
    """What a verdict column says; :attr:`~hpcagent_agent.coded.Coded.text` is what a table prints. No test is
    not "no effect", so this is not a boolean."""

    SEPARATOR = enum.nonmember("-")

    SIGNIFICANT = enum.auto()
    NOT_SIGNIFICANT = enum.auto()
    #: Too few pairs for any test: no p, and no member of the family.
    UNDERPOWERED = enum.auto()


class Leg(Coded):
    """Which measure one row of a paired setup comparison tests; spelled in the family CSV's ``leg`` column
    (``statistics/paired_setups.py``)."""

    SPEEDUP = enum.auto()
    TOKENS = enum.auto()


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """One test's outcome after its family's correction. Only ``finding`` is a claim; ``pvalue`` is raw and
    ``adjusted`` corrected, both NaN when no test was performed; ``correction`` names the correction."""

    pvalue: float
    adjusted: float
    finding: Finding
    correction: str


def verdicts(pvalues: Sequence[float], *, alpha: float | None = None, test: str | None = None) -> list[Verdict]:
    """The verdicts of one declared family, in input order, at ``alpha`` (default ``statistics.alpha``) after the
    correction ``test`` (default: ``statistics.correction``). A non-finite p does not enter the family and reads
    :attr:`Finding.UNDERPOWERED`."""
    entry = named(CORRECTIONS, test) if test is not None else configured().correction
    alpha = level(alpha)
    return [
        Verdict(
            value,
            adjusted,
            Finding.UNDERPOWERED
            if not math.isfinite(adjusted)
            else Finding.SIGNIFICANT
            if adjusted < alpha
            else Finding.NOT_SIGNIFICANT,
            entry.name,
        )
        for value, adjusted in zip(pvalues, correct(pvalues, test=entry.name), strict=True)
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class Equivalence:
    """A two-one-sided-tests (TOST) equivalence test of the mean log ratio against ``[-margin, +margin]``.
    ``pvalue`` is the larger of the two one-sided p values (the intersection-union test, so the two sides need
    no correction against each other); ``low`` and ``high`` are the ``1 - 2 alpha`` interval of the same paired
    test, inside the margin exactly when ``pvalue < alpha`` up to the interval's bisection tolerance. All NaN
    when the paired test refused (``method`` says why), which is never evidence of equivalence."""

    pvalue: float
    low: float
    high: float
    margin: float
    n: int
    method: str
    name: str = ""
    version: str = ""


def one_sided(two_sided: float, favourable: bool) -> float:
    """The one-sided p behind a symmetric two-sided one: half of it when the estimate lies on the alternative's
    side, else its complement. The sign-flip null is symmetric about 0, so this is that test's own one-sided p:
    exactly when every sign vector is enumerated, within ``1 / (2 * draws)`` when they are sampled."""
    return two_sided / 2.0 if favourable else 1.0 - two_sided / 2.0


def equivalence(
    log_ratios: "Sequence[float] | FloatArray",
    *,
    margin: float | None = None,
    alpha: float | None = None,
    test: str | None = None,
) -> Equivalence:
    """Is the geomean ratio inside ``[1 / margin, margin]``? TOST on per-kernel ``log_ratios`` with the paired
    test ``test`` (default: the configured one), so equivalence and difference are judged by one machinery:
    the data are shifted to each end of the margin and the paired test's p there is read one-sided.

    ``margin`` is a RATIO above 1 (default ``statistics.equivalence_margin``) and must be fixed before the data
    are seen. Non-finite entries are dropped first, as :func:`paired` does. A refused paired test (too few
    pairs, no spread) gives no equivalence p: an untested comparison stays inconclusive. ``alpha`` (default
    ``statistics.alpha``) is each one-sided test's level, so the interval reported is ``1 - 2 alpha`` (90%)."""
    import numpy as np  # heavy dependency deferred: see the module docstring

    alpha = level(alpha)
    ratio = config.current().statistics.equivalence_margin if margin is None else margin
    if not math.isfinite(ratio) or ratio <= 1.0:
        raise ValueError(f"an equivalence margin is a ratio above 1 (1.2 reads [1/1.2, 1.2]); got {ratio!r}")
    bound = math.log(ratio)
    entry = named(PAIRED_TESTS, test) if test is not None else configured().paired
    x = np.asarray(log_ratios, dtype=np.float64)
    x = x[np.isfinite(x)]
    interval = entry.run(x, 2.0 * alpha)
    if not math.isfinite(interval.pvalue):
        return Equivalence(math.nan, math.nan, math.nan, bound, interval.n, interval.method, entry.name, entry.version)
    # H0 "mean <= -bound" is rejected by a mean far enough ABOVE -bound, H0 "mean >= +bound" by one far enough below.
    above_lower = one_sided(entry.run(x + bound, alpha).pvalue, interval.estimate > -bound)
    below_upper = one_sided(entry.run(x - bound, alpha).pvalue, interval.estimate < bound)
    return Equivalence(
        max(above_lower, below_upper),
        interval.low,
        interval.high,
        bound,
        interval.n,
        f"tost-{interval.method}",
        entry.name,
        entry.version,
    )


def tango_score(pairs: Discordant, n: int, delta: float) -> float:
    """Tango's (1998) score statistic of H0 "solve rate of left minus that of right is ``delta``" on ``n`` paired
    kernels, the variance taken at the maximum-likelihood discordant rate under H0. Falls as ``delta`` rises. A NaN score
    (a NaN ``delta``) raises: scipy's tails return NaN for it, and a NaN p reads as no test performed."""
    spread = pairs.only_left + pairs.only_right
    linear = (2 * n - pairs.only_left + pairs.only_right) * delta - spread
    # the discriminant is never negative in exact arithmetic; rounding can take it a hair below 0 near its root
    discriminant = max(0.0, linear * linear + 8 * n * pairs.only_right * delta * (1.0 - delta))
    constrained = (math.sqrt(discriminant) - linear) / (4 * n)
    score = (pairs.only_left - pairs.only_right - n * delta) / math.sqrt(
        n * (2.0 * constrained + delta * (1.0 - delta))
    )
    if math.isnan(score):
        raise ValueError(f"the Tango score is NaN for {pairs!r} on {n} kernels at delta {delta!r}")
    return score


def rate_interval(pairs: Discordant, n: int, alpha: float) -> tuple[float, float]:
    """The ``1 - alpha`` interval of the difference of two solve rates on ``n`` paired kernels that inverts
    :func:`tango_score`: every ``delta`` in (-1, 1) whose two-sided score test is not rejected, ends found by
    bisection (the score falls as ``delta`` rises, so they form one interval). ``alpha`` outside (0, 1) raises:
    scipy's quantile returns inf or NaN for it."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"need 0 < alpha < 1; got alpha {alpha!r}")
    critical = float(scipy_stats().norm.isf(alpha / 2.0))
    observed = pairs.only_left - pairs.only_right

    def score(delta: float) -> float:
        # 0 where delta is the observed difference: without discordant kernels the variance there is 0 as well
        return 0.0 if observed == n * delta else tango_score(pairs, n, delta)

    def edge(target: float) -> float:
        # the delta where the score crosses ``target``, inside the open interval the score is defined on
        low, high = -1.0 + 1e-12, 1.0 - 1e-12
        for _ in range(60):
            middle = (low + high) / 2.0
            low, high = (middle, high) if score(middle) > target else (low, middle)
        return (low + high) / 2.0

    return edge(critical), edge(-critical)


def rate_pvalue(pairs: Discordant, n: int) -> float:
    """The two-sided p of no change in solve rate, by the :func:`tango_score` test :func:`rate_interval` inverts: below
    ``alpha`` exactly when 0 lies outside that interval (at no change, the asymptotic McNemar test)."""
    if pairs.only_left == pairs.only_right:
        return 1.0
    return 2.0 * float(scipy_stats().norm.sf(abs(tango_score(pairs, n, 0.0))))


def rate_equivalence(
    pairs: Discordant, n: int, *, margin: float, alpha: float | None = None, test: str = DEFAULT_RATE_EQUIVALENCE
) -> Equivalence:
    """Is the difference of two setups' solve rates over the ``n`` kernels both ran inside ``[-margin, +margin]``?
    The registered ``@rate_equivalence_test`` ``test`` decides, at ``alpha`` (default ``statistics.alpha``);
    ``margin`` is a difference of PROPORTIONS in (0, 1), fixed before the data are seen. No kernels, no test."""
    if not 0.0 < margin < 1.0:
        raise ValueError(f"a solve-rate equivalence margin is a difference of proportions in (0, 1); got {margin!r}")
    entry = named(RATE_EQUIVALENCE_TESTS, test)
    if n == 0:
        return Equivalence(math.nan, math.nan, math.nan, margin, 0, "degenerate", entry.name, entry.version)
    found = entry.run(pairs, n, margin, level(alpha))
    return dataclasses.replace(found, name=entry.name, version=entry.version)


@rate_equivalence_test("tango-score")
def tango_equivalence(pairs: Discordant, n: int, margin: float, alpha: float) -> Equivalence:
    """TOST with :func:`tango_score` at each end (asymptotic, unlike the exact McNemar test of a difference); ``low``
    and ``high`` are the ``1 - 2 alpha`` interval that inverts the same score (:func:`rate_interval`), inside the
    margin exactly when ``pvalue < alpha``."""
    above_lower = float(scipy_stats().norm.sf(tango_score(pairs, n, -margin)))
    below_upper = float(scipy_stats().norm.sf(-tango_score(pairs, n, margin)))
    low, high = rate_interval(pairs, n, 2.0 * alpha)
    return Equivalence(max(above_lower, below_upper), low, high, margin, n, "tost-tango-score")


def variance_components(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> tuple[float, float]:
    """``(within, between)`` standard deviations behind a paired log ratio whose two sides hold REPEATED episodes:
    ``left[k]`` and ``right[k]`` are kernel ``k``'s per-episode logs. ``within`` is the pooled run-to-run spread of
    one setup on one kernel; ``between`` the kernel-to-kernel spread of the true log ratio, by moments: the
    variance of the per-kernel difference of means less the share run-to-run noise puts into it (floored at 0).
    Kernels with no episode on a side are left out. NaN where the data cannot tell: ``within`` without any
    repeated cell, ``between`` without it or with under two kernels."""
    cells = [(a, b) for a, b in zip(left, right, strict=True) if a and b]
    freedom = sum(len(cell) - 1 for pair in cells for cell in pair)
    if freedom == 0:
        return math.nan, math.nan
    squares = math.fsum((x - math.fsum(cell) / len(cell)) ** 2 for pair in cells for cell in pair for x in cell)
    within = squares / freedom
    if len(cells) < 2:
        return math.sqrt(within), math.nan
    means = [math.fsum(a) / len(a) - math.fsum(b) / len(b) for a, b in cells]
    centre = math.fsum(means) / len(means)
    observed = math.fsum((mean - centre) ** 2 for mean in means) / (len(means) - 1)
    noise = within * math.fsum(1.0 / len(a) + 1.0 / len(b) for a, b in cells) / len(cells)
    return math.sqrt(within), math.sqrt(max(0.0, observed - noise))


def detectable(
    log_ratios: "Sequence[float] | FloatArray", *, alpha: float | None = None, power: float | None = None
) -> float:
    """The minimum detectable effect, as a LOG ratio above 0: the true mean log ratio a two-sided paired t test
    at ``alpha`` on this many kernels with this observed spread finds with probability ``power`` (default
    :data:`DETECTABLE_POWER`), from the noncentral t distribution. The t test stands in for the
    configured permutation test (same asymptotic power); the spread is the observed one, so this describes the
    design that was run and is not a post-hoc power of the observed effect. NaN where no test is performed
    (fewer than :data:`~hpcagent_bench.stats.summary.MIN_INTERVAL_SAMPLES` pairs, or no spread)."""
    import numpy as np  # heavy dependency deferred: see the module docstring

    from hpcagent_bench.stats.summary import MIN_INTERVAL_SAMPLES

    wanted = DETECTABLE_POWER if power is None else power
    alpha = level(alpha)
    if not 0.0 < alpha < 1.0 or not alpha < wanted < 1.0:
        raise ValueError(f"need 0 < alpha < power < 1; got alpha {alpha!r}, power {wanted!r}")
    x = np.asarray(log_ratios, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < MIN_INTERVAL_SAMPLES or float(np.ptp(x)) == 0.0:
        return math.nan
    stats = scipy_stats()
    from scipy import optimize  # pyright: ignore[reportMissingTypeStubs]

    df = n - 1
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, df))

    def shortfall(noncentrality: float) -> float:
        # The far tail (rejecting in the wrong direction) is below 1e-8 once the effect is a few standard errors,
        # which is also where scipy's noncentral t can return NaN for it; there it contributes nothing.
        wrong_side = float(stats.nct.cdf(-critical, df, noncentrality))
        rejected = float(stats.nct.sf(critical, df, noncentrality)) + (wrong_side if math.isfinite(wrong_side) else 0.0)
        return rejected - wanted

    # power rises monotonically from alpha at 0, so the bracket is grown until it holds the root
    upper = 1.0
    while shortfall(upper) < 0.0:
        upper *= 2.0
    noncentrality: Any = optimize.brentq(shortfall, 0.0, upper, xtol=1e-12)
    return float(noncentrality) * float(np.std(x, ddof=1)) / math.sqrt(n)


class Conclusion(Coded):
    """What a comparison supports once difference and equivalence were both tested. A comparison that is
    significantly different stays ``different`` even when it also lies inside the margin; its equivalence p is
    reported beside it."""

    SEPARATOR = enum.nonmember("-")

    #: Significant after the family's correction.
    DIFFERENT = enum.auto()
    #: Not significantly different, and the equivalence test passes after its own family's correction.
    EQUIVALENT = enum.auto()
    #: Neither: the data cannot tell a change from no change (also every comparison no test was run on).
    INCONCLUSIVE = enum.auto()


def conclusions(
    difference_p: Sequence[float],
    equivalence_p: Sequence[float],
    *,
    alpha: float | None = None,
    test: str | None = None,
) -> list[tuple[Conclusion, float]]:
    """Per comparison of one declared family, in input order: its :class:`Conclusion` and its adjusted
    equivalence p. The difference p values and the equivalence p values are corrected as TWO families by the
    same correction ``test`` (default ``statistics.correction``): a family of m comparisons makes m difference
    claims and m equivalence claims, and each kind has its false-discovery rate controlled at ``alpha``
    (Benjamini-Hochberg under the default correction) on its own. A non-finite p is a
    test never performed and supports neither claim. ``alpha`` defaults to ``statistics.alpha``."""
    alpha = level(alpha)
    different = correct(difference_p, test=test)
    equivalent = correct(equivalence_p, test=test)
    out: list[tuple[Conclusion, float]] = []
    for difference, same in zip(different, equivalent, strict=True):
        if math.isfinite(difference) and difference < alpha:
            out.append((Conclusion.DIFFERENT, same))
        elif math.isfinite(same) and same < alpha:
            out.append((Conclusion.EQUIVALENT, same))
        else:
            out.append((Conclusion.INCONCLUSIVE, same))
    return out


def two_sample(first: Sequence[float], second: Sequence[float]) -> Result:
    """The two-sided reporting comparison of two independent samples under ``statistics.two_sample_test``. It
    shares the timing tests but never a grade: the grading protocols name their own."""
    entry = configured().two_sample
    return stamped(entry, entry.run(first, second, Side.TWO_SIDED))


def timing(candidate: Sequence[float], baseline: Sequence[float], side: Side, *, test: str) -> Result:
    """The one-sided ``test`` (a grading protocol's timing test) of ``candidate`` against ``baseline`` run
    times."""
    entry = named(TIMING_TESTS, test)
    return stamped(entry, entry.run(candidate, baseline, side))


def scipy_stats() -> types.ModuleType:
    """``scipy.stats``, untyped: scipy ships no stubs. Imported on first use (see the module docstring)."""
    import scipy.stats  # pyright: ignore[reportMissingTypeStubs]

    return scipy.stats


def floor(x: "FloatArray", estimate: float) -> Result | None:
    """The shared refusals of a mean-based paired test: below the interval floor ``underpowered``, no
    spread ``degenerate``, both with the estimate and no interval or p; ``None`` when the test may run."""
    import numpy as np  # heavy dependency deferred: see the module docstring

    from hpcagent_bench.stats.summary import MIN_INTERVAL_SAMPLES

    n = int(x.size)
    if n == 0:
        return Result(math.nan, math.nan, math.nan, math.nan, math.nan, 0, "degenerate")
    if n < MIN_INTERVAL_SAMPLES:
        return Result(estimate, math.nan, math.nan, math.nan, math.nan, n, "underpowered")
    if float(np.ptp(x)) == 0.0:
        return Result(estimate, math.nan, math.nan, math.nan, math.nan, n, "degenerate")
    return None


def mean_of(x: "FloatArray") -> float:
    """The mean log ratio, summed exactly: the log of the geomean ratio. NaN over nothing."""
    return math.fsum(x.tolist()) / x.size if x.size else math.nan


@paired_test("sign-flip", version="2")
def sign_flip(log_ratios: "FloatArray", alpha: float) -> Result:
    """The GEOMETRIC MEAN of the paired ratios (its log is the estimate), its two-sided sign-flip
    permutation p and the interval that inverts that test. Exact up to
    :data:`~hpcagent_bench.stats.summary.SIGN_FLIP_EXACT_MAX_N` pairs, else seeded sign vectors. A zero
    log stays in: dropping the kernels that did not change would overstate the change of the rest."""
    from hpcagent_bench.stats import summary

    point = mean_of(log_ratios)
    refused = floor(log_ratios, point)
    if refused is not None:
        return refused
    n = int(log_ratios.size)
    flips = summary.sign_flips(n)
    low, high = summary.sign_flip_interval(log_ratios, flips, alpha)
    method = "sign-flip-exact" if n <= summary.SIGN_FLIP_EXACT_MAX_N else "sign-flip-sampled"
    return Result(point, point, summary.sign_flip_pvalue(log_ratios, flips), low, high, n, method)


def table(left: SolveCount, right: SolveCount) -> list[list[int]]:
    """The 2x2 table: one row per setup, solved then unsolved."""
    return [[left.solved, left.runs - left.solved], [right.solved, right.runs - right.solved]]


def rate_change(left: SolveCount, right: SolveCount) -> float:
    """The solve rate of ``left`` minus that of ``right``."""
    return left.solved / left.runs - right.solved / right.runs


def two_by_two(left: SolveCount, right: SolveCount, test: Callable[..., Any], method: str) -> Result:
    """A scipy 2x2 test as a :class:`Result`: its statistic and p, the difference in solve rates."""
    result = test(table(left, right))
    return Result(
        rate_change(left, right),
        float(result.statistic),
        float(result.pvalue),
        math.nan,
        math.nan,
        left.runs + right.runs,
        method,
    )


@proportion_test("fisher")
def fisher(left: SolveCount, right: SolveCount) -> Result:
    """Fisher's exact test on the 2x2 table (statistic: scipy's odds ratio). Each rate's own interval is the
    exact Clopper-Pearson one (:func:`hpcagent_bench.stats.reliability.clopper_pearson`)."""

    return two_by_two(left, right, scipy_stats().fisher_exact, "fisher-exact")


@paired_proportion_test("mcnemar")
def mcnemar(pairs: Discordant) -> Result:
    """Two-sided exact McNemar on the discordant kernels: under no change each disagreement is equally likely to go
    either way, so the p is the two-sided binomial(n, 1/2) test of the smaller count (scipy's ``binomtest``: the
    doubled tail, capped at 1; statistic: ``only_left``, estimate: ``only_left - only_right``)."""
    n = pairs.only_left + pairs.only_right
    if n == 0:
        return Result(0.0, 0.0, 1.0, math.nan, math.nan, 0, "mcnemar-exact")
    pvalue = float(scipy_stats().binomtest(min(pairs.only_left, pairs.only_right), n, 0.5).pvalue)
    return Result(
        float(pairs.only_left - pairs.only_right),
        float(pairs.only_left),
        pvalue,
        math.nan,
        math.nan,
        n,
        "mcnemar-exact",
    )


@correction("benjamini-hochberg")
def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg false-discovery-rate adjusted p values (scipy's ``false_discovery_control``)."""
    if not pvalues:
        return []
    import numpy as np  # heavy dependency deferred: see the module docstring

    adjusted: Any = scipy_stats().false_discovery_control(np.asarray(pvalues, dtype=np.float64), method="bh")
    return [float(value) for value in adjusted]


@timing_test("mannwhitney_delta")
def mannwhitney(candidate: Sequence[float], baseline: Sequence[float], side: Side) -> Result:
    """The Mann-Whitney U test: two processes, skewed and multi-modal times, so ranks and no normality. Every
    value identical on both sides carries no rank information and reads ``(nan, 1.0)``, whether scipy raises
    or returns a NaN p."""
    import numpy as np  # heavy dependency deferred: see the module docstring

    n = len(candidate) + len(baseline)
    try:
        result: Any = scipy_stats().mannwhitneyu(
            np.asarray(candidate, dtype=np.float64), np.asarray(baseline, dtype=np.float64), alternative=side.text
        )
    except ValueError:
        return Result(math.nan, math.nan, 1.0, math.nan, math.nan, n, "mann-whitney")
    pvalue = float(result.pvalue)
    if not math.isfinite(pvalue):
        return Result(math.nan, math.nan, 1.0, math.nan, math.nan, n, "mann-whitney")
    return Result(math.nan, float(result.statistic), pvalue, math.nan, math.nan, n, "mann-whitney")


@correction("holm")
def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p values (family-wise error at alpha, any dependence): the ``k``-th smallest times
    ``m - k + 1``, made monotone and capped at 1."""
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [1.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


#: One stratum of a stratified rank test: ``(first sample, second sample)``.
type Stratum = tuple[Sequence[float], Sequence[float]]


@functools.lru_cache(maxsize=None, typed=True)
def u_null(m: int, n: int) -> tuple[int, ...]:
    """The exact null distribution of the Mann-Whitney U of samples of ``m`` and ``n`` without ties: the number of
    orderings at each U = 0 .. m n (:func:`~hpcagent_bench.stats.summary.mann_whitney_null_counts`)."""
    from hpcagent_bench.stats.summary import mann_whitney_null_counts

    return tuple(mann_whitney_null_counts(m, n))


def doubled_u(first: Sequence[float], second: Sequence[float]) -> int:
    """2 U of ``first`` against ``second``: two per pair with the first value larger, one per tie."""
    return sum(2 * (x > y) + (x == y) for x in first for y in second)


def stratified_mannwhitney(strata: Sequence[Stratum], side: "Side") -> Result:
    """The exact stratified Mann-Whitney (van Elteren) test: T = sum over strata of U_s / (N_s + 1), its null the
    convolution of each stratum's exact U distribution; one stratum is the exact Mann-Whitney U test (scipy's
    ``method="exact"``). A stratum with an empty side drops out. Ties: U counts a tie as one half against the
    untied null distribution (as scipy's exact method), a slightly conservative p. Two-sided p:
    P(|T - E T| >= |t - E T|) under the null (symmetric, so twice the smaller tail); ``less``: P(T <= t), small T
    meaning the first sample smaller. No stratum: ``(nan, 1.0)``."""
    kept = [(list(first), list(second)) for first, second in strata if first and second]
    n = sum(len(first) + len(second) for first, second in kept)
    if not kept:
        return Result(math.nan, math.nan, 1.0, math.nan, math.nan, n, "mann-whitney-exact")
    # Integer weights proportional to 1 / (N_s + 1), so the convolution and the comparison stay exact.
    scale = math.lcm(*(len(first) + len(second) + 1 for first, second in kept))
    null: dict[int, int] = {0: 1}
    observed = mean = 0  # both doubled, so a tie's half-U stays an integer
    for first, second in kept:
        weight = scale // (len(first) + len(second) + 1)
        observed += weight * doubled_u(first, second)
        mean += weight * len(first) * len(second)
        stratum = u_null(len(first), len(second))
        convolved: dict[int, int] = {}
        for total, ways in null.items():
            for u, count in enumerate(stratum):
                key = total + weight * u
                convolved[key] = convolved.get(key, 0) + ways * count
        null = convolved
    orderings = sum(null.values())
    match side:
        case Side.TWO_SIDED:
            tail = sum(ways for total, ways in null.items() if abs(2 * total - mean) >= abs(observed - mean))
        case Side.LESS:
            tail = sum(ways for total, ways in null.items() if 2 * total <= observed)
        case Side.GREATER:
            tail = sum(ways for total, ways in null.items() if 2 * total >= observed)
    return Result(math.nan, observed / (2 * scale), tail / orderings, math.nan, math.nan, n, "mann-whitney-exact")


@timing_test("mannwhitney_exact")
def mannwhitney_exact(candidate: Sequence[float], baseline: Sequence[float], side: Side) -> Result:
    """The exact Mann-Whitney U test, pinned (never scipy's switch to the normal approximation on ties or large
    samples): :func:`stratified_mannwhitney` of one stratum."""
    return stratified_mannwhitney([(candidate, baseline)], side)
