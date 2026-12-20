"""The mathematics, checked against published numbers, brute force and known truths."""

import itertools
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.engine import budget, decompose, detect, geo, markov, maturity, shapley
from app.engine.credit import MAX_PATH, RULE_MODELS, Touch, rule_weights, split_exact, trim_path

NOW = datetime(2026, 5, 1, tzinfo=UTC)
CHANNELS = ("tiktok", "meta_prospecting", "google_brand", "email", "direct")


def journey(*channels: str) -> list[Touch]:
    """One visit a week, the last one on the day of the order."""
    n = len(channels)
    return [
        Touch(i, channel, None, NOW - timedelta(days=7 * (n - 1 - i)))
        for i, channel in enumerate(channels)
    ]


# -- rules -------------------------------------------------------------------------------------


@given(
    total=st.integers(0, 10**12),
    weights=st.lists(st.floats(0, 1e6, allow_nan=False), min_size=1, max_size=60),
)
def test_money_is_split_without_losing_a_fils(total: int, weights: list[float]) -> None:
    parts = split_exact(total, weights)
    assert sum(parts) == total and min(parts) >= 0
    scale = math.fsum(weights)
    if scale > 0:
        assert all(
            abs(p - total * (w / scale)) <= 1 + total * 1e-9
            for p, w in zip(parts, weights, strict=True)
        )


def test_the_rules_on_one_journey() -> None:
    path = journey("tiktok", "email", "google_brand", "direct")
    expected = {
        "first_touch": [1, 0, 0, 0],
        "last_touch": [0, 0, 0, 1],
        "last_non_direct": [0, 0, 1, 0],
        "linear": [1 / 3, 1 / 3, 1 / 3, 0],
        "position": [0.4, 0.2, 0.4, 0],
        # 21, 14 and 7 days before the order with a half-life of 7 days: 1/8, 1/4, 1/2
        "time_decay": [1 / 7, 2 / 7, 4 / 7, 0],
    }
    assert set(expected) == set(RULE_MODELS)
    for model, weights in expected.items():
        assert rule_weights(model, path, NOW) == pytest.approx(weights), model
    # A direct visit is credited only when there is nothing else.
    assert rule_weights("linear", journey("direct", "direct"), NOW) == [0.5, 0.5]


@given(
    path=st.lists(st.sampled_from(CHANNELS), min_size=1, max_size=20),
    model=st.sampled_from(RULE_MODELS),
)
def test_every_rule_gives_away_exactly_one_order(path: list[str], model: str) -> None:
    weights = rule_weights(model, journey(*path), NOW)
    assert math.fsum(weights) == pytest.approx(1) and min(weights) >= 0


def test_a_very_long_journey_keeps_its_first_and_latest_visits() -> None:
    assert trim_path(range(5)) == [0, 1, 2, 3, 4]
    kept = trim_path(range(500))
    assert len(kept) == MAX_PATH and kept[0] == 0 and kept[-1] == 499 and kept[1] == 441


# -- Markov chain ------------------------------------------------------------------------------


def test_markov_matches_the_textbook_example() -> None:
    """Three journeys, solvable by hand: P(order) = 1/3, and 1/6 of it without channel C1."""
    paths = {("C1", "C2", "C3"): (1, 0), ("C1",): (0, 1), ("C2", "C3"): (0, 1)}
    model = markov.fit(paths, orders=(1,))
    assert model.base_rate == pytest.approx(1 / 3)
    assert model.removal == pytest.approx({"C1": 0.5, "C2": 1.0, "C3": 1.0})
    assert model.weights == pytest.approx({"C1": 0.2, "C2": 0.4, "C3": 0.4})
    assert model.transitions["C1"] == pytest.approx({"C2": 0.5, "order": 0, "none": 0.5})


def test_markov_takes_a_second_step_of_memory_only_when_the_data_needs_it() -> None:
    # After "b" it matters a lot whether the shopper came from "a": one step cannot express that.
    memory = {
        ("a", "b"): (900, 100),
        ("c", "b"): (20, 980),
        ("a",): (10, 990),
        ("c",): (10, 990),
    }
    assert markov.fit(memory).order == 2
    memoryless = {("a", "b"): (50, 50), ("c", "b"): (50, 50), ("a",): (10, 90), ("c",): (10, 90)}
    assert markov.fit(memoryless).order == 1
    assert markov.fit({("a",): (0, 9)}).weights == {}


# -- Shapley -----------------------------------------------------------------------------------


@given(
    base=st.floats(-6, 2),
    effects=st.lists(st.floats(0, 3), min_size=1, max_size=5),
)
@settings(deadline=None)
def test_shapley_is_the_average_over_all_orders_of_arrival(
    base: float, effects: list[float]
) -> None:
    def value(players: tuple[int, ...]) -> float:
        return 1 / (1 + math.exp(-(base + sum(effects[i] for i in players))))

    orders = list(itertools.permutations(range(len(effects))))
    expected = [
        sum(value(o[: o.index(i) + 1]) - value(o[: o.index(i)]) for o in orders) / len(orders)
        for i in range(len(effects))
    ]
    found = shapley.shapley_values(base, effects)
    assert found == pytest.approx(expected, abs=1e-9)
    everyone = tuple(range(len(effects)))
    assert sum(found) == pytest.approx(value(everyone) - value(()), abs=1e-9)  # efficient


def test_shapley_credit_is_fair() -> None:
    model = shapley.ConversionModel(
        channels=CHANNELS,
        intercept=-3,
        coefficients={"tiktok": 0.8, "meta_prospecting": 0.8, "email": 0.0, "direct": 1.5},
        half_life_days=7,
    )
    credit = shapley.channel_credit(
        model, {"tiktok": 1.0, "meta_prospecting": 1.0, "email": 3.0, "direct": 2.0}
    )
    assert credit["tiktok"] == pytest.approx(credit["meta_prospecting"])  # symmetry
    assert "email" not in credit  # changes nothing, gets nothing
    assert "direct" not in credit and sum(credit.values()) == pytest.approx(1)
    assert shapley.channel_credit(model, {"email": 1.0}) == {}


def test_the_conversion_model_finds_the_truth_in_simulated_journeys() -> None:
    rng = np.random.default_rng(5)
    exposure = rng.poisson(0.7, (30_000, 3)).astype(float)
    true = np.array([1.1, 0.4, 0.0])
    chance = 1 / (1 + np.exp(-(-3 + np.log1p(exposure) @ true)))
    bought = (rng.random(len(chance)) < chance).astype(float)
    model = shapley.fit(exposure, bought, ("a", "b", "nothing"), 7.0)
    assert model.intercept == pytest.approx(-3, abs=0.12)
    assert list(model.coefficients.values()) == pytest.approx(true, abs=0.12)
    assert model.metrics["auc"] > 0.6
    assert model.metrics["predictedRate"] == pytest.approx(model.metrics["actualRate"], rel=0.1)


@given(
    rows=st.lists(st.tuples(st.integers(0, 4), st.booleans()), min_size=2, max_size=40),
)
def test_auc_is_the_chance_that_a_buyer_ranks_higher(rows: list[tuple[int, bool]]) -> None:
    scores = np.array([float(s) for s, _ in rows])
    y = np.array([float(b) for _, b in rows])
    buyers, others = scores[y == 1], scores[y == 0]
    if not len(buyers) or not len(others):
        assert shapley.auc(scores, y) == 0.5
        return
    wins = sum((b > o) + 0.5 * (b == o) for b in buyers for o in others)
    assert shapley.auc(scores, y) == pytest.approx(wins / (len(buyers) * len(others)))


# -- why did it change -------------------------------------------------------------------------

positive = st.floats(0.01, 1e4)


@given(
    before=st.tuples(positive, positive, positive), after=st.tuples(positive, positive, positive)
)
def test_the_reasons_add_up_to_the_change(
    before: tuple[float, float, float], after: tuple[float, float, float]
) -> None:
    names = ("price", "conversion", "basket")
    effects = decompose.lmdi(
        dict(zip(names, before, strict=True)), dict(zip(names, after, strict=True))
    )
    change = math.prod(after) - math.prod(before)
    size = math.prod(after) + math.prod(before)
    assert sum(effects.values()) == pytest.approx(change, abs=1e-7 * size)
    for name, old, new in zip(names, before, after, strict=True):
        if old == new:
            assert effects[name] == 0


# -- late orders -------------------------------------------------------------------------------

# Automatic Facultative business in General Liability, the triangle that every chain-ladder
# implementation is tested with (Reinsurance Association of America; Mack 1994).
RAA = [
    [5012, 8269, 10907, 11805, 13539, 16181, 18009, 18608, 18662, 18834],
    [106, 4285, 5396, 10666, 13782, 15599, 15496, 16169, 16704],
    [3410, 8992, 13873, 16141, 18735, 22214, 22863, 23466],
    [5655, 11555, 15766, 21266, 23425, 26083, 27067],
    [1092, 9565, 15836, 22169, 25955, 26180],
    [1513, 6445, 11702, 12935, 15852],
    [557, 4020, 10946, 12314],
    [1351, 6947, 13112],
    [3133, 5395],
    [2063],
]


def test_chain_ladder_reproduces_the_published_reserve() -> None:
    table = np.full((10, 10), np.nan)
    for i, row in enumerate(RAA):
        table[i, : len(row)] = row
    factors = maturity.development_factors(table)
    assert factors[:4] == pytest.approx([2.999, 1.624, 1.271, 1.172], abs=1e-3)
    assert maturity.chain_ladder_reserve(table) == pytest.approx(52_135, abs=1)


def simulated_revenue(days: int, lags: int, roas: float) -> tuple[np.ndarray, np.ndarray]:
    """Every dirham of a day earns `roas`, spread over the following days with a half-life of 4."""
    share = 0.5 ** (np.arange(lags) / 4)
    spend = np.full(days, 1000.0)
    return spend, spend[:, None] * roas * (share / share.sum())[None, :]


def test_the_forecast_sees_through_late_orders() -> None:
    spend, revenue = simulated_revenue(days=90, lags=21, roas=3.0)
    today = 89
    seen = maturity.triangle(revenue, today)
    share = maturity.completeness(seen)
    days = np.arange(83, 90)
    so_far = np.array([seen[d, today - d] for d in days])
    result = maturity.forecast(spend[days], so_far, (90 - days).astype(float), share)
    assert result.roas_now is not None and result.roas_now < 1.8  # what a dashboard would show
    assert result.roas_mature == pytest.approx(3.0, rel=0.02)
    tests = maturity.backtest(revenue, spend, today)
    naive, ours = tests.mean_error("naive"), tests.mean_error("predicted")
    assert naive is not None and naive > 0.3 and ours is not None and ours < 0.02


# -- budget ------------------------------------------------------------------------------------


def curve(a: float, b: float) -> budget.Curve:
    return budget.Curve(a=a, b=b, b_error=0.05, a_error=0.05, typical=500, days=90, fit=0.5)


CURVES = {"x": curve(60, 0.5), "y": curve(20, 0.7), "z": curve(200, 0.2)}


def test_the_best_plan_beats_every_other_plan_on_a_grid() -> None:
    low, high = dict.fromkeys(CURVES, 100.0), {"x": 900.0, "y": 2000.0, "z": 2000.0}
    total = 2000.0
    best = budget.optimize(CURVES, total, low, high)
    assert sum(best.values()) == pytest.approx(total)

    def revenue(plan: dict[str, float]) -> float:
        return sum(CURVES[c].revenue(v) for c, v in plan.items())

    steps = np.arange(100, 1901, 20.0)
    grid = max(
        revenue({"x": x, "y": y, "z": total - x - y})
        for x in steps
        for y in steps
        if x <= high["x"] and total - x - y >= low["z"]
    )
    assert grid <= revenue(best) + 1e-6
    assert revenue(best) == pytest.approx(grid, rel=1e-3)
    inside = [CURVES[c].marginal(best[c]) for c in best if low[c] < best[c] < high[c]]
    assert len(inside) >= 2 and max(inside) == pytest.approx(min(inside), rel=1e-6)


@given(
    total=st.floats(0, 10_000),
    limits=st.lists(st.tuples(st.floats(0, 800), st.floats(0, 3000)), min_size=3, max_size=3),
)
def test_a_plan_never_leaves_its_limits(total: float, limits: list[tuple[float, float]]) -> None:
    low = {c: a for c, (a, _) in zip(CURVES, limits, strict=True)}
    high = {c: a + b for c, (a, b) in zip(CURVES, limits, strict=True)}
    plan = budget.optimize(CURVES, total, low, high)
    assert all(low[c] - 1e-6 <= v <= high[c] + 1e-6 for c, v in plan.items())
    possible = min(max(total, sum(low.values())), sum(high.values()))
    assert sum(plan.values()) == pytest.approx(possible, rel=1e-6, abs=1e-3)


def test_the_response_curve_is_found_in_noisy_days() -> None:
    rng = np.random.default_rng(3)
    spend = np.exp(rng.normal(math.log(800), 0.5, 160))
    revenue = 40 * spend**0.45 * rng.gamma(16, 1 / 16, 160)
    found = budget.fit_curve(spend, revenue)
    assert found is not None
    assert found.b == pytest.approx(0.45, abs=3 * found.b_error) and found.b_error < 0.06
    assert found.revenue(800) == pytest.approx(40 * 800**0.45, rel=0.05)
    # Without variation in the spend, nothing can be learned about the shape: the prior stays.
    flat = budget.fit_curve(np.full(60, 800.0), 3000 * rng.gamma(16, 1 / 16, 60))
    assert flat is not None
    assert (flat.b, flat.b_error) == pytest.approx((0.6, 0.15), abs=0.01)
    assert budget.fit_curve(np.zeros(60), np.zeros(60)) is None


def test_doubt_about_the_attribution_widens_the_promise() -> None:
    now = dict.fromkeys(CURVES, 600.0)
    plan = {"x": 900.0, "y": 600.0, "z": 300.0}
    sure = budget.compare_plans(CURVES, now, plan, dict.fromkeys(CURVES, 0.0))
    unsure = budget.compare_plans(CURVES, now, plan, dict.fromkeys(CURVES, 1.0))
    assert sure[1].expected == pytest.approx(unsure[1].expected) and sure[1].expected > 0
    assert unsure[1].high - unsure[1].low > 4 * (sure[1].high - sure[1].low)
    assert 0.5 < unsure[2] < sure[2] <= 1
    same = budget.compare_plans(CURVES, now, now, dict.fromkeys(CURVES, 1.0))
    assert (same[1].expected, same[1].low, same[1].high, same[2]) == (0, 0, 0, 0)
    # Channels cannot have earned more than the whole shop.
    shop = 1.1 * sum(c.revenue(600) for c in CURVES.values())
    capped = budget.compare_plans(CURVES, now, now, dict.fromkeys(CURVES, 1.0), shop)
    assert capped[0].high <= shop < unsure[0].high


# -- experiments -------------------------------------------------------------------------------


@given(v=st.lists(st.floats(-5, 5), min_size=1, max_size=12))
def test_weights_are_projected_to_the_closest_mix(v: list[float]) -> None:
    y = np.array(v)
    w = geo.to_simplex(y)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    for corner in np.eye(len(y)):  # moving towards any corner does not get closer
        assert (y - w) @ (corner - w) <= 1e-7


def market(effect: float, seed: int = 4, drift: float = 0.0) -> np.ndarray:
    """112 days in 12 regions. In the last 28 days regions 0 and 1 change by `effect`."""
    rng = np.random.default_rng(seed)
    days = np.arange(112)
    size = rng.uniform(2_000, 9_000, 12)
    trend = np.cumsum(rng.normal(0, 0.01, 112)) + 0.15 * np.sin(2 * np.pi * days / 7)
    own = np.cumsum(rng.normal(0, 1, (112, 12)), axis=0) * drift
    sales = size * np.exp(trend[:, None] + own) * rng.normal(1, 0.07, (112, 12))
    sales[84:, :2] *= 1 + effect
    return np.asarray(sales)


def test_a_geo_test_measures_what_really_happened() -> None:
    found = geo.analyze(market(-0.18), [0, 1], range(112), 84)
    assert found.low <= -0.18 <= found.high and found.lift == pytest.approx(-0.18, abs=0.04)
    assert found.p_value < 0.1 and found.missing == pytest.approx(0.18 * found.base, rel=0.25)
    assert sum(found.weights.values()) == pytest.approx(1, abs=0.06)
    assert set(found.placebos) == set(range(2, 12))
    assert max(abs(v) for v in found.placebos.values()) < 0.1  # nothing happened there
    nothing = geo.analyze(market(0.0), [0, 1], range(112), 84)
    assert nothing.low <= 0 <= nothing.high and nothing.p_value > 0.1
    with pytest.raises(ValueError, match="not enough regions"):
        geo.analyze(np.zeros((112, 12)), [0, 1], range(112), 84)
    with pytest.raises(ValueError, match="not enough regions"):
        geo.analyze(market(0.0), range(9), range(112), 84)


@pytest.mark.parametrize("drift", [0.0, 0.006])
def test_a_90_percent_interval_holds_the_truth_9_times_out_of_10(drift: float) -> None:
    """In 120 simulated markets, also when every region drifts on its own."""
    hits = alarms = 0
    for seed in range(120):
        effect = -0.15 if seed % 2 else 0.0
        found = geo.analyze(market(effect, seed, drift), [0, 1], range(112), 84)
        hits += found.low <= effect <= found.high
        alarms += effect == 0 and found.p_value <= 0.1
    assert 0.83 <= hits / 120 <= 0.97
    assert alarms <= 12  # of 60 tests in which nothing happened


def test_student_t_matches_the_tables() -> None:
    for dof, critical in {1: 6.314, 2: 2.920, 5: 2.015, 10: 1.812, 30: 1.697}.items():
        assert geo.student_quantile(0.90, dof) == pytest.approx(critical, abs=1e-3)
        assert geo.student(critical, dof) == pytest.approx(0.90, abs=1e-4)
    assert geo.student(0, 7) == 0
    assert geo.student_quantile(0.90, 5000) == pytest.approx(geo.Z_ALPHA, abs=1e-3)


def test_the_design_knows_how_small_an_effect_it_can_find() -> None:
    options = geo.design(market(0.0)[:84], test=21, pre=42, daily_orders=90)
    assert options and options == sorted(options, key=lambda d: d.mde)
    best = options[0]
    # The 90% threshold and the 80% power quantile of Student's t with few regions.
    assert 0.2 <= best.share <= 0.4 and 2.6 < best.mde / best.noise < 3.0
    assert best.noise >= geo.counting_noise(90, best.share, 21)
    assert geo.design(market(0.0)[:20], test=21, pre=42, daily_orders=90) == []


def test_an_experiment_corrects_a_channel_as_far_as_it_is_precise() -> None:
    precise = geo.calibrate(measured=3.0, error=0.1, attributed=0.5)
    assert precise.factor == pytest.approx(6.0, rel=0.05)
    assert precise.low < precise.factor < precise.high
    nothing = geo.calibrate(measured=3.0, error=1e6, attributed=0.5)
    assert nothing.factor == pytest.approx(1.0, abs=1e-3)  # it moves no money
    assert nothing.low < 0.2 and nothing.high > 2
    for measured in (-3.0, 0.5, 3.0):
        vague = geo.calibrate(measured=measured, error=20.0, attributed=0.5)
        assert vague.factor == pytest.approx(1.0, abs=0.15)
    assert geo.calibrate(3.0, 0.1, 0.0).factor == 1.0
    useless = geo.calibrate(measured=-0.8, error=0.5, attributed=5.7)
    assert 0 < useless.factor < 0.15  # sales did not fall: almost nothing of the credit is real


# -- alerts ------------------------------------------------------------------------------------


def rhythm(days: int, peak: float) -> np.ndarray:
    """Busy evenings and silent nights."""
    hours = np.arange(days * 24) % 24
    return np.asarray(peak * np.clip(np.sin(np.pi * (hours - 6) / 18), 0, None))


def test_silence_is_an_outage_only_when_the_shop_is_usually_busy() -> None:
    visits = rhythm(30, 100)
    orders = rhythm(30, 4)
    visits[29 * 24 + 18 : 29 * 24 + 22] = 1
    found = detect.tracking_gap(visits, orders, 28 * 24, 30 * 24)
    assert [(f.start % 24, f.end % 24, f.severity) for f in found] == [(18, 21, "critical")]
    assert found[0].data["orders"] > 0
    assert detect.tracking_gap(rhythm(30, 100), orders, 28 * 24, 30 * 24) == []
    assert detect.tracking_gap(np.zeros(30 * 24), orders, 28 * 24, 30 * 24) == []


def test_a_budget_with_one_zero_too_many_is_noticed() -> None:
    spend = np.full(20 * 24, 10.0)
    spend[19 * 24 + 9 : 19 * 24 + 12] = 100
    found = detect.spend_spike(spend, 19 * 24, 20 * 24, "tiktok", floor=20)
    assert [(f.start % 24, f.end % 24, f.severity) for f in found] == [(9, 11, "critical")]
    assert found[0].data["factor"] == 10
    assert detect.spend_spike(spend, 19 * 24, 20 * 24, "tiktok", floor=500) == []


def test_bots_are_many_visits_that_do_nothing() -> None:
    sessions, engaged = np.full(30 * 24, 10.0), np.full(30 * 24, 5.0)
    sessions[29 * 24 :] += 40
    found = detect.bot_traffic(sessions, engaged, 29 * 24, "tiktok")
    assert found is not None and found.data["usualVisits"] == 240
    engaged[29 * 24 :] += 20  # a campaign that works is not a bot
    assert detect.bot_traffic(sessions, engaged, 29 * 24, "tiktok") is None


def test_ads_without_campaign_names_are_noticed() -> None:
    tagged, untagged = np.full(24, 5.0), np.zeros(24)
    assert detect.utm_missing(tagged, untagged, 0, "google_generic") is None
    untagged[:] = 2
    found = detect.utm_missing(tagged, untagged, 0, "google_generic")
    assert found is not None and found.data == {"visits": 48, "share": 0.286}


def test_a_falling_roas_must_fall_further_than_it_usually_moves() -> None:
    rng = np.random.default_rng(2)
    spend = np.full(60, 1000.0)
    revenue = 3000 * rng.normal(1, 0.05, 60)
    assert detect.roas_drop(spend, revenue, 59, "email") is None
    revenue[57:] *= 0.5
    found = detect.roas_drop(spend, revenue, 59, "email")
    assert found is not None and found.data["usualRoas"] == pytest.approx(3, abs=0.1)
    wild = 3000 * np.exp(rng.normal(0, 1.2, 60))
    wild[57:] = np.median(wild) * 0.6
    assert detect.roas_drop(spend, wild, 59, "email") is None


@given(count=st.integers(0, 60), mean=st.floats(0.1, 40))
def test_poisson_tails(count: int, mean: float) -> None:
    below = sum(math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1)) for k in range(count))
    assert detect.poisson_at_least(count, mean) == pytest.approx(1 - below, abs=1e-9)
