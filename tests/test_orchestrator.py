import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.simulation.orchestrator import (
    SimulationOrchestrator,
)


@pytest.fixture
def orchestrator(config):
    return SimulationOrchestrator(config)


@pytest.fixture
def start_date(config):
    return pd.Timestamp(config.simulation.start_date)


def test_master_datasets(orchestrator, config):

    assert len(orchestrator.products) == (config.simulation.n_products)

    assert len(orchestrator.customers) == (config.simulation.n_customers)

    assert len(orchestrator.markets) == len(config.markets)


def test_daily_output(orchestrator, start_date):

    result = orchestrator.step(start_date)

    n_items = orchestrator.n_items

    assert len(result.prices) == n_items
    assert len(result.demand) == n_items
    assert len(result.inventory) == n_items
    assert len(result.sales) == n_items

    assert len(result.competitor_prices) == (n_items * orchestrator.config.simulation.n_competitors)

    assert not result.transactions.empty


def test_output_dates(orchestrator, start_date):

    result = orchestrator.step(start_date)

    datasets = [
        result.prices,
        result.competitor_prices,
        result.demand,
        result.inventory,
        result.sales,
        result.transactions,
    ]

    for dataset in datasets:
        assert dataset["date"].eq(start_date).all()


def test_quantity_reconciliation(orchestrator, start_date):

    result = orchestrator.step(start_date)

    assert result.sales["units_sold"].sum() == (result.transactions["quantity"].sum())


@pytest.mark.parametrize(
    "column",
    [
        "revenue_eur",
        "cogs_eur",
        "gross_profit_eur",
    ],
)
def test_financial_reconciliation(orchestrator, start_date, column):

    result = orchestrator.step(start_date)

    assert np.isclose(
        result.sales[column].sum(),
        result.transactions[column].sum(),
        rtol=0,
        atol=0.005,
    )


def test_demand_reconciliation(orchestrator, start_date):

    result = orchestrator.step(start_date)

    assert np.array_equal(
        result.demand["units_demanded"].to_numpy(),
        (result.inventory["units_sold"] + result.inventory["lost_sales"]).to_numpy(),
    )


def test_consecutive_days(orchestrator, start_date):

    first = orchestrator.step(start_date)

    second = orchestrator.step(start_date + pd.Timedelta(days=1))

    assert second.date > first.date

    assert np.array_equal(
        second.inventory["opening_stock"].to_numpy(),
        (first.inventory["closing_stock"] + second.inventory["units_received"]).to_numpy(),
    )


def test_duplicate_date_rejected(orchestrator, start_date):

    orchestrator.step(start_date)

    with pytest.raises(ValueError):
        orchestrator.step(start_date)


def test_skipped_date_rejected(orchestrator, start_date):

    orchestrator.step(start_date)

    with pytest.raises(ValueError):
        orchestrator.step(start_date + pd.Timedelta(days=2))


def test_invalid_initial_date(orchestrator, start_date):

    with pytest.raises(ValueError):
        orchestrator.step(start_date + pd.Timedelta(days=1))


def test_previous_competitor_observations(orchestrator, start_date, monkeypatch):

    original_step = orchestrator.pricing_engine.step

    received = []

    def spy(competitor_prices=None):

        received.append(competitor_prices)

        return original_step(competitor_prices)

    monkeypatch.setattr(
        orchestrator.pricing_engine,
        "step",
        spy,
    )

    first = orchestrator.step(start_date)

    orchestrator.step(start_date + pd.Timedelta(days=1))

    assert received[0] is None

    pd.testing.assert_frame_equal(
        received[1],
        first.competitor_prices,
    )


def test_reproducibility(config, start_date):

    first = SimulationOrchestrator(config)
    second = SimulationOrchestrator(config)

    result_a = first.step(start_date)
    result_b = second.step(start_date)

    for name in [
        "prices",
        "competitor_prices",
        "demand",
        "inventory",
        "sales",
        "transactions",
    ]:
        pd.testing.assert_frame_equal(
            getattr(result_a, name),
            getattr(result_b, name),
        )


def test_run_iterator(orchestrator, start_date):

    iterator = orchestrator.run()

    first = next(iterator)
    second = next(iterator)

    assert first.date == start_date

    assert second.date == (start_date + pd.Timedelta(days=1))


def test_failed_step_cannot_be_retried(orchestrator, start_date, monkeypatch):

    def fail(*args, **kwargs):
        raise RuntimeError("Simulated engine failure")

    monkeypatch.setattr(
        orchestrator.transaction_engine,
        "step",
        fail,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated engine failure",
    ):
        orchestrator.step(start_date)

    with pytest.raises(
        RuntimeError,
        match="Simulation state is invalid",
    ):
        orchestrator.step(start_date)
