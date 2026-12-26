from time import perf_counter

import pandas as pd

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.transactions import TransactionEngine


def main():
    config = load_config()
    generator = RetailDataGenerator(config)

    print("Generating master datasets...")

    start = perf_counter()

    products = generator.generate_products()
    customers = generator.generate_customers()

    generation_time = perf_counter() - start

    print(f"Products: {len(products):,}")
    print(f"Customers: {len(customers):,}")
    print(f"Generation time: {generation_time:.2f}s")

    start = perf_counter()

    engine = TransactionEngine(config, customers)

    initialization_time = perf_counter() - start

    print(f"Engine initialization: {initialization_time:.2f}s")

    sales = products[
        [
            "product_id",
            "category",
            "base_price_eur",
            "unit_cost_eur",
            "base_daily_demand",
        ]
    ].merge(
        pd.DataFrame({"market_id": list(config.markets)}),
        how="cross",
    )

    sales = sales.rename(columns={"base_price_eur": "selling_price_eur"})

    market_effect = sales["market_id"].map(config.market_demand_multipliers)

    sales["units_sold"] = (sales["base_daily_demand"] * market_effect).round().astype(int)

    total_units = int(sales["units_sold"].sum())

    dates = pd.date_range(
        start=config.simulation.start_date,
        periods=7,
        freq="D",
    )

    timings = []
    total_rows = 0

    print("\nRunning seven-day benchmark...\n")

    for date in dates:
        sales["date"] = date

        start = perf_counter()

        transactions = engine.step(date, sales)

        elapsed = perf_counter() - start

        timings.append(elapsed)
        total_rows += len(transactions)

        assert transactions["quantity"].sum() == total_units

        n_orders = transactions["order_id"].nunique()

        memory_mb = transactions.memory_usage(deep=True).sum() / 1024**2

        print(
            f"{date.date()} | "
            f"{len(transactions):,} rows | "
            f"{n_orders:,} orders | "
            f"{elapsed:.2f}s | "
            f"{memory_mb:.2f} MB"
        )

    total_time = sum(timings)
    average_time = total_time / len(timings)

    simulation_days = (config.simulation.end_date - config.simulation.start_date).days + 1

    print("\n--- Benchmark Summary ---")

    print(f"Total transaction rows: {total_rows:,}")
    print(f"Average daily runtime: {average_time:.3f}s")

    print(f"Throughput: {total_rows / total_time:,.0f} rows/second")

    print(f"Estimated full simulation rows: {total_rows / len(dates) * simulation_days:,.0f}")

    print(
        f"Estimated transaction generation runtime: "
        f"{average_time * simulation_days / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()
