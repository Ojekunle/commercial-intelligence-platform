from pathlib import Path

import pandas as pd


class MatchingEvaluationSampler:
    """Create reproducible scenario-stratified evaluation samples."""

    def __init__(
        self,
        samples_per_scenario: int = 30,
        seed: int = 42,
    ):

        if samples_per_scenario <= 0:
            raise ValueError(
                "samples_per_scenario must be positive"
            )

        self.samples_per_scenario = samples_per_scenario
        self.seed = seed

    def sample(
        self,
        listings: pd.DataFrame,
        ground_truth: pd.DataFrame,
    ) -> pd.DataFrame:

        for name, dataset in (
            ("listings", listings),
            ("ground_truth", ground_truth),
        ):

            if "listing_id" not in dataset.columns:
                raise ValueError(
                    f"Missing listing_id in {name}"
                )

            if dataset["listing_id"].isna().any():
                raise ValueError(
                    f"Missing listing IDs in {name}"
                )

            if not dataset["listing_id"].is_unique:
                raise ValueError(
                    f"Duplicate listing IDs in {name}"
                )

        if set(listings["listing_id"]) != set(
            ground_truth["listing_id"]
        ):

            raise ValueError(
                "Listings and ground truth do not align"
            )

        merged = listings.merge(
            ground_truth,
            on="listing_id",
            how="inner",
            validate="one_to_one",
        )

        if merged.empty:
            raise ValueError("Evaluation dataset is empty")

        if merged["scenario"].isna().any():
            raise ValueError("Missing scenario labels")

        samples = []

        for scenario, group in merged.groupby(
            "scenario",
            sort=True,
        ):

            group = group.sort_values("listing_id")

            n_samples = min(
                self.samples_per_scenario,
                len(group),
            )

            selected = group.sample(
                n=n_samples,
                random_state=self.seed,
            ).copy()

            selected["population_count"] = len(group)
            selected["sample_count"] = n_samples

            selected["sampling_weight"] = (
                len(group) / n_samples
            )

            samples.append(selected)

        result = pd.concat(
            samples,
            ignore_index=True,
        )

        return result.sample(
            frac=1,
            random_state=self.seed,
        ).reset_index(drop=True)

    def save(
        self,
        sample: pd.DataFrame,
        output_path: str | Path,
    ) -> Path:

        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        sample.to_csv(
            path,
            index=False,
        )

        return path