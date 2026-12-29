from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "demo/data/product_catalog.csv":
        "data/product_catalog.csv",

    "demo/data/competitor_listings.csv":
        "data/competitor_listings.csv",

    "demo/evaluation/cascade_results.csv":
        "artifacts/evaluation/v2/cascade_results.csv",

    "demo/evaluation/offer_validation.csv":
        "artifacts/evaluation/v2/offer_validation.csv",
}


def main():

    print("Commercial Intelligence Platform")
    print("Preparing synthetic demonstration data\n")

    missing = [
        source
        for source in FILES
        if not (ROOT / source).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing demo files: {missing}"
        )

    for source, destination in FILES.items():

        source_path = ROOT / source
        destination_path = ROOT / destination

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if destination_path.exists():
            print(f"[SKIPPED] {destination}")
            continue

        copy2(source_path, destination_path)

        print(f"[READY] {destination}")

    print("\nDemo data setup completed.")
    print("No Databricks connection required.")
    print("Existing local data preserved.")


if __name__ == "__main__":
    main()
