import argparse
import logging

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.runner import run_simulation


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="commercial-intelligence",
        description="Commercial Intelligence and Agentic AI Platform",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Generate synthetic commercial datasets",
    )

    simulate_parser.add_argument(
        "--config",
        default="configs/simulation.yaml",
        help="Path to simulation configuration",
    )

    simulate_parser.add_argument(
        "--output-dir",
        default=None,
        help="Override the configured output directory",
    )

    simulate_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging verbosity",
    )

    return parser


def main() -> None:

    parser = build_parser()

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.command == "simulate":
        config = load_config(args.config)

        output_path = run_simulation(
            config=config,
            output_dir=args.output_dir,
        )

        print(f"\nSimulation output: {output_path}")


if __name__ == "__main__":
    main()
