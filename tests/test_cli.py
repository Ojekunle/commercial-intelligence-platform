import pytest

from commercial_intelligence.cli import build_parser


def test_simulate_command():

    parser = build_parser()

    args = parser.parse_args(["simulate"])

    assert args.command == "simulate"
    assert args.config == "configs/simulation.yaml"
    assert args.output_dir is None
    assert args.log_level == "INFO"


def test_custom_configuration():

    parser = build_parser()

    args = parser.parse_args(
        [
            "simulate",
            "--config",
            "configs/simulation_test.yaml",
            "--output-dir",
            "data/test_runs",
            "--log-level",
            "DEBUG",
        ]
    )

    assert args.config == "configs/simulation_test.yaml"
    assert args.output_dir == "data/test_runs"
    assert args.log_level == "DEBUG"


def test_missing_command():

    parser = build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args([])

    assert error.value.code == 2


def test_invalid_command():

    parser = build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(["invalid"])

    assert error.value.code == 2


def test_invalid_log_level():

    parser = build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(
            [
                "simulate",
                "--log-level",
                "INVALID",
            ]
        )

    assert error.value.code == 2


def test_help_command(capsys):

    parser = build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--help"])

    assert error.value.code == 0

    output = capsys.readouterr().out

    assert "simulate" in output
    assert "commercial-intelligence" in output
