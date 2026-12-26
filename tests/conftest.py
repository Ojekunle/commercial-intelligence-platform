import pytest

from commercial_intelligence.config import load_config


@pytest.fixture
def config():
    return load_config("configs/simulation_test.yaml")
