"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from first_sentier_bridge_predictor.config import Settings, get_settings


def pytest_configure():
    Path("/tmp/first_sentier_test").mkdir(parents=True, exist_ok=True)


@pytest.fixture
def settings() -> Settings:
    return get_settings(
        env_file=None,
        database_url="sqlite://///tmp/first_sentier_test/test.db",
        ml_model_dir="/tmp/first_sentier_test/models",
        data_dir="/tmp/first_sentier_test/data",
        app_env="test",
    )
