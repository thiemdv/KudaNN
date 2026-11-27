"""Pytest configuration for KudaNN protected correctness suite."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-backend",
        action="append",
        default=[],
        help="Fail the test run if the named KNN backend is not discovered (repeatable).",
    )
