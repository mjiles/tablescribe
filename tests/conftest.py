"""Tests never call the real Claude Code CLI, even when it is installed."""
import pytest


@pytest.fixture(autouse=True)
def _no_real_claude(monkeypatch):
    from tablescribe import cli, roles
    monkeypatch.setattr(roles, "claude_available", lambda: False)
    monkeypatch.setattr(cli, "claude_available", lambda: False)
