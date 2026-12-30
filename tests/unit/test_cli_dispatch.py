"""Tests for the unified ``textrl`` CLI dispatcher (``textrl.cli.main``)."""
from __future__ import annotations

import pytest

import textrl.cli as cli

SUBCOMMAND_TO_HANDLER = {
    "train": "train_main",
    "merge": "merge_main",
    "eval": "eval_main",
    "dump": "_deprecated_dump",
}


@pytest.fixture
def recorded_calls(monkeypatch):
    """Replace every CLI handler with a recorder and return the calls dict."""
    calls: dict[str, list[str]] = {}

    def install(handler_name: str) -> None:
        def fake(argv=None):
            calls[handler_name] = list(argv)
            return 0

        monkeypatch.setattr(cli, handler_name, fake)

    for handler_name in SUBCOMMAND_TO_HANDLER.values():
        install(handler_name)
    return calls


def test_main_dispatches_each_subcommand_to_its_handler(recorded_calls):
    for subcommand, handler_name in SUBCOMMAND_TO_HANDLER.items():
        assert cli.main([subcommand, "--flag", "value"]) == 0
        assert recorded_calls[handler_name] == ["--flag", "value"]


def test_main_strips_only_the_subcommand(recorded_calls):
    assert cli.main(["merge", "--adapter", "A", "--output", "B"]) == 0
    assert recorded_calls["merge_main"] == ["--adapter", "A", "--output", "B"]
    assert "train_main" not in recorded_calls


def test_main_forwards_unknown_first_argument_to_train(recorded_calls):
    # Bare invocation (no subcommand) keeps the historical behavior.
    assert cli.main(["--config", "cfg.yaml"]) == 0
    assert recorded_calls["train_main"] == ["--config", "cfg.yaml"]


def test_main_train_prefix_still_works(recorded_calls):
    assert cli.main(["train", "--config", "cfg.yaml"]) == 0
    assert recorded_calls["train_main"] == ["--config", "cfg.yaml"]


def test_main_empty_argv_prints_usage_and_returns_2(capsys):
    assert cli.main([]) == 2
    captured = capsys.readouterr()
    for subcommand in SUBCOMMAND_TO_HANDLER:
        assert subcommand in captured.err
    assert captured.out == ""


def test_main_defaults_to_sys_argv(monkeypatch, recorded_calls):
    monkeypatch.setattr(
        cli.sys, "argv", ["textrl", "merge", "--adapter", "A", "--output", "B"]
    )
    assert cli.main() == 0
    assert recorded_calls["merge_main"] == ["--adapter", "A", "--output", "B"]
