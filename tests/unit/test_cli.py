import sys
from unittest.mock import patch

import pytest


def test_deprecated_dump_emits_warning():
    from textrl.cli import _deprecated_dump

    with patch("textrl.cli.merge_main", return_value=0) as m:
        with pytest.warns(DeprecationWarning):
            rc = _deprecated_dump(["--rl", "adapter_dir", "--dump", "out"])
        assert rc == 0
        m.assert_called_once()
        args = m.call_args[0][0]
        assert "--adapter" in args and "adapter_dir" in args
        assert "--output" in args and "out" in args


def test_train_main_requires_config():
    from textrl.cli import train_main

    with pytest.raises(SystemExit):
        train_main([])


def _config(tmp_path, **overrides):
    import yaml
    config = dict(algo="dpo", model={"name": "unused"}, output_dir="out",
                  dataset={"list": [{"prompt": "問", "chosen": "對", "rejected": "錯"}]})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**config, **overrides}), encoding="utf-8")
    return ["--config", str(path)]


def test_local_check_does_not_load_model_or_import_user_reward(tmp_path, capsys):
    from textrl.cli import train_main

    args = _config(tmp_path, algo="grpo", reward="unavailable:score", dataset={"list": ["hello"]})
    with patch("textrl.models.load_model") as load:
        assert train_main(args + ["--check"]) == 0
        load.assert_not_called()
    assert "grpo: train=1 eval=0" in capsys.readouterr().out


@pytest.mark.parametrize("spec", [{"hub": "example/test"}, "module:data", {"jsonl": "https://example.org/a"}])
def test_check_rejects_remote_or_executable_sources(tmp_path, spec):
    from textrl.cli import train_main

    with patch("textrl.cli._resolve_dataset") as resolve, pytest.raises(SystemExit) as exc:
        train_main(_config(tmp_path, dataset=spec) + ["--check"])
    assert exc.value.code == 2
    resolve.assert_not_called()


@pytest.mark.parametrize("name", ["dataset", "eval_dataset"])
def test_broken_pair_is_rejected_before_normal_model_load(tmp_path, name, capsys):
    from textrl.cli import train_main

    with patch("textrl.models.load_model") as load, pytest.raises(SystemExit) as exc:
        train_main(_config(tmp_path, **{name: {"list": [{"prompt": "p", "chosen": "c"}]}}))
    assert exc.value.code == 2
    assert "rejected" in capsys.readouterr().err
    load.assert_not_called()


def test_local_jsonl_check_and_normal_training_dispatch(tmp_path):
    from textrl.cli import train_main

    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n')
    args = _config(tmp_path, dataset={"jsonl": str(pairs)})
    assert train_main(args + ["--check"]) == 0
    with patch("textrl.models.load_model", return_value=(1, 2, 3)), \
            patch("textrl.trainers.preference.PreferenceTrainer") as trainer:
        assert train_main(args) == 0
        assert len(trainer.call_args.kwargs["train_dataset"]) == 1
        trainer.return_value.train.assert_called_once()


@pytest.mark.parametrize("name", ["dataset", "eval_dataset"])
@pytest.mark.parametrize("check", [True, False])
def test_incomplete_second_jsonl_row_fails_before_loading(tmp_path, capsys, name, check):
    from textrl.cli import train_main

    (tmp_path / "pairs.jsonl").write_text(
        '{"prompt":"p","chosen":"c","rejected":"r"}\n'
        '{"prompt":"q","chosen":"c"}\n', encoding="utf-8"
    )
    args = _config(tmp_path, **{name: {"jsonl": "pairs.jsonl"}})
    with patch("textrl.models.load_model") as load, pytest.raises(SystemExit) as exc:
        train_main(args + (["--check"] if check else []))
    assert exc.value.code == 2
    load.assert_not_called()
    err = capsys.readouterr().err
    assert "row 2" in err and "rejected" in err
    if name == "eval_dataset":
        assert "eval_dataset" in err


def test_working_directory_still_takes_priority(tmp_path, monkeypatch, capsys):
    from textrl.cli import train_main

    cwd = tmp_path / "run"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    (tmp_path / "pairs.jsonl").write_text('{"prompt":"q","chosen":"c"}\n')
    (cwd / "pairs.jsonl").write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n')
    assert train_main(_config(tmp_path, dataset={"jsonl": "pairs.jsonl"}) + ["--check"]) == 0
    assert "train=1" in capsys.readouterr().out


@pytest.mark.parametrize("algo,valid,invalid,field", [
    ("grpo", "hello", "   ", "prompt"),
    ("grpo", {"messages": [{"role": "user", "content": "a"}]}, {"messages": []}, "messages"),
    ("kto", {"prompt": "p", "completion": "c", "label": False}, {"prompt": "p", "completion": "c"}, "label"),
    ("reward_model", {"chosen": "a", "rejected": "r"}, {"chosen": "a", "rejected": " "}, "rejected"),
])
def test_local_rows_require_values_even_when_all_columns_exist(tmp_path, capsys, algo, valid, invalid, field):
    from textrl.cli import train_main

    def check(rows):
        return train_main(_config(tmp_path, algo=algo, reward="unused:score",
                                  dataset={"list": rows}) + ["--check"])

    assert check([valid]) == 0
    with pytest.raises(SystemExit) as exc:
        check([valid, invalid])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "row 2" in err and field in err


@pytest.mark.parametrize("algo", ["dpo", "reward_model"])
@pytest.mark.parametrize("pair", [
    ("四", " 四 "),
    ([{"role": "assistant", "content": "yes"}], [{"role": "assistant", "content": "yes"}]),
])
def test_identical_pair_rejected_before_loading_model(tmp_path, capsys, algo, pair):
    from textrl.cli import train_main

    row = {"prompt": "2+2", "chosen": pair[0], "rejected": pair[1]}
    args = _config(tmp_path, algo=algo, dataset={"list": [row]})
    for flags in (["--check"], []):
        with patch("textrl.models.load_model") as load, pytest.raises(SystemExit) as exc:
            train_main(args + flags)
        assert exc.value.code == 2
        assert "row 1: chosen and rejected must differ" in capsys.readouterr().err
        load.assert_not_called()
