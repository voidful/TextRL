"""CLI entry points: ``textrl`` (unified dispatcher), ``textrl-train``, ``textrl-merge``, ``textrl-eval``, ``textrl-dump`` (deprecated)."""
from __future__ import annotations

import argparse
import importlib
import sys
import warnings
from pathlib import Path
from typing import Any

from textrl.config import ONLINE_ALGOS, PREFERENCE_ALGOS, TextRLConfig


def _load_yaml(path: str) -> dict[str, Any]:
    import yaml
    text = Path(path).read_text(encoding="utf-8")
    try:
        config = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return config


def _import_symbol(ref: str) -> Any:
    """``module.path:attr`` -> attr."""
    if ":" not in ref:
        raise ValueError(f"Expected 'module.path:attr', got {ref!r}")
    mod, attr = ref.split(":", 1)
    return getattr(importlib.import_module(mod), attr)


def _resolve_dataset(spec: str | dict | Any) -> Any:
    """Resolve a dataset spec from YAML.

    Supported forms:
      * ``module:attr`` string - imports and returns the object.
      * ``{"hub": "name", "split": "train"}`` - calls ``datasets.load_dataset``.
      * ``{"jsonl": "path"}`` - loads a jsonl file.
      * Already a ``Dataset`` - returned as-is.
    """
    if isinstance(spec, str):
        return _import_symbol(spec)
    if isinstance(spec, dict):
        if "hub" in spec:
            from textrl.data import from_hub
            return from_hub(spec["hub"], split=spec.get("split", "train"))
        if "jsonl" in spec:
            from textrl.data import from_jsonl
            return from_jsonl(spec["jsonl"], split=spec.get("split", "train"))
        if "list" in spec:
            from textrl.data import from_list
            return from_list(spec["list"])
    return spec


def _validate_local_rows(dataset: Any, algo: str) -> None:
    """Check required values after Arrow has filled missing fields with nulls."""
    if algo in ONLINE_ALGOS:
        fields = ("prompt", "messages")
    elif algo == "kto":
        fields = ("prompt", "completion", "label")
    elif algo == "reward_model":
        fields = ("chosen", "rejected")
    else:
        fields = ("prompt", "chosen", "rejected")

    def populated(value: Any) -> bool:
        return bool(value.strip()) if isinstance(value, str) else isinstance(value, list) and bool(value)

    # Avoid decoding unrelated columns such as images in reward-function inputs.
    columns = [key for key in fields if key in dataset.column_names]
    for number, row in enumerate(dataset.select_columns(columns), start=1):
        if algo in ONLINE_ALGOS:
            if not any(populated(row[key]) for key in columns):
                raise ValueError(f"row {number}: expected a non-empty prompt or messages")
            continue
        for key in fields:
            if key == "label":
                if not isinstance(row[key], bool):
                    raise ValueError(f"row {number}: label must be true or false")
            elif not populated(row[key]):
                raise ValueError(f"row {number}: expected non-empty {key}")
        if "chosen" in fields and "rejected" in fields:
            chosen, rejected = row["chosen"], row["rejected"]
            if isinstance(chosen, str) and isinstance(rejected, str):
                chosen, rejected = chosen.strip(), rejected.strip()
            if chosen == rejected:
                raise ValueError(f"row {number}: chosen and rejected must differ")


def _training_dataset(spec: Any, algo: str, *, local_only: bool, config_dir: Path) -> Any:
    from textrl.data import (
        validate_kto_dataset, validate_preference_dataset,
        validate_prompt_dataset, validate_reward_model_dataset,
    )

    local = False
    if isinstance(spec, dict):
        sources = spec.keys() & {"list", "jsonl", "hub"}
        if len(sources) != 1:
            raise ValueError("choose exactly one source: list, jsonl or hub")
        if "list" in spec and not isinstance(spec["list"], list):
            raise ValueError("list must contain a YAML sequence")
        local = "list" in spec
        if "jsonl" in spec:
            path = Path(spec["jsonl"])
            # Preserve existing working-directory paths before trying the config directory.
            if not path.is_absolute() and not path.is_file() and (config_dir / path).is_file():
                path = config_dir / path
                spec = {**spec, "jsonl": str(path)}
            local = path.is_file()
            if local_only and not local:
                raise ValueError("expected an existing local jsonl file (working or config directory)")
    if local_only and not local:
        raise ValueError("--check accepts only an inline list or a local jsonl file")
    dataset = _resolve_dataset(spec)
    if algo in ONLINE_ALGOS:
        validate = validate_prompt_dataset
    elif algo == "kto":
        validate = validate_kto_dataset
    elif algo == "reward_model":
        validate = validate_reward_model_dataset
    else:
        validate = validate_preference_dataset
    validate(dataset)
    if not len(dataset):
        raise ValueError("the dataset is empty")
    if local:
        _validate_local_rows(dataset, algo)
    return dataset


def train_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("textrl-train")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--check", action="store_true",
                    help="Check YAML and required local dataset fields without loading weights or running user code")
    args = ap.parse_args(argv)

    try:
        raw = _load_yaml(args.config)
        model_spec = raw.pop("model", {})
        dataset_spec = raw.pop("dataset", None)
        reward_spec = raw.pop("reward", None)
        ref_dataset_spec = raw.pop("eval_dataset", None)
        cfg = TextRLConfig.from_dict(raw)
        if not isinstance(model_spec, dict) or not str(model_spec.get("name") or "").strip():
            ap.error("provide model.name in the YAML config")
        if dataset_spec is None:
            ap.error("provide a dataset in the YAML config")
        if cfg.algo in ONLINE_ALGOS and not reward_spec:
            ap.error(f"{cfg.algo} requires a reward (module:attr)")
        config_dir = Path(args.config).parent
        train_dataset = _training_dataset(dataset_spec, cfg.algo, local_only=args.check, config_dir=config_dir)
        eval_dataset = None
        if ref_dataset_spec is not None:
            try:
                eval_dataset = _training_dataset(
                    ref_dataset_spec, cfg.algo, local_only=args.check, config_dir=config_dir
                )
            except (OSError, TypeError, ValueError) as exc:
                ap.error(f"eval_dataset: {exc}")
    except (OSError, TypeError, ValueError) as exc:
        ap.error(str(exc))

    if args.check:
        print(f"{cfg.algo}: train={len(train_dataset)} eval={len(eval_dataset) if eval_dataset is not None else 0}")
        print("Required local dataset fields OK. Model and reward were not loaded or tested.")
        return 0

    from textrl.config import PREFERENCE_PAIRWISE_ALGOS
    from textrl.models import load_model
    needs_ref = (
        cfg.peft is None
        and cfg.algo in (PREFERENCE_PAIRWISE_ALGOS | {"kto", "rloo", "reinforce_pp"})
    )
    model, tokenizer, ref_model = load_model(
        model_spec.pop("name"),
        peft=cfg.peft,
        quantization=cfg.quantization,
        load_ref=needs_ref,
        **model_spec,
    )

    reward = None
    if reward_spec is not None:
        reward = (
            [_import_symbol(r) for r in reward_spec]
            if isinstance(reward_spec, list)
            else _import_symbol(reward_spec)
        )

    if cfg.algo in ONLINE_ALGOS:
        from textrl.trainers.online import OnlineTrainer
        trainer = OnlineTrainer(
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            reward=reward,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            config=cfg,
        )
    elif cfg.algo in PREFERENCE_ALGOS:
        from textrl.trainers.preference import PreferenceTrainer
        trainer = PreferenceTrainer(
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            config=cfg,
        )
    elif cfg.algo == "reward_model":
        from textrl.trainers.reward_model import RewardModelTrainer
        trainer = RewardModelTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            config=cfg,
        )
    else:
        raise ValueError(f"Unknown algo {cfg.algo}")

    trainer.train()
    return 0


def merge_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("textrl-merge")
    ap.add_argument("--adapter", required=True, help="Trained adapter directory")
    ap.add_argument("--output", required=True, help="Output merged-model directory")
    ap.add_argument("--base-model", default=None, help="Override base model path")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args(argv)

    from textrl.utils.merge import merge_adapter
    out = merge_adapter(
        adapter_dir=args.adapter,
        output_dir=args.output,
        base_model=args.base_model,
        torch_dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
    )
    print(f"Merged checkpoint written to {out}")
    return 0


def eval_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("textrl-eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, help="module:attr | hub:name | jsonl:path")
    ap.add_argument("--reward", required=True, help="module:attr")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto")
    model.eval()

    ds = _resolve_dataset(_parse_dataset_spec(args.dataset))
    reward = _import_symbol(args.reward)

    prompts = list(ds["prompt"])
    completions: list[str] = []
    for i in range(0, len(prompts), args.batch_size):
        batch = prompts[i : i + args.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=args.temperature > 0,
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        completions.extend(tok.batch_decode(gen, skip_special_tokens=True))

    scores = reward(prompts, completions)
    mean = sum(scores) / len(scores)
    print(f"samples={len(prompts)} mean_reward={mean:.4f} min={min(scores):.4f} max={max(scores):.4f}")
    return 0


def _parse_dataset_spec(s: str) -> str | dict[str, str]:
    if s.startswith("hub:"):
        return {"hub": s.split(":", 1)[1]}
    if s.startswith("jsonl:"):
        return {"jsonl": s.split(":", 1)[1]}
    return s  # module:attr


def _deprecated_dump(argv: list[str] | None = None) -> int:
    warnings.warn(
        "'textrl-dump' is deprecated; use 'textrl-merge' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    ap = argparse.ArgumentParser("textrl-dump (deprecated)")
    ap.add_argument("--model", dest="base_model", help="Base model (pre-RL)", default=None)
    ap.add_argument("--rl", dest="adapter", required=True, help="RL-trained adapter/checkpoint dir")
    ap.add_argument("--dump", dest="output", required=True, help="Output directory")
    args = ap.parse_args(argv)
    return merge_main(
        ["--adapter", args.adapter, "--output", args.output]
        + (["--base-model", args.base_model] if args.base_model else [])
    )


def main(argv: list[str] | None = None) -> int:
    """Unified ``textrl`` entry point.

    Dispatches ``textrl <subcommand> ...`` to the matching handler with the
    subcommand removed. Any other first argument (e.g. ``--config cfg.yaml``)
    is forwarded to ``train_main`` unchanged, preserving the historical bare
    invocation ``python -m textrl.cli --config cfg.yaml``.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print(
            "usage: textrl {train,merge,eval,dump} [options]\n"
            "  train  fine-tune from a YAML config (see textrl-train --help)\n"
            "  merge  merge a trained adapter into its base model (see textrl-merge --help)\n"
            "  eval   generate and score completions (see textrl-eval --help)\n"
            "  dump   deprecated alias for merge (see textrl-dump --help)",
            file=sys.stderr,
        )
        return 2
    handlers = {
        "train": train_main,
        "merge": merge_main,
        "eval": eval_main,
        "dump": _deprecated_dump,
    }
    handler = handlers.get(args[0])
    if handler is None:
        return train_main(args)
    return handler(args[1:])


if __name__ == "__main__":  # pragma: no cover
    # Also support the documented accelerate launch -m textrl.cli train form.
    sys.exit(main())
