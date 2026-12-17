"""Command line for detection, training and local benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

TRAINING = Path("../anagram-training")
BENCHMARK = Path("../anagram-bench")


def datasets(p, optional=False):
    p.add_argument(
        "--training",
        type=Path,
        default=None if optional else TRAINING,
        help="Path to anagram-training",
    )
    p.add_argument(
        "--benchmark",
        type=Path,
        default=None if optional else BENCHMARK,
        help="Path to anagram-bench",
    )


def output(p):
    p.add_argument("--output", type=Path, help="Save the complete JSON result here")


def inference(p, *, evaluate=False):
    models = "anagram-0.4b (default), anagram-0.8b or a local model directory"
    if evaluate:
        models += ". With --predictions, sets the report label (default: custom)"
    p.add_argument("--model", default=None if evaluate else "anagram-0.4b", help=models)
    p.add_argument("--device", default="cpu", help="Torch device, CPU by default")
    p.add_argument("--graphs", action="store_true", help="Use CUDA graphs with Ettin")


def scoring(p, *, evaluate=False):
    p.add_argument(
        "--benchmark", type=Path, default=BENCHMARK, help="Dataset directory (default: %(default)s)"
    )
    inference(p, evaluate=evaluate)


def parser():
    root = argparse.ArgumentParser(prog="anagram", description=__doc__)
    root.add_argument("--version", action="version", version=f"anagram {__version__}")
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate", help="Run a checkpoint or evaluate your own predictions")
    scoring(p, evaluate=True)
    p.add_argument(
        "--predictions",
        type=Path,
        help="Use your own calibration.parquet and test.parquet from this directory",
    )
    p.add_argument(
        "--budget",
        type=float,
        default=0.01,
        help="Maximum false positive rate on calibration originals (default: 0.01)",
    )
    p.add_argument("--tables", type=Path, help="Write detailed CSV tables to this folder")
    output(p)

    p = sub.add_parser("verify", help="Validate manifests, labels, membership and split separation")
    datasets(p, optional=True)
    p.add_argument(
        "--deep",
        action="store_true",
        help="Check normalized document and passage overlap for all texts",
    )
    p.add_argument(
        "--near-duplicates",
        action="store_true",
        help="Check cross-split word overlap at Jaccard >= 0.80. Install the overlap extra.",
    )
    p.add_argument(
        "--workers", type=int, default=4, help="Number of preprocessing workers for --deep"
    )
    output(p)

    p = sub.add_parser("detect", help="Predict the authorship of a UTF-8 file or standard input")
    p.add_argument("file", type=Path, help="Use - to read standard input")
    inference(p)
    p.add_argument(
        "--assume-english",
        action="store_true",
        help="Skip the fastText language check for known English inputs",
    )
    output(p)

    p = sub.add_parser("score", help="Create benchmark predictions with a detector checkpoint")
    scoring(p)
    p.add_argument("--split", choices=["test", "calibration"], help="Defaults to both splits")
    p.add_argument("--output", type=Path, required=True, help="Local prediction directory")

    p = sub.add_parser("train", help="Train, select and calibrate a detector")
    datasets(p)
    p.add_argument("--config", type=Path, required=True, help="Ettin or Qwen recipe YAML")
    p.add_argument("--output", type=Path, required=True, help="Local run directory")
    p.add_argument(
        "--mode",
        choices=["full", "smoke"],
        default="full",
        help="Full dataset (default) or a small end-to-end run",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cpu", help="Torch device, CPU by default")
    p.add_argument("--extra", type=Path, help="A generated.parquet training extension")
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build tokens and print counts, without training",
    )

    p = sub.add_parser("generate", help="Plan writing requests or label responses for one split")
    p.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="train",
        help="Use training requests (default) or build requests from held-out originals",
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--training", type=Path, help="Training dataset for --split train")
    source.add_argument("--benchmark", type=Path, help="Benchmark dataset for --split dev or test")
    p.add_argument("--config", type=Path, required=True, help="Generator YAML")
    p.add_argument("--output", type=Path, required=True, help="Private output directory")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--responses", type=Path, help="Use local stage responses and clause ends")
    g.add_argument(
        "--execute",
        action="store_true",
        help="Send requests to OpenRouter using OPENROUTER_API_KEY. May incur charges.",
    )

    return root


def dispatch(args):
    if args.command == "verify" and args.training is None and args.benchmark is None:
        args.training, args.benchmark = TRAINING, BENCHMARK
    if args.command == "evaluate":
        from .data import write_json
        from .evaluation.report import evaluate, render

        report = evaluate(
            args.benchmark,
            model=args.model,
            predictions=args.predictions,
            budget=args.budget,
            device=args.device,
            graphs=args.graphs,
        )
        if args.output:
            write_json(args.output, report)
        if args.tables:
            from .evaluation.tables import export

            export(report, args.tables)
        print(render(report))
    elif args.command == "verify":
        from .verify import verify

        return verify(
            args.training,
            args.benchmark,
            deep=args.deep,
            near_duplicates=args.near_duplicates,
            workers=args.workers,
        )
    elif args.command == "detect":
        from .detector.checkpoints import load_model
        from .detector.inference import detect

        text = sys.stdin.read() if str(args.file) == "-" else args.file.read_bytes().decode("utf-8")
        return detect(
            load_model(args.model, args.device, graphs=args.graphs),
            text,
            assume_english=args.assume_english,
        )
    elif args.command == "score":
        from .evaluation.score import run

        run(
            args.benchmark,
            args.model,
            args.output,
            args.device,
            args.split,
            args.graphs,
        )
    elif args.command == "train":
        from .training.run import run

        dest = run(
            args.config,
            args.training,
            args.benchmark,
            args.output,
            mode=args.mode,
            workers=args.workers,
            device=args.device,
            extra=args.extra,
            prepare_only=args.prepare_only,
        )
        if args.prepare_only:
            return {
                "tokens": str(dest),
                "mode": args.mode,
                "counts": json.loads((args.output / "tokens.json").read_text(encoding="utf-8")),
            }
        return {"model": str(dest), "mode": args.mode}
    elif args.command == "generate":
        from .generation.run import run

        if args.split == "train" and args.benchmark is not None:
            raise ValueError("--benchmark requires --split dev or --split test")
        if args.split != "train" and args.training is not None:
            raise ValueError("--training only applies to --split train")
        training, benchmark = args.training or TRAINING, args.benchmark or BENCHMARK
        if any(args.output.resolve().is_relative_to(p.resolve()) for p in (training, benchmark)):
            raise ValueError("Choose a private output directory outside both datasets")
        result = run(
            args.config,
            training if args.split == "train" else benchmark,
            args.output,
            split=args.split,
            responses=args.responses,
            execute=args.execute,
        )
        print(json.dumps(result, indent=2))


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        result = dispatch(args)
        if result is not None:
            if getattr(args, "output", None) and args.command != "train":
                from .data import write_json

                write_json(args.output, result)
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, FileNotFoundError, RuntimeError, ImportError, OSError) as error:
        msg = str(error)
        if isinstance(error, ImportError):
            msg += ". See the install options in README.md for this command and model."
        cli.exit(2, f"anagram: {msg}\n")
