"""Evaluate a saved copying model on the manuscript's three conditions."""

import argparse
import csv
import json
import os
from pathlib import Path
import random


CONDITIONS = (("iid", 0), ("L100", 100), ("identical", float("inf")))
PRIME_QK_METRICS = ("payload_char_accuracy", "payload_exact_accuracy", "eos_accuracy")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing args.json and latest/")
    parser.add_argument("--min-length", type=int, help="Default: 1 for baselines, 8 for VO and prime-period Q/K")
    parser.add_argument("--max-length", type=int, help="Inclusive; default: 2993 for baselines, 10000 for VO and prime-period Q/K")
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--query-chunk-size", type=int, help="Prime-period Q/K only (default: 1024)")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation RNG seed, separate from training seed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--dry-run", action="store_true")
    cli = parser.parse_args(argv)
    saved = json.loads((cli.run_dir / "args.json").read_text())
    prime_qk = saved["model"] == "QK_prime_1_no_scalar"
    prime_grid = prime_qk or saved["model"] == "VO_1_no_scalar"
    if cli.query_chunk_size is not None and (not prime_qk or cli.query_chunk_size < 1):
        parser.error("--query-chunk-size must be positive and is only supported for prime-period Q/K")
    if prime_qk and saved.get("prime_start", 5) != 5:
        parser.error("The Prime-period Q/K control starts its prime periods at 5")
    chunk_size = cli.query_chunk_size or 1024
    first = cli.min_length if cli.min_length is not None else (8 if prime_grid else 1)
    last = cli.max_length if cli.max_length is not None else (10000 if prime_grid else 2993)
    if first < 1 or last < first or cli.step < 1:
        parser.error("Require 1 <= min-length <= max-length and step >= 1")
    saved.update(min_eval_len=first, max_eval_len=last + 1, eval_step_size=cli.step,
                 eval_batch_size=1, eval_num_batches=3, eval_repeats=32,
                 eval_switch_lower=None, eval_switch_upper=None)
    lengths = list(range(first, last + 1, cli.step))
    samples = saved["eval_batch_size"] * saved["eval_num_batches"] * saved["eval_repeats"]
    if cli.dry_run:
        metadata = dict(model=saved["model"], training_seed=saved.get("seed"),
                        evaluation_seed=cli.seed, min_length=first, max_length=last,
                        length_count=len(lengths), examples_per_length=samples,
                        checkpoint="latest", conditions=[name for name, _ in CONDITIONS])
        if prime_qk:
            metadata.update(query_chunk_size=chunk_size, diagnostics=PRIME_QK_METRICS)
        print(json.dumps(metadata, indent=2))
        return
    if cli.output.exists():
        raise FileExistsError(f"Refusing to overwrite {cli.output}")
    os.environ["WANDB_MODE"] = cli.wandb_mode
    import numpy as np
    import torch
    from .utils.data_utils import get_tokenizer
    from .utils.model_utils import load_model

    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli.seed)
    args = argparse.Namespace(**saved)
    tokenizer, tokens, _ = get_tokenizer(args)
    model = load_model(str(cli.run_dir / "latest"), args, tokenizer)
    model.eval()
    fields = ("model", "seed", "evaluation_seed", "distribution",
              "string_length", "string_accuracy", "character_accuracy")
    if prime_qk:
        from .utils.prime_qk_eval import evaluate_cell, install_chunked_attention
        install_chunked_attention(model, chunk_size)
        fields += PRIME_QK_METRICS
    else:
        import wandb
        from .utils.test_utils import evaluation
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    with cli.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (condition, parameter) in enumerate(CONDITIONS):
            record = dict(model=args.model, seed=saved.get("seed", ""),
                          evaluation_seed=cli.seed, distribution=condition)
            if prime_qk:
                for length in lengths:
                    metrics = evaluate_cell(
                        model, tokenizer, seed=cli.seed, condition_index=index,
                        block_parameter=parameter, length=length, samples=samples,
                    )
                    writer.writerow(dict(record, string_length=length, **metrics))
                    stream.flush()
                continue
            args.eval_L = parameter
            wandb.init(project="copy_evaluation", name=f"{cli.run_dir.name}-{condition}",
                       config=vars(args), reinit=True)
            try:
                accuracies, char_accuracies = evaluation(args, model, tokenizer, tokens, model_type="latest")
                for length, accuracy, char_accuracy in zip(lengths, accuracies, char_accuracies):
                    writer.writerow(dict(record, string_length=length, string_accuracy=accuracy,
                                         character_accuracy=char_accuracy))
                stream.flush()
            finally:
                wandb.finish()


if __name__ == "__main__":
    main()
