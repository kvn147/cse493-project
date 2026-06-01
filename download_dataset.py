"""Download mattymchen/lrs3-test for offline training."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="./data/raw/lrs3_test",
        help="Directory",
    )
    parser.add_argument(
        "--hf-dataset",
        default="mattymchen/lrs3-test",
        help="Hugging Face dataset id.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.hf_dataset, split="train")
    parquet_path = output_dir / "train.parquet"
    dataset.to_parquet(str(parquet_path))

    print(f"Saved {len(dataset)} rows to {parquet_path}")


if __name__ == "__main__":
    main()
