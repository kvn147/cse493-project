"""Causal audio-only baseline for muffled speech enhancement."""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.transforms as T
from torch.utils.data import DataLoader

from data_track_pipeline import LRS3CausalDataset, causal_collate_fn


class CausalAudioBaselineNet(nn.Module):
    def __init__(self, input_bins: int = 80, hidden_dim: int = 256) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.ConstantPad1d((2, 0), 0),
            nn.Conv1d(input_bins, hidden_dim, kernel_size=3, dilation=1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.ConstantPad1d((4, 0), 0),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, input_bins, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class AudioBaselineTrainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        ).to(self.device)

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in dataloader:
            clean_wav = batch["clean_audio"].to(self.device)
            muffled_wav = batch["muffled_audio"].to(self.device)

            x_muffled = torch.log(self.mel_transform(muffled_wav) + 1e-6)
            y_clean = torch.log(self.mel_transform(clean_wav) + 1e-6)

            self.optimizer.zero_grad()
            predictions = self.model(x_muffled)
            loss = self.criterion(predictions, y_clean)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / max(len(dataloader), 1)


def build_dataloader(
    data_dir: str | None,
    hf_dataset: str,
    batch_size: int,
    max_samples: int | None,
    max_audio_samples: int | None,
    num_workers: int,
) -> DataLoader:
    dataset = LRS3CausalDataset(
        data_dir=data_dir,
        hf_dataset=hf_dataset,
        max_samples=max_samples,
        max_audio_samples=max_audio_samples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=causal_collate_fn,
        num_workers=num_workers,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the causal audio-only baseline.")
    parser.add_argument(
        "--data-dir",
        default="./data/raw/lrs3_test",
        help="local parquet/arrow export of mattymchen/lrs3-test.",
    )
    parser.add_argument(
        "--hf-dataset",
        default="mattymchen/lrs3-test",
        help="Hugging Face dataset id used when --data-dir is missing.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit dataset rows",
    )
    parser.add_argument(
        "--max-audio-samples",
        type=int,
        default=32000,
        help="Crop each clip to this many samples (2 s at 16 kHz by default).",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir if args.data_dir and os.path.exists(args.data_dir) else None

    if data_dir is None:
        print(f"Local data dir not found; streaming {args.hf_dataset} from Hugging Face.")

    loader = build_dataloader(
        data_dir=data_dir,
        hf_dataset=args.hf_dataset,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        max_audio_samples=args.max_audio_samples,
        num_workers=args.num_workers,
    )

    baseline_network = CausalAudioBaselineNet(input_bins=80, hidden_dim=args.hidden_dim)
    trainer = AudioBaselineTrainer(model=baseline_network, lr=args.lr)

    print(f"Device: {trainer.device}")
    print(f"Dataset size: {len(loader.dataset)} samples")
    print("Starting baseline training...")

    for epoch in range(1, args.epochs + 1):
        avg_loss = trainer.train_epoch(loader)
        print(f"Epoch {epoch}/{args.epochs} | Baseline Audio Reconstruction Loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()
