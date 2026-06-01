"""Generate report figures from the audio baseline pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio.transforms as T

from data_track_pipeline import LRS3CausalDataset, apply_muffling_lpf
from audio_baseline import CausalAudioBaselineNet

REPORT_DIR = Path(__file__).resolve().parent
FIG_DIR = REPORT_DIR / "figures"
DATA_DIR = ROOT / "data" / "raw" / "lrs3_test"

TRAINING_LOG = {
    "smoke_test": {"samples": 64, "epochs": 1, "losses": [49.8768]},
    "full_train": {
        "samples": 1321,
        "epochs": 5,
        "losses": [42.2546, 33.5184, 28.5101, 21.6477, 13.9138],
    },
}


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves() -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    full_epochs = np.arange(1, len(TRAINING_LOG["full_train"]["losses"]) + 1)
    full_losses = TRAINING_LOG["full_train"]["losses"]

    ax.plot(full_epochs, full_losses, marker="o", linewidth=2.2, label="Full train (1,321 clips)")
    ax.scatter([1], TRAINING_LOG["smoke_test"]["losses"], color="#d95f02", s=70, zorder=3)
    ax.annotate(
        "Smoke test (64 clips)",
        xy=(1, TRAINING_LOG["smoke_test"]["losses"][0]),
        xytext=(1.35, 46),
        arrowprops={"arrowstyle": "->", "color": "#666"},
        fontsize=9,
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean log-mel MSE")
    ax.set_title("Audio-Only Baseline Training Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, "fig1_training_loss.png")


def plot_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axis("off")
    boxes = [
        ("Muffled\nWaveform", 0.02, "#dbeafe"),
        ("Log-Mel\nSpectrogram", 0.18, "#bfdbfe"),
        ("Causal TCN\n(d=1, d=2)", 0.40, "#93c5fd"),
        ("Predicted\nClean Mel", 0.62, "#bfdbfe"),
        ("MSE vs\nClean Mel", 0.82, "#dbeafe"),
    ]
    for label, x, color in boxes:
        ax.add_patch(plt.Rectangle((x, 0.35), 0.14, 0.3, fc=color, ec="#1e3a8a", lw=1.5))
        ax.text(x + 0.07, 0.50, label, ha="center", va="center", fontsize=10, weight="bold")
        if x < 0.75:
            ax.annotate("", xy=(x + 0.155, 0.50), xytext=(x + 0.14, 0.50),
                        arrowprops={"arrowstyle": "->", "lw": 1.8})
    ax.text(0.5, 0.08, "Past-only padding at every conv layer (causal, streaming-safe)", ha="center", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _save(fig, "fig2_architecture.png")


def plot_waveform_and_spectrum(sample_idx: int = 0) -> None:
    dataset = LRS3CausalDataset(data_dir=str(DATA_DIR), max_audio_samples=32000)
    sample = dataset[sample_idx]
    clean = sample["clean_audio"].numpy()
    muffled = sample["muffled_audio"].numpy()
    t = np.arange(len(clean)) / dataset.sample_rate

    freqs = np.fft.rfftfreq(len(clean), d=1 / dataset.sample_rate)
    clean_mag = np.abs(np.fft.rfft(clean))
    muffled_mag = np.abs(np.fft.rfft(muffled))

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))

    axes[0, 0].plot(t, clean, color="#1d4ed8", linewidth=0.8)
    axes[0, 0].set_title("Clean Waveform")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")

    axes[0, 1].plot(t, muffled, color="#b45309", linewidth=0.8)
    axes[0, 1].set_title("Muffled Waveform (2 kHz LPF)")
    axes[0, 1].set_xlabel("Time (s)")

    axes[1, 0].plot(freqs, 20 * np.log10(clean_mag + 1e-8), color="#1d4ed8", linewidth=0.8)
    axes[1, 0].set_xlim(0, 8000)
    axes[1, 0].set_title("Clean Magnitude Spectrum")
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Magnitude (dB)")

    axes[1, 1].plot(freqs, 20 * np.log10(muffled_mag + 1e-8), color="#b45309", linewidth=0.8)
    axes[1, 1].axvline(2000, color="#dc2626", linestyle="--", label="2 kHz cutoff")
    axes[1, 1].set_xlim(0, 8000)
    axes[1, 1].set_title("Muffled Magnitude Spectrum")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle(f"LRS3 Sample {sample_idx}: Clean vs. Simulated Muffled Input", fontsize=12, weight="bold")
    _save(fig, "fig3_waveform_spectrum.png")


def plot_mel_reconstruction(sample_idx: int = 0) -> None:
    dataset = LRS3CausalDataset(data_dir=str(DATA_DIR), max_audio_samples=32000)
    sample = dataset[sample_idx]

    mel = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)
    x = torch.log(mel(sample["muffled_audio"].unsqueeze(0)) + 1e-6)
    y = torch.log(mel(sample["clean_audio"].unsqueeze(0)) + 1e-6)

    model = CausalAudioBaselineNet(input_bins=80, hidden_dim=128)
    model.eval()
    with torch.no_grad():
        pred = model(x)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    titles = ["Input (Muffled Mel)", "Target (Clean Mel)", "Untrained Model Output"]
    mats = [x.squeeze().numpy(), y.squeeze().numpy(), pred.squeeze().numpy()]
    for ax, title, mat in zip(axes, titles, mats):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Mel bin")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Log-Mel Feature Space Before Training (Epoch 0)", fontsize=12, weight="bold")
    _save(fig, "fig4_mel_untrained.png")


def plot_loss_improvement() -> None:
    start = TRAINING_LOG["full_train"]["losses"][0]
    end = TRAINING_LOG["full_train"]["losses"][-1]
    reduction = (start - end) / start * 100

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Epoch 1", "Epoch 5"], [start, end], color=["#64748b", "#16a34a"], width=0.55)
    ax.set_ylabel("Mean log-mel MSE")
    ax.set_title("Spectral Reconstruction Error Reduction")
    for bar, val in zip(bars, [start, end]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.2f}", ha="center")
    ax.text(0.5, max(start, end) * 0.55, f"{reduction:.1f}% relative reduction", ha="center", fontsize=12, weight="bold")
    _save(fig, "fig5_loss_reduction.png")


def write_metrics_json() -> None:
    start = TRAINING_LOG["full_train"]["losses"][0]
    end = TRAINING_LOG["full_train"]["losses"][-1]
    metrics = {
        **TRAINING_LOG,
        "relative_loss_reduction_pct": round((start - end) / start * 100, 2),
    }
    (REPORT_DIR / "experiment_metrics.json").write_text(json.dumps(metrics, indent=2))


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Expected local dataset at {DATA_DIR}. Run download_dataset.py first.")

    plot_training_curves()
    plot_architecture()
    plot_waveform_and_spectrum(sample_idx=0)
    plot_mel_reconstruction(sample_idx=0)
    plot_loss_improvement()
    write_metrics_json()
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
