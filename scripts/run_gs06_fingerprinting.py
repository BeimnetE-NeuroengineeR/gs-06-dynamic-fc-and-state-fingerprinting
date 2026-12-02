import shutil, subprocess
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, pandas as pd

RESULTS_DIR, FIGURES_DIR = Path("results"), Path("figures")
JULIA_SRC = Path("src/dynamic_fc_fingerprinting.jl")

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True); FIGURES_DIR.mkdir(exist_ok=True)
    out_csv = RESULTS_DIR / "dynamic_fc_fingerprinting.csv"
    assert shutil.which("julia") and JULIA_SRC.exists(), "Julia runtime and src/dynamic_fc_fingerprinting.jl required."
    subprocess.run(["julia", str(JULIA_SRC), str(out_csv)], check=True)
    df = pd.read_csv(out_csv)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)
    x = np.arange(len(df))
    w = 0.36
    axes[0].bar(x - w/2, df["fc_fingerprint_acc"], width=w, label="FC Fingerprint Acc", color="#264653")
    axes[0].bar(x + w/2, df["fc_stability_r"], width=w, label="Run1-Run2 FC r", color="#4C72B0")
    axes[0].set_xticks(x); axes[0].set_xticklabels(df["method"], rotation=15, ha="right")
    axes[0].set_ylim(0, 1.08); axes[0].set_title("A. Connectivity Fingerprinting & Stability", fontweight="bold", loc="left")
    axes[0].legend(frameon=False, fontsize=8.5); axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    axes[1].bar(x - w/2, df["arousal_state_r2"], width=w, label="Arousal State R2", color="#2A9D8F")
    axes[1].bar(x + w/2, df["vasc_leakage_r2"], width=w, label="Vascular Leakage R2", color="#E76F51")
    axes[1].set_xticks(x); axes[1].set_xticklabels(df["method"], rotation=15, ha="right")
    axes[1].set_title("B. Arousal Retention vs. Vascular Leakage", fontweight="bold", loc="left")
    axes[1].legend(frameon=False, fontsize=8.5); axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "gs06_tradeoff_summary.png", bbox_inches="tight")
    print("Completed gs-06 dynamic FC and state fingerprinting benchmark.")

if __name__ == "__main__":
    main()
