"""EDA figures used in the README.  python -m shoppers.eda"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import ROOT, TARGET, load  # noqa: E402

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main() -> None:
    df = load()
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    counts = df[TARGET].value_counts().sort_index()
    axes[0].bar(["No purchase", "Purchase"], counts.values, color=["#9aa5b1", "#2f6fed"])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
    axes[0].set_title("Class balance: only ~15.5% of sessions convert")
    axes[0].set_ylim(0, counts.max() * 1.2)

    by_visitor = df.groupby("VisitorType")[TARGET].mean().sort_values()
    axes[1].barh(by_visitor.index, by_visitor.values, color="#2f6fed")
    axes[1].set_title("Conversion rate by visitor type")
    axes[1].axvline(df[TARGET].mean(), ls="--", c="grey")

    by_month = df.groupby("Month")[TARGET].mean().reindex(MONTH_ORDER)
    axes[2].bar(by_month.index, by_month.values, color="#2f6fed")
    axes[2].set_title("Conversion rate by month")
    axes[2].axhline(df[TARGET].mean(), ls="--", c="grey")
    fig.tight_layout()
    fig.savefig(out / "eda_overview.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    rate = df.groupby(df["PageValues"] > 0)[TARGET].mean()
    ax.bar(["PageValues = 0", "PageValues > 0"], rate.values, color=["#9aa5b1", "#d1495b"])
    for i, v in enumerate(rate.values):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom")
    ax.set_title("PageValues almost encodes the label (leakage)")
    ax.set_ylabel("Purchase rate")
    fig.tight_layout()
    fig.savefig(out / "pagevalues_leak.png", dpi=140)
    print("saved", list(out.glob("*.png")))


if __name__ == "__main__":
    main()
