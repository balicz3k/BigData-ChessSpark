"""Wykresy EDA z małych plików CSV w wyniki/{tryb}/eda (bez Sparka).

Uruchomienie: ``.venv/bin/python -m src.eda_plots [--probka]``. Wynik: plots/{tryb}/*.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.config import load_config, resolve, tryb_parser  # noqa: E402

TEMPO_ORDER = ["ultrabullet", "bullet", "blitz", "rapid", "classical"]
# Stała kolejność kolorów kategorii (paleta sprawdzona pod kątem daltonizmu).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEMPO_COLORS = dict(zip(TEMPO_ORDER, [MAGENTA, BLUE, ORANGE, AQUA, YELLOW]))
INK, INK2 = "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("rozbiezna", [ORANGE, "#efefef", BLUE])

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10,
    "lines.linewidth": 2, "legend.frameon": False,
})


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path.name}")


def plot_elo(eda: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    # Rozkłady białych i czarnych prawie się pokrywają, więc czarne linią przerywaną.
    for name, color, style, label in (("hist_elo_biale", BLUE, "-", "białe"), ("hist_elo_czarne", ORANGE, "--", "czarne")):
        rows = read(eda / f"{name}.csv")
        ax.step([int(r["od"]) for r in rows], [int(r["n"]) / 1000 for r in rows], where="post", color=color,
                linestyle=style, label=label)
    ax.set(xlabel="Elo gracza (przedziały po 100)", ylabel="partie [tys.]", title="Rozkład rankingu Elo")
    ax.legend()
    save(fig, out / "rozklad_elo.png")


def plot_elo_diff(eda: Path, out: Path) -> None:
    rows = read(eda / "hist_elo_diff.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar([int(r["od"]) for r in rows], [int(r["n"]) / 1000 for r in rows], width=46, align="edge", color=BLUE)
    ax.set(xlabel="różnica Elo (białe − czarne), skrajne przedziały ucięte", ylabel="partie [tys.]",
           title="Rozkład różnicy rankingów")
    save(fig, out / "roznica_elo.png")


def plot_results_by_tempo(eda: Path, out: Path) -> None:
    rows = {r["tempo"]: r for r in read(eda / "tempo.csv")}
    tempos = [t for t in TEMPO_ORDER if t in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    left = [0.0] * len(tempos)
    for key, color, label in (("biale_proc", BLUE, "wygrana białych"), ("remis_proc", "#9c9c9c", "remis"),
                              ("czarne_proc", ORANGE, "wygrana czarnych")):
        values = [float(rows[t][key]) for t in tempos]
        ax.barh(tempos, values, left=left, color=color, label=label, edgecolor="white", linewidth=2)
        left = [a + b for a, b in zip(left, values)]
    for i, t in enumerate(tempos):
        ax.text(101, i, f"n = {int(rows[t]['n']):,}".replace(",", " "), va="center", color=INK2, fontsize=9)
    ax.set(xlim=(0, 118), xlabel="% partii w danym tempie", title="Wynik partii według tempa")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.42), ncol=3)
    save(fig, out / "wyniki_wg_tempa.png")


def plot_score_vs_diff(eda: Path, out: Path) -> None:
    rows = read(eda / "wynik_vs_roznica_elo.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    # Skrajne przedziały zbierają wszystkie różnice powyżej ±800, więc ich średnia leży daleko; pomijamy je.
    rows = [r for r in rows if abs(float(r["srednia_roznica"])) <= 800]
    every = [r for r in rows if r["tempo"] == "wszystkie"]
    ax.plot([float(r["srednia_roznica"]) for r in every], [float(r["wzor_elo"]) for r in every],
            color=INK2, linestyle="--", label="wzór Elo")
    for tempo in ("bullet", "blitz", "rapid"):
        sel = [r for r in rows if r["tempo"] == tempo and int(r["n"]) >= 1000]
        ax.plot([float(r["srednia_roznica"]) for r in sel], [float(r["wynik_bialych"]) for r in sel],
                color=TEMPO_COLORS[tempo], marker="o", markersize=4, label=tempo)
    ax.set(xlabel="różnica Elo (białe − czarne)", ylabel="średni wynik białych (1 / ½ / 0)",
           title="Wynik białych a różnica rankingów (przedziały z co najmniej 1000 partii)")
    ax.legend()
    save(fig, out / "wynik_vs_roznica_elo.png")


def plot_draws(eda: Path, out: Path) -> None:
    rows = read(eda / "remisy_vs_elo.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for tempo in TEMPO_ORDER:
        sel = [r for r in rows if r["tempo"] == tempo and int(r["n"]) >= 500]
        if sel:
            ax.plot([int(r["od"]) + 100 for r in sel], [float(r["remis_proc"]) for r in sel],
                    color=TEMPO_COLORS[tempo], marker="o", markersize=4, label=tempo)
    ax.set(xlabel="średnie Elo pary graczy (środek przedziału 200)", ylabel="% remisów",
           title="Remisy a poziom graczy (przedziały z co najmniej 500 partii)")
    ax.legend()
    save(fig, out / "remisy_vs_elo.png")


def plot_correlations(eda: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"wspace": 0.08})
    for ax, method in zip(axes, ("pearson", "spearman")):
        rows = read(eda / f"korelacje_{method}.csv")
        names = [r["kolumna"] for r in rows]
        matrix = [[float(r[c]) for c in names] for r in rows]
        im = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names if method == "pearson" else [])
        ax.grid(False)
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else INK)
        ax.set_title(f"Korelacja {method.capitalize()}a")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(out / "korelacje.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  korelacje.png")


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    eda = resolve(cfg, cfg["storage"]["results"]) / "eda"
    out = resolve(cfg, cfg["storage"]["plots"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"Wykresy w {out}:")
    for plot in (plot_elo, plot_elo_diff, plot_results_by_tempo, plot_score_vs_diff, plot_draws, plot_correlations):
        plot(eda, out)


if __name__ == "__main__":
    main()
