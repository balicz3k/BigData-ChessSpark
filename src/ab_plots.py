"""Wykresy problemów A i B z małych plików w wyniki/{tryb}/a i b (bez Sparka).

Uruchomienie: ``.venv/bin/python -m src.ab_plots [--probka]``. Wynik: plots/{tryb}/a_*.png, b_*.png
"""

from __future__ import annotations

from pathlib import Path

from src.config import load_config, resolve, tryb_parser
from src.eda_plots import AQUA, BLUE, INK, INK2, MAGENTA, ORANGE, YELLOW, plt, read, save
from src.metrics import LABEL_NAMES, TEMPO_ORDER
from src.results_io import load_json

MODEL_LABELS = {
    "wiekszosciowa": "klasa większościowa", "wzor_elo": "wzór Elo", "lr_tylko_elo": "LR: tylko różnica Elo",
    "lr": "LR", "lr_wagi": "LR z wagami klas", "rf": "las losowy",
    "lr_tylko_elo_bin": "LR: tylko różnica Elo", "lr_bin": "LR", "rf_bin": "las losowy", "gbt_bin": "GBT",
}
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]


def plot_comparison(a: Path, out: Path) -> None:
    rows = [r for r in read(a / "porownanie_test.csv") if r["wariant"] == "3_klasy"]
    names = [MODEL_LABELS[r["model"]] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, key, title in zip(axes, ("accuracy", "f1_makro", "log_loss"),
                              ("accuracy (więcej = lepiej)", "F1 makro (więcej = lepiej)", "log loss (mniej = lepiej)")):
        values = [float(r[key]) for r in rows]
        colors = [INK2 if r["model"] in ("wiekszosciowa", "wzor_elo") else BLUE for r in rows]
        ax.barh(names, values, color=colors, height=0.6)
        for i, v in enumerate(values):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(min(values) * 0.9 if key == "log_loss" else 0, max(values) * 1.15)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle("Problem A, 3 klasy: zbiór testowy (szare = punkty odniesienia)")
    save(fig, out / "a_porownanie_3_klasy.png")


def plot_auc_by_tempo(a: Path, out: Path) -> None:
    rows = [r for r in read(a / "tempo_test.csv") if r["wariant"] == "binarnie"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for color, model in zip(SERIES, ("wzor_elo", "lr_bin", "rf_bin", "gbt_bin")):
        sel = {r["tempo"]: float(r["roc_auc"]) for r in rows if r["model"] == model}
        tempos = [t for t in TEMPO_ORDER if t in sel]
        style = "--" if model == "wzor_elo" else "-"
        ax.plot(tempos, [sel[t] for t in tempos], marker="o", markersize=5, color=INK2 if model == "wzor_elo" else color,
                linestyle=style, label=MODEL_LABELS[model])
    ax.set(ylabel="ROC AUC", title="Wygrana białych (wariant binarny): ROC AUC na teście według tempa")
    ax.legend()
    save(fig, out / "a_roc_auc_wg_tempa.png")


def plot_confusion(a: Path, out: Path) -> None:
    test = load_json(a / "test.json")
    baseline = load_json(a / "baseline.json")
    panels = [("wzór Elo", baseline["wzor_elo"]["macierz_pomylek"])] + \
        [(MODEL_LABELS[m], test[m]["macierz_pomylek"]) for m in ("lr", "lr_wagi", "rf")]
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.0))
    for ax, (title, cells) in zip(axes, panels):
        matrix = [[0] * 3 for _ in range(3)]
        for c in cells:
            matrix[c["prawda"]][c["predykcja"]] = c["n"]
        shares = [[100 * v / max(1, sum(row)) for v in row] for row in matrix]
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{shares[i][j]:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if shares[i][j] > 60 else INK)
        ax.set_xticks(range(3), LABEL_NAMES)
        ax.set_yticks(range(3), LABEL_NAMES if ax is axes[0] else [])
        ax.set_xlabel("przewidziana klasa")
        ax.set_title(title, fontsize=10)
        ax.grid(False)
    axes[0].set_ylabel("prawdziwa klasa")
    fig.suptitle("Macierze pomyłek na teście (% wiersza = czułość)")
    save(fig, out / "a_macierze_pomylek.png")


def plot_importance(a: Path, out: Path) -> None:
    test = load_json(a / "test.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, model in zip(axes, ("rf", "gbt_bin")):
        groups = test[model]["waznosc_grup"]
        ax.barh([g["grupa"] for g in groups], [g["waznosc"] for g in groups], color=BLUE, height=0.6)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set(title=f"{MODEL_LABELS[model]}: ważność grup cech", xlabel="suma ważności (one-hot zsumowane)")
    save(fig, out / "a_waznosc_cech.png")


def plot_thresholds(b: Path, out: Path) -> None:
    rows = read(b / "progi.csv")
    labels = [f"{float(r['minSupport']):g} / {float(r['minConfidence']):g}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    x = range(len(rows))
    axes[0].bar([i - 0.2 for i in x], [int(r["zbiory_czeste"]) for r in rows], width=0.4, color=BLUE, label="zbiory częste")
    axes[0].bar([i + 0.2 for i in x], [int(r["reguly"]) for r in rows], width=0.4, color=ORANGE, label="reguły")
    axes[0].set(yscale="log", ylabel="liczba (skala log.)", title="FPGrowth: liczba wzorców")
    axes[0].legend()
    axes[1].bar(list(x), [float(r["czas_s"]) for r in rows], width=0.5, color=AQUA)
    axes[1].set(ylabel="czas [s]", title="FPGrowth: czas dopasowania")
    for ax in axes:
        ax.set_xticks(list(x), labels)
        ax.set_xlabel("minSupport / minConfidence")
        ax.grid(axis="x", visible=False)
    save(fig, out / "b_progi.png")


def plot_starts_by_elo(b: Path, out: Path) -> None:
    rows = read(b / "poczatki_wg_elo.csv")[:5]
    groups = [k for k in rows[0] if k != "poczatek"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for color, r in zip(SERIES, rows):
        ax.plot(groups, [float(r[g]) for g in groups], marker="o", markersize=5, color=color, label=r["poczatek"])
    ax.set(xlabel="przedział średniego Elo pary (u1200 = poniżej 1200)", ylabel="% partii w przedziale",
           title="Najczęstsze początki partii (4 półruchy) a poziom graczy")
    ax.legend(fontsize=8)
    save(fig, out / "b_poczatki_wg_elo.png")


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    results = resolve(cfg, cfg["storage"]["results"])
    out = resolve(cfg, cfg["storage"]["plots"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"Wykresy w {out}:")
    for plot in (plot_comparison, plot_auc_by_tempo, plot_confusion, plot_importance):
        plot(results / "a", out)
    for plot in (plot_thresholds, plot_starts_by_elo):
        plot(results / "b", out)


if __name__ == "__main__":
    main()
