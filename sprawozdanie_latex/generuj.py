"""Makra z liczbami i tabele do sprawozdania i prezentacji (tables_generated.tex).

Każda liczba w tekście sprawozdania to makro z tego pliku, policzone z plików w wyniki/{tryb}/.
Nic nie jest przepisywane ręcznie. Uruchomienie z katalogu projektu:
    .venv/bin/python sprawozdanie_latex/generuj.py            # wyniki/full
    .venv/bin/python sprawozdanie_latex/generuj.py --probka   # wyniki/probka (sprawdzenie)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_TEX = Path(__file__).resolve().parent / "tables_generated.tex"
TEMPO_ORDER = ["ultrabullet", "bullet", "blitz", "rapid", "classical"]


# --- formatowanie po polsku ------------------------------------------------------------

def num(value: int) -> str:
    """1234567 -> 1\\,234\\,567."""
    return f"{int(value):,}".replace(",", r"\,")


def dec(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float, digits: int = 2) -> str:
    """Wartość już w procentach -> 49,81\\%."""
    return dec(value, digits) + r"\%"


def share(part: float, whole: float, digits: int = 2) -> str:
    return pct(100 * part / whole, digits)


def tt(text: str) -> str:
    """Tekst do \\texttt (ruchy, nazwy kolumn) z ucieczką znaków LaTeX-a."""
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("#", r"\#"), ("%", r"\%"), ("&", r"\&"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("^", r"\^{}"), ("~", r"\~{}")):
        text = text.replace(a, b)
    return r"\texttt{" + text + "}"


def plain(text: str) -> str:
    return tt(text)[len(r"\texttt{"):-1]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Tex:
    def __init__(self):
        self.lines = ["% Plik generowany przez sprawozdanie_latex/generuj.py z plików w wyniki/. Nie edytować ręcznie."]

    def macro(self, name: str, value: str) -> None:
        assert name.isalpha(), name
        self.lines.append(rf"\newcommand{{\{name}}}{{{value}}}")

    def table(self, name: str, header: list[str], rows: list[list[str]], align: str) -> None:
        """Tabela jako makro ``\\tab<name>`` (sam tabular, podpis w sprawozdaniu)."""
        body = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
        body += [" & ".join(r) + r" \\" for r in rows]
        body += [r"\bottomrule", r"\end{tabular}"]
        self.lines.append(rf"\newcommand{{\tab{name}}}{{%")
        self.lines += body
        self.lines.append("}")


MODEL_NAMES = {
    "wiekszosciowa": "klasa większościowa", "wzor_elo": "wzór Elo",
    "lr_tylko_elo": "LR, tylko różnica Elo", "lr": "regresja logistyczna (LR)", "lr_wagi": "LR z wagami klas",
    "rf": "las losowy (RF)", "lr_tylko_elo_bin": "LR, tylko różnica Elo", "lr_bin": "regresja logistyczna (LR)",
    "rf_bin": "las losowy (RF)", "gbt_bin": "gradient boosting (GBT)",
}
REASON_NAMES = {
    "brak_id": "brak ID partii", "duplikat": "duplikat ID", "wynik": "wynik inny niż 1-0, 0-1, ½-½",
    "elo_brak": "brak Elo", "elo_zakres": "Elo poza [400, 3500]", "tempo_brak": "brak tempa (korespondencyjne)",
    "tempo_zerowe": "tempo 0+0", "bot": "gra bot", "za_malo_ruchow": "mniej niż 2 półruchy", "eco_brak": "brak ECO",
}


def short(model: str) -> str:
    """'regresja logistyczna (LR)' -> 'LR' (do wąskich tabel)."""
    name = MODEL_NAMES[model]
    return name[name.index("(") + 1:-1] if "(" in name else name


def section_data(t: Tex, res: Path) -> None:
    clean = read_json(res / "czyszczenie.json")
    c = clean["liczniki"]
    t.macro("nWszystkie", num(c["wszystkie"]))
    t.macro("nCzyste", num(c["czyste"]))
    t.macro("pCzyste", share(c["czyste"], c["wszystkie"], 3))
    t.macro("nOdrzucone", num(c["wszystkie"] - c["czyste"]))
    for key, name in (("bot", "Bot"), ("za_malo_ruchow", "BezRuchow"), ("tempo_brak", "TempoBrak"),
                      ("wynik", "Gwiazdka"), ("duplikat", "Duplikat")):
        t.macro(f"nOdrz{name}", num(c[key]))
    times = clean["czasy"]
    t.macro("czasParsowania", dec(times["parsowanie_i_czyszczenie_s"], 1))
    t.macro("czasParquet", dec(times["zapis_parquet_lokalnie_s"], 1))
    t.macro("czasParquetHdfs", dec(times["zapis_parquet_hdfs_s"], 1))
    rows = [[REASON_NAMES[r["powod"]], num(r["liczba"]), pct(float(r["procent"]), 3)]
            for r in read_csv(res / "czyszczenie.csv") if r["powod"] in REASON_NAMES]
    rows.append([r"\textbf{partie po czyszczeniu}", r"\textbf{" + num(c["czyste"]) + "}",
                 share(c["czyste"], c["wszystkie"], 3)])
    t.table("Czyszczenie", ["Powód odrzucenia (w kolejności sprawdzania)", "Partie", "Udział"], rows, "lrr")

    eda = res / "eda"
    summary = read_json(eda / "podsumowanie.json")
    t.macro("nGracze", num(summary["gracze_rozni"]))
    t.macro("dataOd", summary["daty_utc"][0])
    t.macro("dataDo", summary["daty_utc"][1])
    t.macro("pWygraneBiale", pct(summary["wyniki_proc"]["biale"]))
    t.macro("pRemisy", pct(summary["wyniki_proc"]["remis"]))
    t.macro("pWygraneCzarne", pct(summary["wyniki_proc"]["czarne"]))
    t.macro("pEval", pct(summary["z_ocena_eval_proc"]))
    t.macro("pTytul", pct(summary["z_tytulowanym_graczem_proc"]))
    t.macro("nKodyEco", num(summary["kody_eco_rozne"]))
    t.macro("nRodzinyDebiutow", num(summary["rodziny_debiutow_rozne"]))

    tempo = {r["tempo"]: r for r in read_csv(eda / "tempo.csv")}
    t.table("Tempo", ["Tempo", "Partie", "Udział", "Białe", "Remis", "Czarne"],
            [[t_, num(tempo[t_]["n"]), pct(float(tempo[t_]["procent_partii"])), pct(float(tempo[t_]["biale_proc"])),
              pct(float(tempo[t_]["remis_proc"])), pct(float(tempo[t_]["czarne_proc"]))] for t_ in TEMPO_ORDER if t_ in tempo],
            "lrrrrr")
    t.macro("pRemisUltrabullet", pct(float(tempo["ultrabullet"]["remis_proc"])))
    t.macro("pRemisClassical", pct(float(tempo["classical"]["remis_proc"])))

    desc = read_csv(eda / "opisowe.csv")
    names = {"white_elo": "Elo białych", "black_elo": "Elo czarnych", "elo_diff": "różnica Elo",
             "elo_mean": "średnie Elo", "base_seconds": "czas bazowy [s]", "increment": "inkrement [s]",
             "n_plies": "półruchy (opisowo)"}
    t.table("Opisowe", ["Atrybut", "średnia", "odch.", "min", "Q1", "mediana", "Q3", "max"],
            [[names[r["kolumna"]], dec(float(r["srednia"]), 1), dec(float(r["odch_std"]), 1), num(float(r["min"])),
              num(float(r["q25"])), num(float(r["mediana"])), num(float(r["q75"])), num(float(r["max"]))] for r in desc],
            "lrrrrrrr")
    d = {r["kolumna"]: r for r in desc}
    t.macro("eloMin", num(float(d["white_elo"]["min"])))
    t.macro("eloMediana", num(float(d["white_elo"]["mediana"])))
    t.macro("diffOdch", dec(float(d["elo_diff"]["odch_std"]), 1))

    eco = read_csv(eda / "eco_grupy.csv")
    t.table("Eco", ["Grupa ECO", "Partie", "Udział", "Białe", "Remis", "Czarne"],
            [[r["eco_group"], num(r["n"]), pct(float(r["procent_partii"])), pct(float(r["biale_proc"])),
              pct(float(r["remis_proc"])), pct(float(r["czarne_proc"]))] for r in eco], "lrrrrr")
    kinds = {r["event_kind"]: r for r in read_csv(eda / "rodzaj_partii.csv")}
    t.macro("pArena", pct(float(kinds["arena"]["procent_partii"])))
    t.macro("pSwiss", pct(float(kinds["swiss"]["procent_partii"])))
    top = read_csv(eda / "debiuty_top20.csv")[:8]
    t.table("Debiuty", ["Rodzina debiutu", "Partie", "Udział", "Białe", "Czarne"],
            [[plain(r["opening_family"]), num(r["n"]), pct(float(r["procent_partii"])), pct(float(r["biale_proc"])),
              pct(float(r["czarne_proc"]))] for r in top], "lrrrr")

    pear = {r["kolumna"]: r for r in read_csv(eda / "korelacje_pearson.csv")}
    spear = {r["kolumna"]: r for r in read_csv(eda / "korelacje_spearman.csv")}
    t.macro("rDiffScore", dec(float(pear["elo_diff"]["white_score"])))
    t.macro("rhoDiffScore", dec(float(spear["elo_diff"]["white_score"])))
    t.macro("rWhiteBlack", dec(float(pear["white_elo"]["black_elo"]), 2))
    t.macro("rWhiteMean", dec(float(pear["white_elo"]["elo_mean"]), 2))
    t.macro("rEloBase", dec(float(pear["elo_mean"]["base_seconds"]), 2))
    t.macro("rhoEloBase", dec(float(spear["elo_mean"]["base_seconds"]), 2))
    t.macro("rEloPlies", dec(float(pear["elo_mean"]["n_plies"]), 2))
    chi = read_csv(eda / "chi2.csv")
    chi_names = {"tempo": "tempo", "eco_group": "grupa ECO", "event_kind": "rodzaj partii",
                 "elo_diff_bin": "przedział różnicy Elo (co 100)"}
    t.table("Chi", ["Cecha × wynik", "Poziomy", r"$\chi^2$", "st. sw.", "p", "V Craméra"],
            [[chi_names[r["cecha"]], r["poziomy"], num(round(float(r["chi2"]))), r["stopnie_swobody"],
              "$<10^{-15}$" if float(r["p_value"]) < 1e-15 else dec(float(r["p_value"]), 4), dec(float(r["v_cramera"]), 4)]
             for r in chi], "lrrrrr")
    v = {r["cecha"]: dec(float(r["v_cramera"]), 4) for r in chi}
    t.macro("vDiff", v["elo_diff_bin"])
    t.macro("vTempo", v["tempo"])
    t.macro("vEco", v["eco_group"])
    t.macro("vEvent", v["event_kind"])

    score = [r for r in read_csv(eda / "wynik_vs_roznica_elo.csv") if r["tempo"] == "wszystkie"]
    row = next(r for r in score if r["od"] == "400")
    t.macro("diffPrzyklad", dec(float(row["srednia_roznica"]), 1))
    t.macro("wynikPrzyklad", dec(float(row["wynik_bialych"]), 4))
    t.macro("eloPrzyklad", dec(float(row["wzor_elo"]), 4))
    row0 = next(r for r in score if r["od"] == "0")
    t.macro("wynikZero", dec(float(row0["wynik_bialych"]), 4))
    draws = read_csv(eda / "remisy_vs_elo.csv")
    blitz = [r for r in draws if r["tempo"] == "blitz" and int(r["n"]) >= 500]
    low = min(blitz, key=lambda r: float(r["remis_proc"]))
    high = max(blitz, key=lambda r: float(r["remis_proc"]))
    t.macro("remisBlitzMin", pct(float(low["remis_proc"])))
    t.macro("remisBlitzMinElo", f"{low['od']}--{low['do']}")
    t.macro("remisBlitzMax", pct(float(high["remis_proc"])))
    t.macro("remisBlitzMaxElo", f"{high['od']}--{high['do']}")


def metric_cell(value: str, digits: int = 4) -> str:
    return "--" if value in ("", "None", None) else dec(float(value), digits)


def section_a(t: Tex, res: Path) -> None:
    a = res / "a"
    split = read_json(a / "podzial.json")
    t.macro("nTest", num(split["test_partie"]))
    t.macro("nCzescUczaca", num(split["czesc_uczaca_partie"]))
    t.macro("nTrain", num(split["train_partie"]))
    t.macro("fracTrain", dec(100 * split["train_frakcja_czesci_uczacej"], 2) + r"\%")
    t.macro("ziarno", str(split["seed"]))
    t.macro("nTestGracze", num(split["test_gracze_rozni"]))
    t.macro("nTestGraczeZnani", num(split["test_gracze_obecni_w_czesci_uczacej"]))
    t.macro("pTestPartieZnane", share(split["test_partie_ze_znanym_graczem"], split["test_partie"], 2))
    ps = split["podzial_po_graczach"]
    t.macro("nPsTrain", num(ps["train_partie"]))
    t.macro("nPsTest", num(ps["test_partie"]))
    t.macro("nPsMieszane", num(ps["partie_mieszane_odrzucone"]))
    t.macro("nPsWspolni", num(ps["gracze_wspolni_train_test"]))
    tk = split["train_klasy"]
    t.macro("pTrainRemis", share(tk["remis"], sum(tk.values()), 2))

    freq = read_json(a / "czeste_kategorie.json")
    t.macro("nEcoCzeste", num(freq["eco"]["liczba"]))
    t.macro("nRodzinyCzeste", num(freq["opening_family"]["liczba"]))

    untuned = read_json(a / "bez_strojenia.json")
    t.macro("nWalidacja", num(untuned["walidacja_partie"]))
    rows = []
    for m in untuned["modele"]:
        rows.append([MODEL_NAMES[m["model"] if m["wariant"] == "3_klasy" else m["model"] + "_bin"],
                     "3 klasy" if m["wariant"] == "3_klasy" else "binarnie",
                     metric_cell(m.get("accuracy")), metric_cell(m.get("log_loss")),
                     metric_cell(m.get("f1_makro")), metric_cell(m.get("roc_auc")), dec(m["czas_uczenia_s"], 1)])
    t.table("BezStrojenia", ["Model", "Wariant", "Accuracy", "Log loss", "F1 makro", "ROC AUC", "Czas [s]"], rows,
            "llrrrrr")

    tuning = read_json(a / "strojenie.json")
    rows = []
    for name, s in tuning["strojone"].items():
        best = ", ".join(f"{k}={v}" for k, v in s["najlepsze"].items())
        rows.append([short(name), plain(best), "log loss" if s["metryka_cv"] == "logLoss" else "ROC AUC",
                     str(s["konfiguracje"]), str(s["foldy"]), dec(s["srednia"], 4), num(round(s["czas_s"]))])
    t.table("Strojenie", ["Model", "Najlepsze parametry", "Kryterium", "Konf.", "Foldy", "Śr. CV", "Czas [s]"],
            rows, "llllrrr")
    all_rows = read_csv(a / "strojenie_wszystkie.csv")
    t.table("StrojenieWszystkie", ["Model", "Parametry", "Kryterium", "Średnia", "Odch. std"],
            [[short(r["model"]), plain(r["parametry"]), "log loss" if r["metryka_cv"] == "logLoss" else "ROC AUC",
              dec(float(r["srednia"]), 4), dec(float(r["odch_std"]), 4)] for r in all_rows], "lllrr")
    t.macro("nKonfiguracji", num(len(all_rows)))
    t.macro("czasStrojenia", num(round(sum(s["czas_s"] for s in tuning["strojone"].values()) / 60)))
    for key, name in (("lr", "Lr"), ("rf", "Rf"), ("gbt_bin", "Gbt")):
        t.macro(f"best{name}", plain(", ".join(f"{k}={v}" for k, v in tuning["strojone"][key]["najlepsze"].items())))
    w = tuning["pozostale"]["lr_wagi"]["wagi_klas"]
    t.macro("wagaRemis", dec(w["1"], 2))
    t.macro("wagaBiale", dec(w["0"], 2))

    comp = read_csv(a / "porownanie_test.csv")
    by = {(r["model"], r["wariant"]): r for r in comp}
    order3 = ["wiekszosciowa", "wzor_elo", "lr_tylko_elo", "lr", "lr_wagi", "rf"]
    t.table("Test", ["Model", "Accuracy", "F1 makro", "F1 ważone", "Log loss", "Czułość remisu"],
            [[MODEL_NAMES[m], metric_cell(by[(m, "3_klasy")]["accuracy"]), metric_cell(by[(m, "3_klasy")]["f1_makro"]),
              metric_cell(by[(m, "3_klasy")]["f1_wazone"]), metric_cell(by[(m, "3_klasy")]["log_loss"]),
              metric_cell(by[(m, "3_klasy")]["czulosc_remis"])] for m in order3], "lrrrrr")
    order2 = [("wiekszosciowa", "wiekszosciowa"), ("wzor_elo", "wzor_elo"), ("lr_tylko_elo_bin", "lr_tylko_elo_bin"),
              ("lr_bin", "lr_bin"), ("rf_bin", "rf_bin"), ("gbt_bin", "gbt_bin")]
    t.table("TestBin", ["Model", "ROC AUC", "PR AUC", "Accuracy", "Log loss"],
            [[MODEL_NAMES[n], metric_cell(by[(m, "binarnie")]["roc_auc"]), metric_cell(by[(m, "binarnie")]["pr_auc"]),
              metric_cell(by[(m, "binarnie")]["accuracy"]), metric_cell(by[(m, "binarnie")]["log_loss"])]
             for m, n in order2], "lrrrr")

    def g(model, wariant, key):
        return float(by[(model, wariant)][key])

    for model, name in (("wzor_elo", "Elo"), ("lr", "Lr"), ("rf", "Rf"), ("lr_wagi", "LrWagi"),
                        ("wiekszosciowa", "Wiek"), ("lr_tylko_elo", "LrElo")):
        t.macro(f"acc{name}", dec(g(model, "3_klasy", "accuracy"), 4))
        t.macro(f"ll{name}", dec(g(model, "3_klasy", "log_loss"), 4))
        t.macro(f"fMakro{name}", dec(g(model, "3_klasy", "f1_makro"), 4))
        t.macro(f"czRemis{name}", dec(g(model, "3_klasy", "czulosc_remis"), 4))
    for model, name in (("wzor_elo", "Elo"), ("lr_bin", "Lr"), ("rf_bin", "Rf"), ("gbt_bin", "Gbt"),
                        ("lr_tylko_elo_bin", "LrElo")):
        t.macro(f"auc{name}", dec(g(model, "binarnie", "roc_auc"), 4))
        t.macro(f"accBin{name}", dec(g(model, "binarnie", "accuracy"), 4))
    best3 = min((m for m in ("lr", "lr_wagi", "rf", "lr_tylko_elo")), key=lambda m: g(m, "3_klasy", "log_loss"))
    best2 = max((m for m in ("lr_bin", "rf_bin", "gbt_bin", "lr_tylko_elo_bin")), key=lambda m: g(m, "binarnie", "roc_auc"))
    t.macro("najlepszyTrzy", MODEL_NAMES[best3])
    t.macro("najlepszyBin", MODEL_NAMES[best2])
    t.macro("aucNajlepszy", dec(g(best2, "binarnie", "roc_auc"), 4))
    t.macro("llNajlepszy", dec(g(best3, "3_klasy", "log_loss"), 4))
    t.macro("aucZysk", dec(g(best2, "binarnie", "roc_auc") - g("wzor_elo", "binarnie", "roc_auc"), 4))
    t.macro("llZysk", dec(g("wzor_elo", "3_klasy", "log_loss") - g(best3, "3_klasy", "log_loss"), 4))
    # ile dają cechy poza rankingiem: pełna LR vs LR tylko na różnicy Elo
    t.macro("llZyskCech", dec(g("lr_tylko_elo", "3_klasy", "log_loss") - g("lr", "3_klasy", "log_loss"), 4))
    t.macro("aucZyskCech", dec(g("lr_bin", "binarnie", "roc_auc") - g("lr_tylko_elo_bin", "binarnie", "roc_auc"), 4))
    t.macro("aucZyskEloLr", dec(g("lr_tylko_elo_bin", "binarnie", "roc_auc") - g("wzor_elo", "binarnie", "roc_auc"), 4))

    tempo_rows = read_csv(a / "tempo_test.csv")
    tb = {(r["model"], r["wariant"], r["tempo"]): r for r in tempo_rows}
    models_t = ["wzor_elo", "lr_bin", "rf_bin", "gbt_bin"]
    t.table("TempoAuc", ["Tempo"] + [MODEL_NAMES[m].split(" (")[0] for m in models_t] + ["Partie testowe"],
            [[tp] + [metric_cell(tb[(m, "binarnie", tp)]["roc_auc"]) for m in models_t] +
             [num(read_json(a / "test.json")["lr_bin"]["metryki"][tp]["n"])]
             for tp in TEMPO_ORDER if ("lr_bin", "binarnie", tp) in tb], "lrrrrr")
    t.table("TempoAcc", ["Tempo", "Wzór Elo", "LR", "LR z wagami", "Las losowy"],
            [[tp] + [metric_cell(tb[(m, "3_klasy", tp)]["accuracy"]) for m in ("wzor_elo", "lr", "lr_wagi", "rf")]
             for tp in TEMPO_ORDER if ("lr", "3_klasy", tp) in tb], "lrrrr")

    test = read_json(a / "test.json")
    for model, name in (("rf", "Rf"), ("gbt_bin", "Gbt")):
        groups = test[model]["waznosc_grup"]
        t.table(f"Waznosc{name}", ["Grupa cech", "Ważność"], [[plain(x["grupa"]), dec(x["waznosc"], 4)] for x in groups], "lr")
        top = groups[0]
        t.macro(f"topCecha{name}", plain(top["grupa"]))
        t.macro(f"topWaznosc{name}", dec(100 * top["waznosc"], 1) + r"\%")
        elo = sum(x["waznosc"] for x in groups if x["grupa"] in ("elo_diff", "elo_expected"))
        t.macro(f"waznoscRoznicy{name}", dec(100 * elo, 1) + r"\%")
        eco = sum(x["waznosc"] for x in groups if x["grupa"] in ("eco_r", "eco_group", "opening_r"))
        t.macro(f"waznoscDebiutu{name}", dec(100 * eco, 1) + r"\%")
    coefs = read_csv(a / "wspolczynniki_lr.csv")[:8]
    t.table("Wspolczynniki", ["Cecha (po standaryzacji)", "Współczynnik"],
            [[plain(r["cecha"]), dec(float(r["wspolczynnik"]), 4)] for r in coefs], "lr")

    control = read_csv(a / "kontrola_graczy.csv")
    t.table("Gracze", ["Model", "Metryka", "Podział losowy", "Podział po graczach"],
            [[MODEL_NAMES[r["model"]], plain(r["metryka"]), metric_cell(r["podzial_losowy"]),
              metric_cell(r["podzial_po_graczach"])] for r in control], "llrr")
    gb = {(r["model"], r["metryka"]): r for r in control}
    t.macro("aucGbtLosowy", metric_cell(gb[("gbt_bin", "roc_auc")]["podzial_losowy"]))
    t.macro("aucGbtGracze", metric_cell(gb[("gbt_bin", "roc_auc")]["podzial_po_graczach"]))

    cm = {(c["prawda"], c["predykcja"]): c["n"] for c in test["lr"]["macierz_pomylek"]}
    t.macro("nRemisTest", num(sum(v for (p, _), v in cm.items() if p == 1)))
    t.macro("nPredRemisLr", num(sum(v for (_, q), v in cm.items() if q == 1)))
    cmw = {(c["prawda"], c["predykcja"]): c["n"] for c in test["lr_wagi"]["macierz_pomylek"]}
    t.macro("nPredRemisLrWagi", num(sum(v for (_, q), v in cmw.items() if q == 1)))

    saved = read_json(res / "evaluate_saved.json")
    worst = max(m["max_roznica"] for m in saved["problem_a"].values())
    if worst == 0:
        t.macro("maxRoznicaZapis", "0")
    else:
        mant, exp = f"{worst:.1e}".split("e")
        t.macro("maxRoznicaZapis", rf"${mant.replace('.', '{,}')}\cdot 10^{{{int(exp)}}}$")
    t.macro("zapisZgodny", "tak" if saved["wszystko_zgodne"] else "nie")


def section_b(t: Tex, res: Path) -> None:
    b = res / "b"
    s = read_json(b / "podsumowanie.json")
    t.macro("nTransakcje", num(s["transakcje"]))
    t.macro("nPolruchyB", str(s["polruchy_w_transakcji"]))
    t.macro("nElementy", num(s["elementy_rozne"]))
    main = s["ustawienie_glowne"]
    t.macro("mainSupport", dec(main["minSupport"], 3))
    t.macro("mainConfidence", dec(main["minConfidence"], 1))
    t.macro("mainZbiory", num(main["zbiory_czeste"]))
    t.macro("mainReguly", num(main["reguly"]))
    t.macro("mainCzas", dec(main["czas_s"], 1))
    for key, name in (("odbicie", "Odbicie"), ("wsteczna", "Wsteczna"), ("do_przodu", "Przod")):
        c = s["kategorie_regul"][key]
        t.macro(f"nReg{name}", num(c["reguly"]))
        t.macro(f"conf{name}", dec(c["srednia_confidence"], 3) if c["srednia_confidence"] is not None else "--")
        t.macro(f"lift{name}", dec(c["srednia_lift"], 2) if c["srednia_lift"] is not None else "--")
    st = s["stabilnosc"]
    t.macro("stabA", num(st["reguly_polowa_1"]))
    t.macro("stabB", num(st["reguly_polowa_2"]))
    t.macro("stabWspolne", num(st["wspolne"]))
    t.macro("stabKorelacja", dec(st["korelacja_lift"], 5))
    t.macro("stabSrConf", dec(st["sr_roznica_confidence"], 4))
    t.macro("stabMaxConf", dec(st["max_roznica_confidence"], 4))
    ps = s["prefixspan"]
    t.macro("psFrakcja", dec(100 * ps["fraction"], 0) + r"\%")
    t.macro("psSekwencje", num(ps["sekwencje"]))
    t.macro("psWzorce", num(ps["wzorce"]))
    t.macro("psCzas", dec(ps["czas_s"], 1))
    t.macro("psSupport", dec(ps["minSupport"], 2))
    t.macro("psMaxLen", str(ps["maxPatternLength"]))

    t.table("Progi", ["minSupport", "minConfidence", "Zbiory częste", "Reguły", "Najdłuższy zbiór", "Czas [s]"],
            [[dec(float(r["minSupport"]), 3), dec(float(r["minConfidence"]), 1), num(r["zbiory_czeste"]),
              num(r["reguly"]), r["najdluzszy_zbior"], dec(float(r["czas_s"]), 1)] for r in read_csv(b / "progi.csv")],
            "rrrrrr")

    def rules_table(name: str, path: Path, n: int) -> None:
        rows = read_csv(path)[:n]
        t.table(name, ["Poprzednik", "Następnik", "Support", "Conf.", "Lift"],
                [[tt(r["poprzednik"]), tt(r["nastepnik"]), dec(float(r["support"]), 4), dec(float(r["confidence"]), 3),
                  dec(float(r["lift"]), 2)] for r in rows], "llrrr")

    rules_table("RegulyPrzod", b / "reguly_do_przodu_top_lift.csv", 10)
    rules_table("RegulyWsteczne", b / "reguly_wsteczna_top_lift.csv", 5)
    rules_table("RegulyOdbicie", b / "reguly_odbicie_top_lift.csv", 5)
    rules_table("RegulyConf", b / "reguly_top_confidence.csv", 6)
    # Trzy reguły „do przodu” omawiane w tekście (wybrane z czołówki lift ze względu na treść
    # szachową); liczby zawsze z pliku. Gdy reguły nie ma (np. na próbce), makra dostają "--".
    top = {(r["poprzednik"], r["nastepnik"]): r for r in read_csv(b / "reguly_do_przodu_top_lift.csv")}
    chosen = [("1w:g3", "2w:Bg2"), ("1w:d4 1b:e5", "2w:dxe5"), ("1w:b3", "2w:Bb2")]
    for letter, key in zip("ABC", chosen):
        r = top.get(key)
        t.macro(f"przod{letter}Poprz", tt(key[0]))
        t.macro(f"przod{letter}Nast", tt(key[1]))
        for name, col, digits in (("Conf", "confidence", 3), ("Lift", "lift", 2), ("Supp", "support", 4)):
            t.macro(f"przod{letter}{name}", dec(float(r[col]), digits) if r else "--")
    sets = read_csv(b / "zbiory_top.csv")[:6]
    t.table("Zbiory", ["Zbiór częsty (co najmniej 4 półruchy)", "Partie", "Support"],
            [[tt(r["zbior"]), num(r["liczba"]), dec(float(r["support"]), 4)] for r in sets], "lrr")
    t.macro("topZbior", tt(sets[0]["zbior"]))
    t.macro("topZbiorSupport", share(float(sets[0]["support"]), 1.0, 2))
    elo = read_csv(b / "poczatki_wg_elo.csv")[:6]
    groups = [k for k in elo[0] if k != "poczatek"]
    labels = {"u1200": "$<$1200", "1200": "1200", "1600": "1600", "2000": "2000", "2400": "2400+"}
    t.table("PoczatkiElo", ["Pierwsze 4 półruchy"] + [labels[g] for g in groups],
            [[tt(r["poczatek"])] + [pct(float(r[g])) for g in groups] for r in elo], "l" + "r" * len(groups))
    first = elo[0]
    t.macro("poczatekTop", tt(first["poczatek"]))
    t.macro("poczatekTopNisko", pct(float(first[groups[0]])))
    t.macro("poczatekTopWysoko", pct(float(first[groups[-1]])))
    ps_top = read_csv(b / "prefixspan_top.csv")[:5]
    t.table("Prefixspan", ["Sekwencja (bez numerów ruchów)", "Sekwencje", "Support"],
            [[tt(r["sekwencja"]), num(r["liczba"]), dec(float(r["support"]), 4)] for r in ps_top], "lrr")
    mongo = read_json(res / "mongo.json")
    t.macro("nMongoMetryki", num(mongo["dokumenty_po_zapisie_2"]["p2_metrics"]))
    t.macro("nMongoReguly", num(mongo["dokumenty_po_zapisie_2"]["p2_rules"]))


def main() -> None:
    tryb = "probka" if "--probka" in sys.argv else "full"
    res = ROOT / "wyniki" / tryb
    t = Tex()
    t.macro("trybDanych", tryb)
    section_data(t, res)
    section_a(t, res)
    section_b(t, res)
    OUT_TEX.write_text("\n".join(t.lines) + "\n", encoding="utf-8")
    print(f"Zapisano {OUT_TEX} ({sum(1 for line in t.lines if line.startswith(chr(92) + 'newcommand'))} makr)")


if __name__ == "__main__":
    main()
