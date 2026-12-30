import contextlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib
import nbformat
import shap

matplotlib.use("Agg")
PROJECT = Path(__file__).resolve().parent.parent
# Sel pengujian berikut memerlukan waktu lama dan tidak mengubah rules akhir.
SKIPPED_CELLS = ("def cluster_stability", "SETTINGS = [")
STABLE_SHARE = 90
# Metrik kekuatan dikelompokkan sebagai kaitan erat. Metrik lainnya mengikuti seberapa sering produk dibeli.
STRENGTH_METRICS = {"confidence", "lift", "conviction"}


def run_notebook():
    """Menjalankan sel notebook hingga rules anomali terbentuk dan mengembalikan seluruh variabelnya."""
    variables = {"display": lambda *args, **kwargs: None}
    start_folder = Path.cwd()
    # Gunakan salinan karena notebook menulis ulang product_categories.csv.
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(PROJECT / "data" / "categories", Path(folder) / "data" / "categories")
        os.symlink(PROJECT / "data" / "online_retail.xlsx", Path(folder) / "data" / "online_retail.xlsx")
        os.mkdir(Path(folder) / "notebook")
        os.chdir(Path(folder) / "notebook")
        try:
            for cell in nbformat.read(PROJECT / "notebook" / "anomaly_detection.ipynb", 4).cells:
                if cell.cell_type != "code" or any(marker in cell.source for marker in SKIPPED_CELLS):
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(cell.source, variables)
                if "checked_rules" in variables:
                    return variables
        finally:
            os.chdir(start_folder)
    raise RuntimeError("Notebook tidak menghasilkan checked_rules.")


def pair_statuses(rules):
    """Menggabungkan rules dua arah menjadi satu status per pasangan: 1 biasa, 2 agak menonjol, 3 menonjol."""
    statuses = {}
    for rule in rules.itertuples():
        pair = tuple(sorted((rule.left, rule.right)))
        status = 1 + int(rule.forest_anomaly) + int(rule.lof_anomaly)
        statuses[pair] = max(status, statuses.get(pair, 0))
    return statuses


def stable_pairs(rules):
    """Mengembalikan pasangan yang tetap muncul pada minimal 90% percobaan pengacakan kategori."""
    stable = rules[rules["survival"].ge(STABLE_SHARE)]
    return {tuple(sorted(pair)) for pair in zip(stable["left"], stable["right"])}


def flag_reasons(variables, segment):
    """Menentukan alasan utama Isolation Forest menandai setiap pasangan: 1 sering dibeli bersama, 2 berkaitan erat.

    Pasangan yang hanya ditandai LOF tidak memiliki alasan karena SHAP hanya menjelaskan Isolation Forest.
    """
    metrics = variables["METRICS"]
    checked, forest, features = variables["detect_anomalous_rules"](variables["segment_rules"][segment])
    contributions = shap.TreeExplainer(forest).shap_values(features)
    reasons = {}
    flagged = checked.reset_index(drop=True).query("forest_anomaly").sort_values("anomaly_score")
    for position, rule in flagged.iterrows():
        pair = tuple(sorted((rule["left"], rule["right"])))
        # Nilai SHAP negatif mendorong rule menjadi anomali. Arah rule dengan skor terendah mewakili pasangan.
        _, strongest = min(zip(contributions[position], metrics))
        reasons.setdefault(pair, 2 if strongest in STRENGTH_METRICS else 1)
    return reasons


def export_pairs(variables):
    """Menyusun nilai setiap pasangan di seluruh segmen, termasuk pasangan yang tidak lolos threshold."""
    statuses = {segment: pair_statuses(rules) for segment, rules in variables["checked_rules"].items()}
    pairs = sorted(set().union(*statuses.values()))
    segments, measures = [], [[] for _ in pairs]
    for segment, segment_statuses in statuses.items():
        stable = stable_pairs(variables["segment_rules"][segment])
        reasons = flag_reasons(variables, segment)
        profile = variables["segment_profile"].loc[segment]
        baskets = variables["segment_baskets"][segment]
        typical = variables["checked_rules"][segment][["support", "confidence"]].median()
        customers = variables["df_clean"].query("Segment == @segment")["CustomerID"].nunique()
        segments.append({"id": segment, "customers": int(customers), "invoices": len(baskets),
                         "recency": round(profile["Recency"]), "frequency": round(profile["Frequency"], 1),
                         "spending": round(profile["Monetary"]),
                         "typicalSupport": round(float(typical["support"]), 6), "typicalConfidence": round(float(typical["confidence"]), 6)})
        for row, (first, second) in zip(measures, pairs):
            if first not in baskets or second not in baskets:
                row.append([0, 0, 0, 0, 0, 0])
                continue
            shares = baskets[first].mean(), baskets[second].mean()
            support = (baskets[first] & baskets[second]).mean()
            row.append([round(float(value), 6) for value in (support, support / min(shares), support / (shares[0] * shares[1]))]
                       + [segment_statuses.get((first, second), 0), int((first, second) in stable), reasons.get((first, second), 0)])
    return {"segments": segments, "pairs": [[*pair, *row] for pair, row in zip(pairs, measures)]}


if __name__ == "__main__":
    exported = export_pairs(run_notebook())
    target = Path(__file__).parent / "js" / "pairs.js"
    target.write_text(f"const DATA = {json.dumps(exported, separators=(',', ':'))};\n")
    print(f"{len(exported['pairs'])} pasangan disimpan di {target.name}")
