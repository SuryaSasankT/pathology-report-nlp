"""Run both extractor versions over every report, score them against the ground truth, and write the report.

Run from the project root (after src/generate_reports.py):
    python src/run_pipeline.py
To run the extractor on your own reports, pass a JSONL file with report_id and text fields:
    python src/run_pipeline.py --extract-only my_reports.jsonl
"""
import base64
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import extract  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT, CHARTS, TABLES = ROOT / "outputs", ROOT / "outputs/charts", ROOT / "outputs/tables"
FIELDS = ["group", "histology", "topography", "laterality", "pT", "pN", "pM", "ER", "PR", "HER2", "EGFR", "ALK",
          "PDL1_TPS", "MMR_deficient", "KRAS", "Gleason", "GradeGroup"]
LABELS = {"group": "Blood vs. solid (lymphoma or solid tumor)", "histology": "ICD-O-3 histology", "topography": "ICD-O-3 topography (site)",
          "laterality": "Laterality", "pT": "pT", "pN": "pN", "pM": "pM", "ER": "ER (breast)", "PR": "PR (breast)",
          "HER2": "HER2 (breast)", "EGFR": "EGFR (lung)", "ALK": "ALK (lung)", "PDL1_TPS": "PD-L1 TPS (lung)",
          "MMR_deficient": "Mismatch repair (colon)", "KRAS": "KRAS (colon)", "Gleason": "Gleason score (prostate)",
          "GradeGroup": "Grade Group (prostate)", "lymphoma_markers": "Lymphoma IHC marker calls"}
BINARY = ["ER", "PR", "HER2", "EGFR", "ALK", "MMR_deficient", "KRAS"]
HISTO_NAMES = {"8500": "Ductal carcinoma", "8520": "Lobular carcinoma", "8140": "Adenocarcinoma", "8070": "Squamous cell carcinoma",
               "9680": "DLBCL", "9690": "Follicular lymphoma", "9663": "Classic Hodgkin, nodular sclerosis", "9823": "CLL/SLL"}


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def same(t, e):
    t = None if t == "MX" else t
    return str(t) == str(e)


def score(reports, truth, fuzzy):
    rows, errors, marker_hits, marker_n = [], [], 0, 0
    for r in reports:
        e, t = extract(r["text"], fuzzy), truth[r["report_id"]]
        for f in FIELDS:
            if f in t:
                ok = same(t[f], e.get(f))
                rows.append(dict(field=f, correct=ok, truth=t[f], extracted=e.get(f)))
                if not ok:
                    errors.append(dict(report_id=r["report_id"], field=LABELS[f], expected=t[f], extracted=e.get(f)))
        if t["group"] == "Lymphoma":
            calls = e.get("lymphoma_markers", {})
            for k, v in t["lymphoma_markers"].items():
                marker_n += 1
                hit = calls.get("cyclin" if k == "cyclin" else k.upper()) == v
                marker_hits += hit
                if not hit:
                    errors.append(dict(report_id=r["report_id"], field=LABELS["lymphoma_markers"], expected=f"{k}: {v}",
                                       extracted=f"{k}: {calls.get('cyclin' if k == 'cyclin' else k.upper())}"))
    df = pd.DataFrame(rows)
    acc = df.groupby("field").correct.agg(["mean", "size"]).reindex(FIELDS)
    acc.loc["lymphoma_markers"] = [marker_hits / marker_n, marker_n]
    return acc, df, pd.DataFrame(errors)


def binary_metrics(df):
    rows = []
    for f in BINARY:
        d = df[df.field == f]
        tp = ((d.truth == True) & (d.extracted == True)).sum()   # noqa: E712
        fp = ((d.truth == False) & (d.extracted == True)).sum()  # noqa: E712
        fn = ((d.truth == True) & (d.extracted != True)).sum()   # noqa: E712
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append(dict(biomarker=LABELS[f], reports=len(d), true_positives=int(tp), precision=p, recall=r,
                         f1=2 * p * r / max(p + r, 1e-9), not_found=int(d.extracted.isna().sum())))
    return pd.DataFrame(rows)


def img(p):
    return f'<img src="data:image/png;base64,{base64.b64encode(Path(p).read_bytes()).decode()}" alt="{Path(p).stem}">'


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--extract-only":
        recs = [dict(report_id=r["report_id"], **{k: v for k, v in extract(r["text"]).items() if k != "lymphoma_markers"})
                for r in load(sys.argv[2])]
        pd.DataFrame(recs).to_csv("extracted.csv", index=False)
        print("Wrote extracted.csv")
        return

    CHARTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    reports = load(ROOT / "data/synthetic/pathology_reports.jsonl")
    truth = {t["report_id"]: t for t in load(ROOT / "data/synthetic/ground_truth.jsonl")}

    acc1, _, err1 = score(reports, truth, fuzzy=False)
    acc2, df2, err2 = score(reports, truth, fuzzy=True)
    comp = pd.DataFrame({"field": [LABELS[f] for f in acc1.index], "reports_or_calls": acc2["size"].astype(int).values,
                         "v1_exact_rules": acc1["mean"].values, "v2_with_fuzzy_matching": acc2["mean"].values})
    comp.to_csv(TABLES / "accuracy_by_field.csv", index=False)
    bm = binary_metrics(df2)
    bm.to_csv(TABLES / "biomarker_precision_recall.csv", index=False)
    err2.to_csv(TABLES / "error_analysis_v2.csv", index=False)

    h = df2[df2.field == "histology"].assign(truth=lambda x: x.truth.map(HISTO_NAMES),
                                             extracted=lambda x: x.extracted.map(HISTO_NAMES).fillna("Not found"))
    conf = pd.crosstab(h.truth, h.extracted)
    conf.to_csv(TABLES / "histology_confusion.csv")

    recs = []
    for r in reports:
        e = extract(r["text"])
        rec = dict(report_id=r["report_id"], **{k: v for k, v in e.items() if k != "lymphoma_markers"})
        rec["icdo3_code"] = f"{e['histology']}/3" if e.get("histology") else None
        rec["lymphoma_positive_markers"] = ", ".join(sorted(k for k, v in e.get("lymphoma_markers", {}).items() if v))
        recs.append(rec)
    pd.DataFrame(recs).to_csv(TABLES / "extracted_records.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    y = range(len(comp))
    ax.barh([i + 0.2 for i in y], comp.v1_exact_rules * 100, height=0.4, color="#8C8C8C", label="v1: exact rules")
    ax.barh([i - 0.2 for i in y], comp.v2_with_fuzzy_matching * 100, height=0.4, color="#2E6DB4", label="v2: plus fuzzy matching")
    ax.set_yticks(list(y))
    ax.set_yticklabels(comp.field)
    ax.invert_yaxis()
    ax.set_xlim(80, 100.5)
    ax.set_xlabel("Accuracy against ground truth (%)")
    ax.set_title("Extraction accuracy by field", loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(CHARTS / "accuracy_by_field.png", dpi=150)
    plt.close(fig)

    write_report(reports, comp, bm, conf, err1, err2)
    print("Done:", OUT / "report.html")


def write_report(reports, comp, bm, conf, err1, err2):
    n_lym = sum(1 for r in load(ROOT / "data/synthetic/ground_truth.jsonl") if r["group"] == "Lymphoma")
    worst = comp.sort_values("v2_with_fuzzy_matching").iloc[0]
    biggest = comp.assign(gain=comp.v2_with_fuzzy_matching - comp.v1_exact_rules).sort_values("gain").iloc[-1]
    sample = reports[1]["text"].replace("<", "&lt;")
    findings = [
        f"{len(reports)} synthetic pathology reports ({len(reports) - n_lym} solid tumors, {n_lym} lymphomas) were classified as solid tumor or lymphoma, coded to ICD-O-3 site and histology, and parsed for pTNM, biomarkers, and lymphoma immunophenotype.",
        f"With fuzzy matching (v2), accuracy is at least {worst.v2_with_fuzzy_matching:.1%} on every field. The weakest field is {worst.field}.",
        f"Typos were the main failure mode for exact rules. Fuzzy matching cut total errors from {len(err1)} to {len(err2)}; the biggest gain was {biggest.field} ({biggest.v1_exact_rules:.1%} to {biggest.v2_with_fuzzy_matching:.1%}).",
        "Reading histology from the diagnosis lines first fixed a subtle error: a typo of 'B-cell' as 'B-cll' in a DLBCL cell-of-origin note had matched the CLL pattern. It also keeps clinical history text such as 'rule out lymphoma' from driving the answer.",
        f"Across ER, PR, HER2, EGFR, ALK, mismatch repair, and KRAS, precision ranges from {bm.precision.min():.2f} to {bm.precision.max():.2f} and recall from {bm.recall.min():.2f} to {bm.recall.max():.2f}. The lowest precision (EGFR, few positives) comes from a few typos that made 'not detected' look like 'detected', a reminder that negation is where rule-based extraction most often fails.",
    ]
    fmt = comp.copy()
    for c in ["v1_exact_rules", "v2_with_fuzzy_matching"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:.1%}")
    bmf = bm.copy()
    for c in ["precision", "recall", "f1"]:
        bmf[c] = bmf[c].map(lambda x: f"{x:.3f}")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Pathology Report NLP</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:32px auto;color:#222;line-height:1.5;padding:0 16px}}
.sub{{color:#666;margin-top:0}}img{{max-width:100%;border:1px solid #eee;margin:8px 0 24px}}
table{{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:20px}}th,td{{border-bottom:1px solid #e5e5e5;padding:5px 8px;text-align:left}}
th{{background:#f6f8fa}}li{{margin-bottom:6px}}pre{{background:#f6f8fa;padding:12px;font-size:12px;white-space:pre-wrap}}
.note{{background:#f6f8fa;padding:12px 16px;font-size:13px}}</style></head><body>
<h1>Pathology Report NLP: Lymphoma vs. Solid Tumors</h1>
<p class="sub">Rule-based extraction of ICD-O-3 site and histology, pTNM, and biomarkers from synthetic surgical pathology reports, scored against known answers.</p>
<h2>Key findings</h2><ul>{''.join(f'<li>{f}</li>' for f in findings)}</ul>
<h2>Example report</h2><pre>{sample}</pre>
<h2>Accuracy by field</h2><img src="data:image/png;base64,{base64.b64encode((CHARTS / 'accuracy_by_field.png').read_bytes()).decode()}">
{fmt.to_html(index=False, border=0)}
<h2>Biomarker precision and recall (v2)</h2>{bmf.to_html(index=False, border=0)}
<h2>Histology confusion matrix (v2)</h2>{conf.to_html(border=0)}
<h2>Error analysis (v2)</h2><p>All {len(err2)} remaining errors are in outputs/tables/error_analysis_v2.csv. First 20:</p>{err2.head(20).to_html(index=False, border=0)}
<h2>Method</h2><div class="note"><ul>
<li><b>Preprocessing:</b> lowercase, then remove the clinical history section so suspected or past diagnoses are ignored.</li>
<li><b>Histology:</b> ordered patterns (lymphoma subtypes first) applied to the diagnosis lines, then the whole report, then a fuzzy fallback. Codes 9590 and above mark lymphoid neoplasms.</li>
<li><b>Site:</b> the specimen line ("Breast, right, upper outer quadrant, lumpectomy:") is matched to the most specific ICD-O-3 topography, such as breast quadrant, lung lobe, colon segment, or lymph node region.</li>
<li><b>Stage:</b> regular expressions for pT, pN, and pM that handle run-together text such as "pT2pN1a". MX is treated as not stated.</li>
<li><b>Biomarkers:</b> each marker is read from its own result line. A negation word (negative, not detected, wild-type, not amplified) wins when it comes first. HER2 2+ is positive only when FISH is amplified.</li>
<li><b>Lymphoma IHC:</b> parses "positive for X, Y and Z, and negative for ...", "CD20+, CD3-", and "CD20 positive; CD5 negative" styles.</li>
</ul></div>
<h2>Limitations</h2><div class="note"><ul>
<li>Reports are synthetic and template-based. Real reports, such as TCGA pathology reports, are longer and more varied, so expect lower accuracy until rules are tuned on real text. The extractor runs on any JSONL file of report_id and text (see README).</li>
<li>Rules do not resolve multiple tumors in one report, addenda that revise earlier results, or biomarkers reported in separate documents.</li>
</ul></div></body></html>"""
    (OUT / "report.html").write_text(html)


if __name__ == "__main__":
    main()
