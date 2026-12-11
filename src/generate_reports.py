"""Generate synthetic surgical pathology reports with known answers (ground truth).

Covers solid tumors (breast, lung, colon, prostate) and lymphoid neoplasms (DLBCL, follicular lymphoma,
classic Hodgkin lymphoma, CLL/SLL). Reports vary wording, section order, abbreviations, negation styles,
and include typos and distracting clinical history, the way real reports do.

Run from the project root:
    python src/generate_reports.py
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = random.Random(42)

BREAST_SITES = {"upper outer quadrant": "C50.4", "upper inner quadrant": "C50.2", "lower outer quadrant": "C50.5",
                "lower inner quadrant": "C50.3", "central portion": "C50.1"}
LUNG_SITES = {"upper lobe": "C34.1", "middle lobe": "C34.2", "lower lobe": "C34.3"}
COLON_SITES = {"cecum": "C18.0", "ascending colon": "C18.2", "transverse colon": "C18.4", "descending colon": "C18.6",
               "sigmoid colon": "C18.7"}
NODE_SITES = {"cervical": "C77.0", "mediastinal": "C77.1", "mesenteric": "C77.2", "axillary": "C77.3", "inguinal": "C77.4"}


def pick(*opts):
    return R.choice(opts)


def pos_neg(marker_names, positive, extra_pos="", extra_neg=""):
    """Write one biomarker result in a random style."""
    name = pick(*marker_names)
    if positive:
        return pick(f"{name}: Positive{extra_pos}", f"{name} positive{extra_pos}", f"{name} - POSITIVE{extra_pos}",
                    f"{name}: reactive{extra_pos}")
    return pick(f"{name}: Negative{extra_neg}", f"{name} negative{extra_neg}", f"{name} - not detected",
                f"Negative for {name}{extra_neg}")


def typo(text, rate=0.01):
    out = []
    for ch in text:
        if ch.isalpha() and R.random() < rate:
            continue                                   # dropped character (OCR or typing error)
        out.append(ch)
    return "".join(out)


def tnm(prefix="p"):
    t = pick("T1a", "T1b", "T1c", "T2", "T3", "T4a")
    n = pick("N0", "N0", "N1", "N1a", "N2", "N3")
    m = pick("MX", "M0", "M0", "M1")
    text = pick(f"{prefix}{t} {prefix}{n} {m if m == 'MX' else prefix + m}", f"{prefix}{t}{prefix}{n}",
                f"Pathologic stage: {prefix}{t}, {prefix}{n}, {m}", f"AJCC 8th: {prefix}{t} {prefix}{n}")
    # The answer key records M only when the report states a definite M0 or M1.
    m_out = m if (m != "MX" and m in text) else "MX"
    return t, n, m_out, text


def breast():
    histo = pick(("invasive ductal carcinoma", "8500"), ("infiltrating ductal carcinoma", "8500"),
                 ("invasive carcinoma of no special type (ductal)", "8500"), ("invasive lobular carcinoma", "8520"))
    side = pick("right", "left")
    quad, topo = R.choice(list(BREAST_SITES.items()))
    er, pr = R.random() < 0.75, R.random() < 0.65
    her2_score = pick("0", "1+", "2+", "3+")
    fish = R.random() < 0.3 if her2_score == "2+" else None
    her2 = her2_score == "3+" or bool(fish)
    t, n, m, stage_text = tnm()
    her2_text = {"3+": pick("HER2 (IHC): 3+, positive", "HER2/neu: Positive (score 3+)"),
                 "2+": f"HER2 (IHC): 2+, equivocal; FISH {'amplified (ratio 2.6)' if fish else 'not amplified (ratio 1.3)'}",
                 "1+": pick("HER2 (IHC): 1+, negative", "HER2: Negative (1+)"),
                 "0": pick("HER2 (IHC): 0, negative", "HER2 negative (score 0)")}[her2_score]
    text = (f"Breast, {side}, {quad}, lumpectomy:\n- {histo[0].capitalize()}, Nottingham grade {pick('1', '2', '3')}.\n"
            f"- {stage_text}.\nBiomarkers:\n{pos_neg(['ER', 'Estrogen receptor'], er, f' ({R.randint(60, 100)}%, strong)', ' (<1%)')}\n"
            f"{pos_neg(['PR', 'Progesterone receptor'], pr, f' ({R.randint(20, 95)}%)', ' (0%)')}\n{her2_text}\n"
            f"Ki-67: {R.randint(5, 60)}%")
    truth = dict(group="Solid tumor", topography=topo, histology=histo[1], laterality=side.capitalize(),
                 pT=t, pN=n, pM=None if m == "MX" else m, ER=er, PR=pr, HER2=her2)
    return text, truth


def lung():
    histo = pick(("adenocarcinoma", "8140"), ("invasive adenocarcinoma, acinar predominant", "8140"),
                 ("squamous cell carcinoma", "8070"), ("keratinizing squamous cell carcinoma", "8070"))
    side = pick("right", "left")
    lobe, topo = R.choice(list(LUNG_SITES.items()) if side == "right" else [("upper lobe", "C34.1"), ("lower lobe", "C34.3")])
    egfr = R.random() < 0.2 if histo[1] == "8140" else False
    alk = R.random() < 0.05 if histo[1] == "8140" and not egfr else False
    pdl1 = R.choice([0, 1, 5, 20, 50, 80])
    t, n, m, stage_text = tnm()
    text = (f"Lung, {side} {lobe}, lobectomy:\n- {histo[0].capitalize()}.\n- {stage_text}.\nMolecular and IHC studies:\n"
            f"{pick('EGFR mutation', 'EGFR')}: {pick('Detected (exon 19 deletion)', 'Positive, L858R') if egfr else pick('Not detected', 'Negative', 'wild-type')}\n"
            f"ALK {pick('(D5F3)', 'rearrangement')}: {'Positive' if alk else pick('Negative', 'Not detected')}\n"
            f"PD-L1 (22C3) tumor proportion score: {pdl1}%")
    truth = dict(group="Solid tumor", topography=topo, histology=histo[1], laterality=side.capitalize(),
                 pT=t, pN=n, pM=None if m == "MX" else m, EGFR=egfr, ALK=alk, PDL1_TPS=pdl1)
    return text, truth


def colon():
    site, topo = R.choice(list(COLON_SITES.items()))
    msi_high = R.random() < 0.15
    kras = R.random() < 0.4
    t, n, m, stage_text = tnm()
    mmr = (pick("Loss of MLH1 and PMS2 expression (mismatch repair deficient)", "MMR deficient: MLH1/PMS2 lost")
           if msi_high else pick("MLH1, PMS2, MSH2, MSH6: intact nuclear expression (mismatch repair proficient)",
                                 "Mismatch repair proteins intact (pMMR)"))
    text = (f"Colon, {site}, resection:\n- {pick('Adenocarcinoma', 'Invasive adenocarcinoma, moderately differentiated')}.\n"
            f"- {stage_text}.\nAncillary studies:\n{mmr}\nKRAS: {pick('Mutation detected (G12D)', 'Positive (G12V)') if kras else pick('Wild-type', 'No mutation detected')}")
    truth = dict(group="Solid tumor", topography=topo, histology="8140", laterality=None, pT=t, pN=n,
                 pM=None if m == "MX" else m, MMR_deficient=msi_high, KRAS=kras)
    return text, truth


def prostate():
    g1, g2 = R.choice([(3, 3), (3, 4), (4, 3), (4, 4), (4, 5)])
    gg = {(3, 3): 1, (3, 4): 2, (4, 3): 3, (4, 4): 4, (4, 5): 5}[(g1, g2)]
    t, n, m, stage_text = tnm()
    text = (f"Prostate, radical prostatectomy:\n- {pick('Prostatic adenocarcinoma', 'Adenocarcinoma of the prostate, acinar type')}.\n"
            f"- Gleason score {g1}+{g2}={g1 + g2} (Grade Group {gg}).\n- {stage_text}.")
    truth = dict(group="Solid tumor", topography="C61.9", histology="8140", laterality=None, pT=t, pN=n,
                 pM=None if m == "MX" else m, Gleason=f"{g1}+{g2}", GradeGroup=gg)
    return text, truth


def ihc_sentence(pos, neg):
    style = R.randint(0, 2)
    if style == 0:
        return f"Neoplastic cells are positive for {', '.join(pos[:-1]) + ' and ' + pos[-1] if len(pos) > 1 else pos[0]}, and negative for {', '.join(neg)}."
    if style == 1:
        return "Immunophenotype: " + ", ".join([f"{p}+" for p in pos] + [f"{q}-" for q in neg]) + "."
    return f"IHC: {'; '.join(f'{p} positive' for p in pos)}; {'; '.join(f'{q} negative' for q in neg)}."


def lymphoma():
    kind = R.choice(["DLBCL", "FL", "CHL", "CLL"])
    region, topo = R.choice(list(NODE_SITES.items()))
    if kind == "DLBCL":
        gcb = R.random() < 0.5
        pos = ["CD20", "PAX5", "BCL6"] + (["CD10"] if gcb else ["MUM1"]) + (["BCL2"] if R.random() < 0.5 else [])
        neg = ["CD3", "CD5"] + (["MUM1"] if gcb else ["CD10"])
        histo, name = "9680", pick("Diffuse large B-cell lymphoma", "Large B-cell lymphoma, diffuse", "DLBCL")
        extra = f"\nCell of origin (Hans algorithm): {'germinal center B-cell (GCB) type' if gcb else 'non-germinal center (activated B-cell) type'}.\nKi-67: {R.randint(60, 95)}%"
    elif kind == "FL":
        pos, neg = ["CD20", "CD10", "BCL2", "BCL6"], ["CD5", "cyclin D1"]
        histo, name = "9690", pick("Follicular lymphoma, grade 1-2", "Follicular lymphoma, low grade")
        extra = ""
    elif kind == "CHL":
        pos, neg = ["CD30", "CD15", "PAX5 (weak)"], ["CD20", "CD45", "ALK"]
        histo, name = "9663", pick("Classic Hodgkin lymphoma, nodular sclerosis type", "Hodgkin lymphoma, classic, nodular sclerosis")
        extra = ""
    else:
        pos, neg = ["CD20 (dim)", "CD5", "CD23"], ["CD10", "cyclin D1"]
        histo, name = "9823", pick("Small lymphocytic lymphoma / chronic lymphocytic leukemia", "CLL/SLL")
        extra = ""
    text = (f"Lymph node, {region}, excisional biopsy:\n- {name}.\nImmunohistochemistry: {ihc_sentence(pos, neg)}{extra}")
    markers = {m.split(" ")[0]: True for m in pos}
    markers.update({m.split(" ")[0]: False for m in neg})
    truth = dict(group="Lymphoma", topography=topo, histology=histo, laterality=None, pT=None, pN=None, pM=None,
                 lymphoma_markers=markers)
    return text, truth


def wrap(body, kind):
    history = pick("", "", f"CLINICAL HISTORY: {pick('Rule out lymphoma.', 'History of breast cancer, now with new mass.', 'Abnormal imaging.', 'Rule out metastatic carcinoma.')}\n\n")
    header = pick("FINAL DIAGNOSIS:", "DIAGNOSIS:", "Final Pathologic Diagnosis")
    comment = pick("", "", "\nCOMMENT: Intradepartmental consultation obtained. Findings discussed with the clinical team.")
    text = f"SURGICAL PATHOLOGY REPORT\n\n{history}{header}\n{body}{comment}\n"
    text = text if R.random() > 0.15 else text.upper()
    return typo(text, 0.004)


def main():
    makers = [breast] * 220 + [lung] * 160 + [colon] * 120 + [prostate] * 100 + [lymphoma] * 200
    R.shuffle(makers)
    reports, truths = [], []
    for i, f in enumerate(makers, 1):
        body, truth = f()
        rid = f"S{i:04d}"
        reports.append(dict(report_id=rid, text=wrap(body, f.__name__)))
        truths.append(dict(report_id=rid, **truth))
    out = ROOT / "data/synthetic"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pathology_reports.jsonl").write_text("\n".join(json.dumps(r) for r in reports))
    (out / "ground_truth.jsonl").write_text("\n".join(json.dumps(t) for t in truths))
    print(f"{len(reports)} reports written")


if __name__ == "__main__":
    main()
