"""Rule-based extraction of cancer facts from surgical pathology report text.

extract(text) returns a dict with: group (Solid tumor or Lymphoma), ICD-O-3 topography and histology,
laterality, pT, pN, pM, and biomarkers (ER, PR, HER2, EGFR, ALK, PD-L1 TPS, MMR status, KRAS, Gleason,
Grade Group, and lymphoma immunophenotype markers).

Design choices:
- The CLINICAL HISTORY section is removed first, so "rule out lymphoma" never drives the answer.
- Each biomarker is read from its own result line or clause, with negation words checked in that span only.
- Version 1 (fuzzy=False) uses exact patterns only. Version 2 (fuzzy=True, the default) adds fuzzy matching
  (rapidfuzz) for histology, sites, laterality, and biomarker labels so typos in reports do not break extraction.
"""
import re

from rapidfuzz import fuzz

HISTOLOGY = [  # (ICD-O-3 histology, exact pattern, phrase for fuzzy fallback)
    ("9663", r"hodgkin", "hodgkin lymphoma"),
    ("9690", r"follicular lymphoma", "follicular lymphoma"),
    ("9823", r"lymphocytic leuk|small lymphocytic lymphoma|\bcll\b|\bsll\b", "small lymphocytic lymphoma"),
    ("9680", r"large b-cell|\bdlbcl\b", "diffuse large b-cell lymphoma"),
    ("8520", r"lobular carcinoma", "lobular carcinoma"),
    ("8500", r"ductal carcinoma|no special type", "ductal carcinoma"),
    ("8070", r"squamous cell carcinoma", "squamous cell carcinoma"),
    ("8140", r"adenocarcinoma", "adenocarcinoma"),
]
SITES = [  # (pattern in the specimen line, topography)
    (r"upper outer", "C50.4"), (r"upper inner", "C50.2"), (r"lower outer", "C50.5"), (r"lower inner", "C50.3"),
    (r"central", "C50.1"), (r"breast", "C50.9"),
    (r"upper lobe", "C34.1"), (r"middle lobe", "C34.2"), (r"lower lobe", "C34.3"), (r"lung", "C34.9"),
    (r"cecum", "C18.0"), (r"ascending", "C18.2"), (r"transverse", "C18.4"), (r"descending", "C18.6"),
    (r"sigmoid", "C18.7"), (r"colon", "C18.9"), (r"prostat", "C61.9"),
    (r"cervical", "C77.0"), (r"mediastinal", "C77.1"), (r"mesenteric", "C77.2"), (r"axillary", "C77.3"),
    (r"inguinal", "C77.4"), (r"lymph node", "C77.9"),
]
NEG = r"negative|not detected|wild-type|wild type|no mutation|not amplified|not identified|absent"
POS = r"positive|reactive|detected|amplified|mutation"
MARKER = r"(cd\d+[a-z]?|pax5|bcl6|bcl2|mum1|cyclin d1|alk)"


def clean(text):
    t = text.lower()
    t = re.sub(r"clinical history:.*?(\n\s*\n|$)", "\n", t, flags=re.S)   # drop clinical history section
    return t


FUZZY = True


def fz(term, text, cutoff=88):
    """Fuzzy containment: does a close variant of term appear in text?"""
    return FUZZY and fuzz.partial_ratio(term, text) >= cutoff


def specimen_line(t):
    for line in t.splitlines():
        if re.search(r"(breast|lung|colon|prostate|lymph node).*:", line):
            return line
        if FUZZY and line.rstrip().endswith(":") and any(fz(w, line, 85) for w in ["breast", "lung", "colon", "prostate", "lymph node"]):
            return line
    return ""


def histology(t):
    # Read the diagnosis lines ("- ...") first, so words elsewhere (e.g. "B-cell" typed as "B-cll") cannot mislead.
    dx = "\n".join(l for l in t.splitlines() if l.strip().startswith("-"))
    for scope in (dx, t):
        for code, pat, _ in HISTOLOGY:
            if scope and re.search(pat, scope):
                return code
    best = max(HISTOLOGY, key=lambda h: fuzz.partial_ratio(h[2], t))
    return best[0] if fuzz.partial_ratio(best[2], t) >= 88 else None


def topography(spec):
    # Most specific sites are listed first; each is tried exactly, then fuzzily, before falling back to the organ.
    for pat, code in SITES:
        if re.search(pat, spec) or (len(pat) > 6 and fz(pat, spec, 90)):
            return code
    return None


def laterality(spec):
    if m := re.search(r"\b(right|left)\b", spec):
        return m.group(1).capitalize()
    if FUZZY:
        for tok in re.findall(r"[a-z]{3,6}", spec):
            for side in ("right", "left"):
                if fuzz.ratio(tok, side) >= 80:
                    return side.capitalize()
    return None


def tnm(t):
    out = {}
    t_ = re.search(r"\b(?:y?p)?t(is|[0-4][a-d]?)(?=\s|,|\.|p?n|$)", t)
    n_ = re.search(r"(?:\b|(?<=\d)|(?<=[a-d]))(?:y?p)?n([0-3][a-c]?)\b", t)
    m_ = re.search(r"(?:\b|(?<=\s))p?m([01])\b", t)
    out["pT"] = f"T{t_.group(1)}" if t_ else None
    out["pN"] = f"N{n_.group(1)}" if n_ else None
    out["pM"] = f"M{m_.group(1)}" if m_ else None
    for k in ("pT", "pN"):
        if out[k] and out[k][-1].isalpha():
            out[k] = out[k][:2] + out[k][2:].lower()
    return out


def status(span):
    """True, False, or None from one result span; negation wins over a later 'positive' word only if it comes first."""
    neg, pos = re.search(NEG, span), re.search(POS, span)
    if neg and (not pos or neg.start() <= pos.start()):
        return False
    if pos:
        return True
    if FUZZY:
        toks = re.findall(r"[a-z]+", span)
        for i, tok in enumerate(toks):
            if fuzz.ratio(tok, "negative") >= 80 or (fuzz.ratio(tok, "detected") >= 80 and i and toks[i - 1] in ("not", "nt", "no", "ot")):
                return False
            if fuzz.ratio(tok, "positive") >= 80 or fuzz.ratio(tok, "detected") >= 80 or fuzz.ratio(tok, "reactive") >= 80:
                return True
    return None


def line_with(t, pat, labels=()):
    for line in t.splitlines():
        if re.search(pat, line):
            return line
    if FUZZY:
        for line in t.splitlines():
            head = re.split(r"[:(]| - | positive| negative", line)[0].strip()
            if any(fuzz.ratio(head, lab) >= 80 or (len(lab) > 6 and fuzz.partial_ratio(lab, head) >= 88) for lab in labels):
                return line
    return None


def her2(t):
    line = line_with(t, r"her2")
    if not line:
        return None
    score = re.search(r"\b([0-3])\+", line)
    if score and score.group(1) == "2":
        return bool(re.search(r"fish (amplified|positive)", line))
    if score:
        return score.group(1) == "3"
    return status(line)


def lymphoma_markers(t):
    calls = {}
    for m in re.finditer(r"positive for ([^.;]*?)(?:, and negative for ([^.;]*))?[.;]", t):
        for name in re.findall(MARKER, m.group(1)):
            calls[name] = True
        if m.group(2):
            for name in re.findall(MARKER, m.group(2)):
                calls[name] = False
    for name, sign in re.findall(MARKER + r"\s*(?:\([a-z]+\))?\s*([+-])", t):
        calls[name] = sign == "+"
    for name, word in re.findall(MARKER + r"\s*(?:\([a-z]+\))?\s+([a-z]{5,9})\b", t):
        if word in ("positive", "negative"):
            calls[name] = word == "positive"
        elif FUZZY and max(fuzz.ratio(word, "positive"), fuzz.ratio(word, "negative")) >= 80:
            calls[name] = fuzz.ratio(word, "positive") > fuzz.ratio(word, "negative")
    if FUZZY:  # "positve for X, Y" or "negatve for Z" with a typo in the keyword
        for m in re.finditer(r"\b([a-z]{6,9}) for ([^.;]*)", t):
            w = m.group(1)
            if w not in ("positive", "negative") and max(fuzz.ratio(w, "positive"), fuzz.ratio(w, "negative")) >= 80:
                for name in re.findall(MARKER, m.group(2).split(", and ")[0]):
                    calls.setdefault(name, fuzz.ratio(w, "positive") > fuzz.ratio(w, "negative"))
    norm = {}
    for k, v in calls.items():
        key = {"cyclin d1": "cyclin"}.get(k, k.upper())
        norm[key] = v
    return norm


def extract(text, fuzzy=True):
    global FUZZY
    FUZZY = fuzzy
    t = clean(text)
    spec = specimen_line(t)
    h = histology(t)
    out = dict(group=None if h is None else ("Lymphoma" if int(h) >= 9590 else "Solid tumor"),
               histology=h, topography=topography(spec),
               laterality=laterality(spec) if (out_topo := topography(spec)) and out_topo[:3] in ("C50", "C34") else None)
    if out["group"] == "Lymphoma":
        out.update(pT=None, pN=None, pM=None, lymphoma_markers=lymphoma_markers(t))
        return out
    out.update(tnm(t))
    if out["topography"] and out["topography"].startswith("C50"):
        er = line_with(t, r"^(er\b|estrogen receptor)|negative for (er|estrogen)", ("er", "estrogen receptor"))
        pr = line_with(t, r"^(pr\b|progesterone receptor)|negative for (pr|progesterone)", ("pr", "progesterone receptor"))
        out.update(ER=status(er) if er else None, PR=status(pr) if pr else None, HER2=her2(t))
    elif out["topography"] and out["topography"].startswith("C34"):
        e, a = line_with(t, r"^egfr", ("egfr", "egfr mutation")), line_with(t, r"^alk", ("alk",))
        p = re.search(r"tumor proportion score:\s*(\d+)%", t) or (re.search(r"pd-l1.*?(\d+)%", t) if FUZZY else None)
        out.update(EGFR=status(e.split(":", 1)[1]) if e else None, ALK=status(a.split(":", 1)[1]) if a else None,
                   PDL1_TPS=int(p.group(1)) if p else None)
    elif out["topography"] and out["topography"].startswith("C18"):
        mmr = line_with(t, r"mmr|mismatch repair|mlh1", ("mismatch repair proteins intact", "mmr deficient"))
        k = line_with(t, r"^kras", ("kras",))
        out.update(MMR_deficient=bool(re.search(r"loss|lost|deficient|dmmr", mmr) or (FUZZY and fz("deficient", mmr, 85))) if mmr else None,
                   KRAS=status(k.split(":", 1)[1]) if k else None)
    elif out["topography"] == "C61.9":
        g = re.search(r"gleason score (\d)\s*\+\s*(\d)", t) or (re.search(r"(\d)\s*\+\s*(\d)\s*=\s*\d+", t) if FUZZY else None)
        gg = re.search(r"grade group (\d)", t) or (re.search(r"g\w{0,4}\s*g\w{0,4}\s*(\d)\)", t) if FUZZY else None)
        out.update(Gleason=f"{g.group(1)}+{g.group(2)}" if g else None, GradeGroup=int(gg.group(1)) if gg else None)
    return out
