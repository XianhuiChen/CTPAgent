"""Trial tables, factor labels, optional EHR cohort features, and the pooled training data.

Trial tables:  <data_dir>/phase_{I,II,III}_cohort_count_{train,valid,test}.csv
EHR features:  <data_dir>/phase_{I,II,III}_ehr_only.csv   (optional, one row per nctid; see data/README.md)
"""
import ast
import os

import numpy as np
import pandas as pd
import torch

from config import DATA_DIR, OUT_DIR

PHASES = ["I", "II", "III"]
SPLITS = ("train", "valid", "test")
AGENT_TASK = {"a": "accrual", "s": "safety", "f": "efficacy"}

# TrialPanorama normalized termination reason -> factor task whose negative class it defines
FACTOR_REASON = {"accrual": "enrollment issues", "safety": "safety issues", "efficacy": "lack of efficacy"}

# Table 1 categories from TrialPanorama's normalized reason
TP_CATEGORY = {
    "enrollment issues": "Accrual/Recruitment Issues",
    "safety issues": "Safety Concerns",
    "lack of efficacy": "Lack of Efficacy",
    "funding issues": "Funding/Business Decision",
    "business decision": "Funding/Business Decision",
    "sponsor decision": "Funding/Business Decision",
}

# ------------------------------------------------------------------ EHR cohort features (cohort retrieval agent)
# Columns read from phase_<P>_ehr_only.csv
EHR_FEATURE_COLUMNS = [
    "ehr_total_patients",     # patients in the EHR cohort retrieved for the trial
    "ehr_log_patients",
    "ehr_prevalence",
    "ehr_is_rare",
    "ehr_pct_age_eligible",   # % of the cohort inside the trial's age limits (0-100)
    "ehr_age_avg",
    "ehr_age_std",
    "ehr_pct_female",
    "ehr_n_prefixes_found",   # ICD prefixes of the trial found in the EHR
]
# Feature sets given to the model (--ehr_feature_set)
EHR_FEATURE_SETS = {
    "none": [],
    "compact": ["ehr_pct_female", "ehr_n_prefixes_found", "ehr_log_eligible_patients", "ehr_log_accrual_to_eligible"],
    "all": ["ehr_log_patients", "ehr_prevalence", "ehr_is_rare", "ehr_pct_age_eligible", "ehr_age_avg", "ehr_age_std",
            "ehr_pct_female", "ehr_n_prefixes_found", "ehr_log_eligible_patients", "ehr_log_accrual_to_ehr",
            "ehr_log_accrual_to_eligible"],
}


def add_ehr_engineered_features(df):
    """Eligible pool and planned-accrual ratios (needs ehr_total_patients, ehr_pct_age_eligible, target_accrual)."""
    if not {"ehr_total_patients", "ehr_pct_age_eligible", "target_accrual"}.issubset(df.columns):
        return df
    df = df.copy()
    total = pd.to_numeric(df["ehr_total_patients"], errors="coerce").fillna(0).clip(lower=0)
    pct_age = pd.to_numeric(df["ehr_pct_age_eligible"], errors="coerce").fillna(0).clip(0, 100) / 100.0
    target = pd.to_numeric(df["target_accrual"], errors="coerce").fillna(0).clip(lower=0)
    eligible = total * pct_age
    df["ehr_log_eligible_patients"] = np.log1p(eligible)
    df["ehr_log_accrual_to_ehr"] = np.log1p(target) - np.log1p(total)
    df["ehr_log_accrual_to_eligible"] = np.log1p(target) - np.log1p(eligible)
    return df


def load_ehr(trials, data_dir=DATA_DIR, feature_set="compact"):
    """Per-trial EHR features indexed by nctid, or None when there is nothing to use.

    trials: one row per nctid with target_accrual (used for the engineered ratios).
    Trials without a row in the EHR files stay NaN here; PooledData fills them with training medians and adds a
    missing indicator per feature.
    """
    cols = EHR_FEATURE_SETS[feature_set]
    files = [os.path.join(data_dir, f"phase_{ph}_ehr_only.csv") for ph in PHASES]
    found = [f for f in files if os.path.exists(f)]
    if not cols:
        print("[EHR] feature set 'none': cohort agent uses target accrual only", flush=True)
        return None
    if not found:
        print(f"[EHR] no phase_<P>_ehr_only.csv in {data_dir}; falling back to target accrual only", flush=True)
        return None
    frames, used = [], []
    for f in found:                    # skip placeholder files (every EHR value 0 or empty)
        x = pd.read_csv(f)
        vals = x[[c for c in EHR_FEATURE_COLUMNS if c in x.columns]].apply(pd.to_numeric, errors="coerce").fillna(0)
        if vals.empty or not vals.values.any():
            print(f"[EHR] {os.path.basename(f)} has no non-zero EHR values (placeholder); skipped", flush=True)
            continue
        frames.append(x)
        used.append(f)
    if not frames:
        print("[EHR] no usable EHR files; falling back to target accrual only", flush=True)
        return None
    ehr = pd.concat(frames, ignore_index=True)
    ehr["nctid"] = ehr["nctid"].astype(str)
    keep = ["nctid"] + [c for c in EHR_FEATURE_COLUMNS if c in ehr.columns]
    ehr = ehr[keep].drop_duplicates("nctid")
    missing = sorted(set(trials.nctid.astype(str)) - set(ehr.nctid))
    print(f"[EHR] files: {', '.join(os.path.basename(f) for f in used)}; trials without EHR: {len(missing)} of {len(trials)}", flush=True)
    x = trials[["nctid", "target_accrual"]].astype({"nctid": str}).merge(ehr, on="nctid", how="left")
    has_row = x.nctid.isin(ehr.nctid).values
    x = add_ehr_engineered_features(x)
    x.loc[~has_row, [c for c in x.columns if c.startswith("ehr_")]] = np.nan
    use = [c for c in cols if c in x.columns]
    if not use:
        print(f"[EHR] none of the '{feature_set}' columns are in the EHR files; falling back to target accrual only", flush=True)
        return None
    print(f"[EHR] feature set '{feature_set}': {', '.join(use)}", flush=True)
    return x.set_index("nctid")[use].apply(pd.to_numeric, errors="coerce")


# ------------------------------------------------------------------ trial tables
def parse_list(text):
    """"['a', 'b']" -> ['a', 'b']; tolerant of NaN and malformed strings."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    try:
        v = ast.literal_eval(text)
    except Exception:
        return []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]


def parse_icd(text):
    """HINT nested format '["[\'K05.3\']", "[\'K05.3\']"]' -> flat unique list of codes."""
    codes = []
    for sub in parse_list(text):
        inner = parse_list(sub) if sub.strip().startswith("[") else [sub]
        codes.extend(c.strip() for c in inner)
    seen, out = set(), []
    for c in codes:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def clean_drugs(text):
    seen, out = set(), []
    for d in parse_list(text):
        d = d.strip().lower()
        if d and "placebo" not in d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def start_year(row):
    for col in ("start_date", "study_first_submitted_date"):
        v = row.get(col)
        if isinstance(v, str):
            for tok in v.replace("/", "-").split("-"):
                if len(tok) == 4 and tok.isdigit():
                    return int(tok)
    return np.nan


def text_key(drugs, diseases, year):
    """Key of one ADE/MOA agent text: drug set, first 5 diseases, trial start year."""
    y = "" if pd.isna(year) else str(int(year))
    return "; ".join(drugs) + " ||| " + "; ".join(diseases[:5]) + " ||| " + y


def keyword_category(reason):
    """Keyword rule on the free-text why_stop (kept for comparison with TrialPanorama's normalized reason)."""
    if reason is None or pd.isna(reason) or str(reason).strip() == "":
        return "Other/Unspecified Reasons"
    r = str(reason).lower()
    if "accrual" in r or "enroll" in r or "recruit" in r:
        return "Accrual/Recruitment Issues"
    if "safety" in r or "toxicity" in r or "adverse" in r:
        return "Safety Concerns"
    if "efficacy" in r or "futility" in r or "lack of benefit" in r:
        return "Lack of Efficacy"
    if "funding" in r or "business" in r or "sponsor" in r or "support" in r:
        return "Funding/Business Decision"
    return "Other/Unspecified Reasons"


def load_phase(phase, split, data_dir=DATA_DIR):
    df = pd.read_csv(os.path.join(data_dir, f"phase_{phase}_cohort_count_{split}.csv"), low_memory=False)
    df["split"] = split
    df["drug_list"] = df["drugs"].apply(clean_drugs)
    df["disease_list"] = df["diseases"].apply(lambda t: [d.strip().lower() for d in parse_list(t)])
    df["smiles_list"] = df["smiless"].apply(parse_list)
    df["icd_list"] = df["icdcodes"].apply(parse_icd)
    df["year"] = df.apply(start_year, axis=1)
    df["text_key"] = [text_key(a, b, y) for a, b, y in zip(df.drug_list, df.disease_list, df.year)]
    df["target_accrual"] = pd.to_numeric(df["target_accrual"], errors="coerce")
    # factor labels: success = 1, termination for that reason = 0, every other trial excluded (NaN)
    for task, reason in FACTOR_REASON.items():
        lab = pd.Series(np.nan, index=df.index)
        lab[df["label"] == 1] = 1.0
        lab[(df["label"] == 0) & (df["normalized_reason"] == reason)] = 0.0
        df[f"{task}_label"] = lab
    return df


def load_all(phase, data_dir=DATA_DIR):
    return {s: load_phase(phase, s, data_dir) for s in SPLITS}


# ------------------------------------------------------------------ design-stage feature blocks
def design_features(df):
    """Allocation, intervention model, primary purpose, masking, sex, healthy volunteers, age limits (years)."""
    X = pd.DataFrame(index=df.index)
    for c in ["allocation", "intervention_model", "primary_purpose", "masking", "gender", "healthy_volunteers"]:
        X = X.join(pd.get_dummies(df[c].fillna("NA").astype(str).str.lower(), prefix=c).astype(np.float32))
    for c in ["minimum_age", "maximum_age"]:
        v = df[c].astype(str).str.extract(r"([\d.]+)\s*(year|month|week|day)", expand=True)
        num = pd.to_numeric(v[0], errors="coerce")
        unit = v[1].map({"year": 1, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365})
        X[c] = (num * unit).astype(np.float32)
    return X


def precedent_path(out_dir=OUT_DIR):
    for p in (os.path.join(out_dir, "precedent_features.csv"), os.path.join(out_dir, "explore", "history_features.csv")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"precedent features not found in {out_dir}; run build_precedents.py first")


# ------------------------------------------------------------------ pooled data for training
class PooledData:
    """Phases I-III in one table. Training and validation trials are de-duplicated by nctid (phase I/II and II/III
    trials appear in two phase files); test keeps one row per phase so that every phase is scored on its own table.

    extras: feature blocks for the trial encoder ("design", "hist"); the phase block is always added.
    ehr_feature_set: "none" | "compact" | "all"; ignored when no phase_<P>_ehr_only.csv exists.
    """

    def __init__(self, extras=("design", "hist"), device="cpu", max_rows=0, data_dir=DATA_DIR, out_dir=OUT_DIR,
                 ehr_feature_set="compact"):
        frames = {s: [] for s in SPLITS}
        for ph in PHASES:
            for s, df in load_all(ph, data_dir).items():
                frames[s].append(df.assign(ph=ph))
        d = {s: pd.concat(v, ignore_index=True) for s, v in frames.items()}
        for s in ("train", "valid"):
            d[s] = d[s].drop_duplicates("nctid").reset_index(drop=True)
        if max_rows:  # smoke test only
            d = {s: df.groupby(["ph", "label"]).head(max_rows // 6).reset_index(drop=True) for s, df in d.items()}
        self.d, self.device = d, device
        tr = d["train"]
        self.codes = sorted({c for df in d.values() for cs in df.icd_list for c in cs})
        self.crit = torch.load(os.path.join(out_dir, "emb_criteria.pt"))
        self.text = {k: torch.load(os.path.join(out_dir, f"emb_text_{k}.pt")) for k in ("ade", "moa")
                     if os.path.exists(os.path.join(out_dir, f"emb_text_{k}.pt"))}
        ta = np.log1p(tr.target_accrual.fillna(0).clip(lower=0))
        self.ta_mu, self.ta_sd = ta.mean(), ta.std() + 1e-6
        self.year_med = tr.year.median()
        uniq = pd.concat(d.values()).drop_duplicates("nctid").reset_index(drop=True)

        # EHR cohort features -> cohort agent only. Median fill + standardisation from training trials, plus one
        # missing indicator per feature, so trials without EHR data are kept.
        self.ehr_cols = []
        ehr = load_ehr(uniq, data_dir, ehr_feature_set)
        if ehr is not None:
            trx = ehr.reindex(tr.nctid.astype(str))
            self.ehr_med = trx.median().fillna(0)
            filled = trx.fillna(self.ehr_med)
            self.ehr_mu, self.ehr_sd = filled.mean(), filled.std() + 1e-6
            self.ehr, self.ehr_cols = ehr, list(ehr.columns)
            print(f"[EHR] {len(self.ehr_cols)} features; training coverage {trx.notna().any(axis=1).mean():.3f}", flush=True)

        blocks = {}
        ph = uniq.phase.fillna("").str.lower()
        blocks["phase"] = pd.DataFrame({"p1": ph.str.contains("1").astype(float), "p2": ph.str.contains("2").astype(float),
                                        "p3": ph.str.contains("3").astype(float)}, index=uniq.nctid)
        if "design" in extras:
            blocks["design"] = design_features(uniq).set_index(uniq.nctid)
        if "hist" in extras:
            h = pd.read_csv(precedent_path(out_dir)).drop_duplicates("nctid").set_index("nctid")
            blocks["hist"] = h[[c for c in h.columns if c.startswith("h_")]].reindex(uniq.nctid)
        self.blocks = {}
        for k, X in blocks.items():
            X = X.astype(float)
            miss = X.isna()
            Xtr = X.reindex(tr.nctid)
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1).fillna(1)
            Z = ((X - mu) / sd).fillna(0)
            if miss.values.any():
                Z = pd.concat([Z, miss.loc[:, miss.any()].astype(float).add_suffix("_miss")], axis=1)
            self.blocks[k] = Z
        self.extra_dims = {k: v.shape[1] for k, v in self.blocks.items()}
        print("[blocks]", self.extra_dims, flush=True)

    @property
    def ehr_dim(self):
        return 2 * len(self.ehr_cols)

    def ehr_summary(self, nctid):
        """Raw EHR values of one trial (for the Reasoning Agent), or None."""
        if not self.ehr_cols or str(nctid) not in self.ehr.index:
            return None
        r = self.ehr.loc[str(nctid)]
        return None if r.isna().all() else {k: (None if pd.isna(v) else float(v)) for k, v in r.items()}

    def batch(self, df):
        dev = self.device
        b = dict(smiles=list(df.smiles_list), icd=list(df.icd_list))
        b["ta"] = torch.tensor(((np.log1p(df.target_accrual.fillna(0).clip(lower=0)) - self.ta_mu) / self.ta_sd).values,
                               dtype=torch.float, device=dev)
        b["year"] = torch.tensor(((df.year.fillna(self.year_med) - 1950) / 100).values, dtype=torch.float, device=dev)
        b["crit"] = torch.stack([self.crit[n].float() if n in self.crit else torch.zeros(2, 768) for n in df.nctid]).to(dev)
        for k, emb in self.text.items():
            b[k] = torch.stack([emb[t].float() if t in emb else torch.zeros(768) for t in df.text_key]).to(dev)
        if self.ehr_cols:
            x = self.ehr.reindex(df.nctid.astype(str))
            miss = x.isna().values.astype(np.float32)
            x = ((x.fillna(self.ehr_med) - self.ehr_mu) / self.ehr_sd).values.astype(np.float32)
            b["ehr"] = torch.tensor(np.concatenate([x, miss], 1), device=dev)
        for k, Z in self.blocks.items():
            b[k] = torch.tensor(Z.loc[df.nctid].values, dtype=torch.float, device=dev)
        return b
