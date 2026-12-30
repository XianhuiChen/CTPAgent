# Data

The trial tables and the EHR files are not distributed with this repository. Put them in this folder, or point
`CTP_DATA` (or `train_predictor.py --data_dir`) to another folder.

## Trial tables (required)

`phase_{I,II,III}_cohort_count_{train,valid,test}.csv`: TrialPanorama converted to the TOP (HINT) format.
Each file has one row per trial. Phase I/II and phase II/III trials appear in both phase files.

| column | content |
|---|---|
| `nctid` | ClinicalTrials.gov ID |
| `label` | 1 = completed and met the primary end point; 0 = completed without meeting it, or terminated |
| `status` | `completed` or `terminated` |
| `why_stop` | free-text termination reason |
| `normalized_reason` | TrialPanorama normalized termination reason (`enrollment issues`, `safety issues`, `lack of efficacy`, ...); defines the factor labels |
| `phase` | registry phase string, e.g. `phase 1/phase 2` |
| `diseases`, `icdcodes` | condition names and ICD-10 codes (Python list strings; `icdcodes` in HINT's nested format) |
| `drugs`, `smiless` | intervention names and SMILES strings (Python list strings) |
| `criteria` | eligibility criteria text |
| `title`, `start_date`, `completion_date`, `study_first_submitted_date`, `sponsor` | registry fields |
| `target_accrual` | anticipated enrollment at registration (used only by the cohort agent) |
| `allocation`, `intervention_model`, `primary_purpose`, `masking`, `gender`, `healthy_volunteers`, `minimum_age`, `maximum_age` | design fields (design token) |

Split: trials that started on or after 2014-01-01 are the test set; trials completed before that date are split
9:1 into training and validation sets.

## EHR cohort features (optional)

`phase_{I,II,III}_ehr_only.csv`: one row per `nctid`, produced by the Cohort Retrieval Agent's query against the
EHR (generate_cohort_sql.py writes the queries). When these files exist, `train_predictor.py` gives the cohort agent EHR features; when
they do not, it prints a message and the cohort agent uses the trial's diseases, criteria, and target accrual only.
Trials missing from the files are kept: their values are filled with training medians and flagged by missing
indicators. The three phase files may overlap; the first row of each `nctid` is used.

| column | content |
|---|---|
| `nctid` | ClinicalTrials.gov ID |
| `ehr_total_patients` | patients in the EHR cohort retrieved for the trial |
| `ehr_log_patients` | log(1 + `ehr_total_patients`) |
| `ehr_prevalence` | prevalence of the trial's conditions in the EHR population, as provided by the cohort export |
| `ehr_is_rare` | rare-condition flag, as provided by the cohort export |
| `ehr_pct_age_eligible` | % of the cohort within the trial's age limits (0-100) |
| `ehr_age_avg`, `ehr_age_std` | mean and SD of age in the cohort |
| `ehr_pct_female` | % female in the cohort |
| `ehr_n_prefixes_found` | number of the trial's ICD-10 prefixes found in the EHR |

Derived in `utils/data.py` (`add_ehr_engineered_features`):

| feature | definition |
|---|---|
| `ehr_log_eligible_patients` | log(1 + `ehr_total_patients` × `ehr_pct_age_eligible` / 100) |
| `ehr_log_accrual_to_ehr` | log(1 + target accrual) − log(1 + `ehr_total_patients`) |
| `ehr_log_accrual_to_eligible` | log(1 + target accrual) − log(1 + eligible patients) |

Feature sets (`train_predictor.py --ehr_feature_set`):

| set | features |
|---|---|
| `none` | no EHR features (target accrual only) |
| `compact` (default) | `ehr_pct_female`, `ehr_n_prefixes_found`, `ehr_log_eligible_patients`, `ehr_log_accrual_to_eligible` |
| `all` | `ehr_log_patients`, `ehr_prevalence`, `ehr_is_rare`, `ehr_pct_age_eligible`, `ehr_age_avg`, `ehr_age_std`, `ehr_pct_female`, `ehr_n_prefixes_found`, `ehr_log_eligible_patients`, `ehr_log_accrual_to_ehr`, `ehr_log_accrual_to_eligible` |

Columns that are absent from the files are skipped. Any other numeric cohort feature can be added by listing it in
`EHR_FEATURE_COLUMNS` and in a feature set in `utils/data.py`.

EHR data are patient-level only inside the EHR environment; these files contain per-trial aggregates.
