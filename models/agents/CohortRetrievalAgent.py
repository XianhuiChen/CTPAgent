"""Cohort Retrieval Agent: turns a trial's diseases, drugs, and eligibility criteria into a SQL query that retrieves the
eligible cohort from the EHR and its age, sex, and race distribution.

The SQL is run inside the EHR environment (the schema below is an Epic Caboodle-style schema; adapt SCHEMA to
yours). The per-trial aggregates are then written to data/phase_<P>_ehr_only.csv (columns in data/README.md),
which train_predictor.py feeds to the accrual predictor. Patient-level data never leave the EHR environment.

usage: generate_cohort_sql.py (one query per trial -> out/cohort_sql.jsonl)
"""
import json
import re

SCHEMA = """
Table: filteredaccess_diagnosisdim | Columns: DiagnosisKey(integer),Name(string)
Table: filteredaccess_diagnosiseventfact | Columns: DiagnosisEventKey(integer), DiagnosisKey(integer),StartDate(integer),EncounterKey(integer),EndDateKey(integer),PatientDurableKey(integer)
Table: filteredaccess_diagnosisterminologydim | Columns: DiagnosisTerminologyKey(integer),Value(string),Type(string:'ICD-9-CM', 'SNOMED CT', 'ICD-10-CM'),DiagnosisKey(integer)
Table: filteredaccess_encounterfact | Columns:PrimaryProcedureKey(integer),EndDateKey(integer),PatientDurableKey(integer),PrimaryDiagnosisKey(integer),AdmissionDateKey(integer)
Table: filteredaccess_medicationdim | Columns: MedicationKey(integer),GenericName(string),Name(string),Controlled(integer:1,0)
Table: filteredaccess_medicationeventfact | Columns: DaysSupply,PatientKey(integer),StartDateKey(integer),EndDateKey(integer),StartInstant(date/time),EndInstant(date/time),MedicationOrderKey(integer),EncounterKey(integer),MedicationEventKey(integer),MedicationKey(integer),AgeAtStartOfEventKey(integer),PatientDurableKey(integer)
Table: filteredaccess_patientdim | Columns: BirthDate(date),DurableKey(integer),OmbRace(string:'Black or African American','Two or More Races','White','Some Other Race','Native Hawaiian or Other Pacific Islander','American Indian or Alaska Native','Asian','American Indian and Alaska Native','Native Hawaiian and Other Pacific Islander'),SexAssignedAtBirth(string:'Uncertain','Female','Male','Not recorded on birth certificate','Intersex'),PatientKey(integer)
"""

EXAMPLE = r"""{
  "sql": "SELECT def.PatientDurableKey AS PatientKey, p.SexAssignedAtBirth AS Gender, p.OmbRace AS Race,
       CASE WHEN LENGTH(BirthDate) = 8 AND BirthDate != 'None0101'
            THEN FLOOR(DATEDIFF(CURRENT_DATE(), to_date(BirthDate, 'yyyyMMdd')) / 365) ELSE NULL END AS Age
FROM DiagnosisEventFact def
INNER JOIN DiagnosisTerminologyDim dtd ON def.DiagnosisKey = dtd.Diagnosiskey
INNER JOIN PatientDim p ON def.PatientDurableKey = p.DurableKey
WHERE dtd.Value IN ('K50.90', 'K50.91') -- ICD-10 codes list
  AND dtd.Type = 'ICD-10-CM'
  AND md.Name LIKE '%CYCLOPHOSPHAMIDE%' -- medication name in capitals
  AND p.BirthDate > '19000101'
  AND p.SexAssignedAtBirth IS NOT NULL
  AND p.OmbRace IS NOT NULL",
  "explanation": "..."
}"""

PROMPT = """You are a clinical data query generator.
Based on the following EHR database schema and clinical criteria, generate a SQL query to extract the study cohort and
calculate age, gender, and race distribution.

When referencing drugs, extract and use only their **common names**, and avoid including identifiers, dosages, or formulation details.
Exclude vague or non-specific disease or drug terms such as "rare tumor", "solid tumor", or "investigational agent" - only use well-defined, clinically recognized diseases and specific drug names.
Limit the number of filtering conditions in the WHERE clause to **no more than five**.

--- EHR Schema ---
(Note: the type in parentheses indicates the column's data type. If a colon ':' is present, the values after it represent the set of possible options.)
{schema}

--- Clinical Criteria ---
{criteria}

Return a JSON object with the SQL and a brief explanation. You can use other tables/columns as needed to meet the
inclusion and exclusion criteria. Output format example:
{example}"""


def criteria_text(trial):
    """trial: one row of the trial tables (utils.data.load_phase)."""
    return (f"Disease: {', '.join(trial['disease_list'])} (ICD-10: {', '.join(trial['icd_list'])})\n"
            f"Drug: {', '.join(trial['drug_list']) or 'not specified'}\n"
            f"Eligibility criteria:\n{trial['criteria']}")


def messages(trial, schema=SCHEMA):
    return [{"role": "user", "content": PROMPT.format(schema=schema, criteria=criteria_text(trial), example=EXAMPLE)}]


def parse_sql(text):
    """The "sql" field of the model's JSON answer, or the first SELECT statement when the JSON does not parse."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))["sql"]
        except Exception:
            pass
    m = re.search(r"(SELECT\b.*?)(;|```|$)", text, re.S | re.I)
    return m.group(1).strip() if m else ""
