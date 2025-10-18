# agents/cohort_agent.py
from typing import Dict, Any, Optional, List
from models.LLMAgent import LLMAgentBase

class CohortRetrievalAgent(LLMAgentBase):
    """Generate SQL for cohort selection and demographics, with multithreaded batch support."""

    def _build_prompt(self, query: str) -> str:
        schema = """
        Table: filteredaccess_diagnosisdim | Columns: DiagnosisKey(integer),Name(string)
        Table: filteredaccess_diagnosiseventfact | Columns: DiagnosisEventKey(integer), DiagnosisKey(integer),StartDate(integer),EncounterKey(integer),EndDateKey(integer),PatientDurableKey(integer)
        Table: filteredaccess_diagnosisterminologydim | Columns: DiagnosisTerminologyKey(integer),Value(string),Type(string:'ICD-9-CM', 'SNOMED CT', 'ICD-10-CM'),DiagnosisKey(integer)
        Table: filteredaccess_encounterfact | Columns:PrimaryProcedureKey(integer),EndDateKey(integer),PatientDurableKey(integer),PrimaryDiagnosisKey(integer),AdmissionDateKey(integer)
        Table: filteredaccess_medicationdim | Columns: MedicationKey(integer),GenericName(string),Name(string),Controlled(integer:1,0)
        Table: filteredaccess_medicationeventfact | Columns: DaysSupply,PatientKey(integer),StartDateKey(integer),EndDateKey(integer),StartInstant(date/time),EndInstant(date/time),MedicationOrderKey(integer),EncounterKey(integer),MedicationEventKey(integer),MedicationKey(integer),AgeAtStartOfEventKey(integer),PatientDurableKey(integer)
        Table: filteredaccess_patientdim | Columns: BirthDate(date),DurableKey(integer),OmbRace(string:'Black or African American','Two or More Races','White','Some Other Race','Native Hawaiian or Other Pacific Islander','American Indian or Alaska Native','Asian','American Indian and Alaska Native','Native Hawaiian and Other Pacific Islander'),SexAssignedAtBirth(string:'Uncertain','Female','Male','Not recorded on birth certificate','Intersex'),PatientKey(integer)
        """

        return f"""
        You are a clinical data query generator.
        Based on the following EHR database schema and clinical criteria,
        generate a SQL query to extract the study cohort and calculate age, gender, and race distribution.

        When referencing drugs, extract and use only their **common names**, and avoid including identifiers, dosages, or formulation details.
        Exclude vague or non-specific disease or drug terms such as "rare tumor", "solid tumor", or "investigational agent" — only use well-defined, clinically recognized diseases and specific drug names.
        Limit the number of filtering conditions in the WHERE clause to **no more than five**.

        --- EHR Schema ---
        (Note: the type in parentheses indicates the column's data type. If a colon ':' is present, the values after it represent the set of possible options.)
        {schema}

        --- Clinical Criteria ---
        {query}

        Please return the SQL and a brief explanation.
        Output Format Example, you can use more other tables/columns as needed to meet the inclusion and exclusion criteria:
        {{
          "sql": "    SELECT 
        def.PatientDurableKey AS PatientKey,
        p.SexAssignedAtBirth AS Gender,
        p.OmbRace AS Race,
        CASE 
            WHEN LENGTH(BirthDate) = 8 AND BirthDate != 'None0101'
                THEN FLOOR(DATEDIFF(CURRENT_DATE(), to_date(BirthDate, 'yyyyMMdd')) / 365) 
            ELSE NULL 
        END AS Age
    FROM 
        DiagnosisEventFact def
    INNER JOIN 
        DiagnosisTerminologyDim dtd 
        ON def.DiagnosisKey = dtd.Diagnosiskey
    INNER JOIN 
        PatientDim p
        ON def.PatientDurableKey = p.DurableKey
    WHERE 
        dtd.Value IN ('K50.90', 'K50.91') -- ICD-10 codes List
        AND dtd.Type = 'ICD-10-CM'
        AND md.Name LIKE '\%CYCLOPHOSPHAMIDE\%' -- Medication name with all caps
        AND p.BirthDate > '19000101'
        AND p.SexAssignedAtBirth IS NOT NULL
        AND p.OmbRace IS NOT NULL"}}
        """

    def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        prompt = self._build_prompt(query)
        result = self._ask_llm(prompt)
        return {"sql_and_explanation": result}

    def run_batch(self, queries: List[str], context: Optional[Dict[str, Any]] = None, max_workers: int = 20) -> List[Dict[str, Any]]:
        """
        Multithreaded batch cohort SQL generation.
        """
        prompts = [self._build_prompt(q) for q in queries]
        results = super().run_batch(prompts, max_concurrent=max_workers, show_progress=False)
        return [{"sql_and_explanation": r} for r in results]
