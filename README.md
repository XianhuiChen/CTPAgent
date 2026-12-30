# CTPAgent

## Abstract

**Background:** Clinical trials may end early because of poor recruitment, safety concerns, or lack of efficacy. Trial protocols alone provide limited information about the availability of eligible participants and prior evidence on the study drug.

**Objective:** We aimed to determine whether combining trial protocols with electronic health records and pharmacological evidence could improve prediction of clinical trial outcomes across phases I, II, and III.

**Methods:** We developed CTPAgent, a multiagent framework that retrieves information on eligible participants, adverse drug events, and drug mechanisms of action. An outcome predictor combines these signals, and a reasoning agent generates a report. We evaluated the framework on 26,732 drug trials from ClinicalTrials.gov in the TrialPanorama database. We compared models by phase and summarized performance over 100 bootstrap samples of the test set.

**Results:** For phases I, II, and III, respectively, the areas under the receiver operating characteristic curve were 0.881, 0.904, and 0.906 for recruitment, 0.620, 0.536, and 0.472 for safety, and 0.648, 0.625, and 0.666 for efficacy. For overall trial outcomes, the corresponding values were 0.832, 0.837, and 0.836. CTPAgent achieved higher discrimination than the comparison models in all three phases; the best comparison model achieved 0.665, 0.654, and 0.706. Most of the gain came from the cohort retrieval agent.

**Conclusions:** CTPAgent predicted recruitment more accurately than safety or efficacy. The cohort retrieval agent accounted for most of the improvement in overall discrimination, and the safety and efficacy agents added smaller gains in phases II and III. Prospective evaluation is needed to determine whether the reports improve trial planning.

## Requirements

```
conda create -n CTPAgent python==3.8
conda activate CTPAgent
pip install -r requirements.txt
```

The LLM agents (`generate_agent_texts.py`, `generate_cohort_sql.py`, `generate_report.py report`) use a second
environment with a recent transformers release (see `requirements.txt`).

- Molecule encoder: copy HINT's ADMET-pretrained MPNN (`admet_model_state_dict.ckpt`, from
  https://github.com/futianfan/clinical-trial-outcome-prediction) to `pretrained_model/molecule_encoder/`.
- Models: set `CTP_LLM` (Qwen3.5-9B) and `CTP_BERT` (Bio_ClinicalBERT) to local copies or Hugging Face ids.
- Paths: data are read from `data/` (`CTP_DATA`), outputs go to `out/` (`CTP_OUT`). See `config.py`.

## Files Directory

    CTPAgent
    |
    |--models                               * The python code of the model.
    |    |--agents                          * Cohort retrieval, ADE, MOA, and reasoning agents; local LLM
    |    |--model_utils                     * Trial encoder (GRAM, MPNN, criteria, feature tokens), ResNet
    |    |--predictor.py                    * Accrual, safety/efficacy, and outcome predictors
    |
    |--utils                                * Data loading, factor labels, EHR features, metrics.
    |
    |--data                                 * Put the trial tables and the optional EHR files here (data/README.md).
    |
    |--pretrained_model                     * HINT's pretrained molecule encoder.
    |
    |--pic                                  * Screenshots of the web interface.

## Usage

```
python preprocess.py                        # termination reasons, split counts, ADE/MOA prompts
python generate_agent_texts.py ade          # ADE Retrieval Agent texts (LLM, GPU)
python generate_agent_texts.py moa          # MOA Retrieval Agent texts (LLM, GPU)
python embed.py criteria                    # Bio_ClinicalBERT embeddings of eligibility criteria (GPU)
python embed.py text                        # Bio_ClinicalBERT embeddings of the agent texts (GPU)
python build_precedents.py                  # outcomes of earlier trials with the same drug / ICD category / sponsor
python train_predictor.py --tag main        # factor predictors, then the outcome predictor (GPU)
python generate_report.py score  --tag main --nctids NCT02146833
python generate_report.py report --tag main # Reasoning Agent report (LLM, GPU)
```

`train_predictor.py` first trains the three factor predictors (accrual, safety, efficacy), then trains the outcome
predictor for every subset of the agents, starting from the factor predictors. Results are written to
`out/runs/<tag>/` (`metrics.json`, test predictions, and model weights). Smoke test:
`python train_predictor.py --tag smoke --epochs 1 --max_rows 120 --only_full`.

## EHR input

The Cohort Retrieval Agent writes one SQL query per trial (`python generate_cohort_sql.py` ->
`out/cohort_sql.jsonl`). Run the queries inside your EHR environment, aggregate each cohort, and save the
per-trial aggregates as `data/phase_{I,II,III}_ehr_only.csv` (columns in `data/README.md`). `train_predictor.py`
reads these files automatically:

```
python train_predictor.py --tag ehr_compact                          # default feature set: compact
python train_predictor.py --tag ehr_all --ehr_feature_set all
python train_predictor.py --tag no_ehr  --ehr_feature_set none       # target accrual only
```

Without the files, the accrual predictor uses the trial's diseases, eligibility criteria, and target accrual. When EHR
features are used, the Reasoning Agent also receives the trial's cohort summary.

## Evaluation

Test trials are those that started on or after January 1, 2014; trials completed before that date are split 9:1
into training and validation sets. F1, PR-AUC (average precision), and ROC-AUC are reported as mean ± SD over 100
bootstrap resamples of the test set; the F1 threshold is chosen on the validation set (`utils/evaluation.py`).
For the factor tasks, positives are successful trials and negatives are trials terminated for enrollment issues,
safety issues, or lack of efficacy, so the positive class is large; report its prevalence alongside F1 and PR-AUC.

## Example of user interface

<div style="display: flex; justify-content: center;">
  <div style="text-align: center; margin-right: 20px;">
    <img src="pic/ui.jpg" style="width:25%;">
    <img src="pic/ui-review.jpg" style="width:25%;">
  </div>
</div>
