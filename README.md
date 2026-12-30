# CTPAgent


## Requirements

```
conda create -n CTPAgent python==3.8
conda activate CTPAgent
pip install -r requirements.txt
```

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
python train_predictor.py --tag ehr_all --ehr_feature_set all
```

## Example of user interface
<div style="display: flex; justify-content: center;">
  <div style="text-align: center; margin-right: 20px;">
    <img src="pic/ui.jpg" style="width:25%;">
    <img src="pic/ui-review.jpg" style="width:25%;">
  </div>
</div>
