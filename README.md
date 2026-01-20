# CTPAgent

## Abstract

Clinical trials are essential for drug development but are often hindered by lengthy timelines and high costs. Accurate outcome prediction can support investment decisions and improve trial design, and many existing studies have applied machine learning and deep learning models to clinical trial outcome prediction. However, trial failure is frequently driven by external factors—such as limited eligible patient populations or unexpected drug adverse effects—that are not captured by trial-specific protocol data alone, but instead require additional evidence sources (e.g., population characteristics and biomedical domain knowledge). In this study, we propose CTPAgent, a novel framework for clinical trial outcome prediction that explicitly models multiple factor-specific risks by integrating a multi-agent system with retrieval from external knowledge sources. Specifically, it uses three retrieval agents to evaluate recruitment feasibility, safety, and efficacy through EHR-based cohort identification, Adverse Drug Event (ADE) retrieval, and Mechanism of Action (MOA) evidence extraction, respectively. A reasoning agent then integrates these signals into a trial outcome report. CTPAgent demonstrates strong performance on real-world clinical trials across Phases I–III, achieving high ROC-AUCs for recruitment, safety, efficacy, and overall outcome prediction, and outperforming state-of-the-art (SOTA) methods by 15%, 7.5%, and 3.9% in Phases I, II, and III, respectively. We further provide an interactive web interface that enables trialists to refine retrieved evidence, adjust trial parameters, and inspect explainable outcome reports, supporting more informed trial design and decision-making.

![](pic/architecture.png)

## Requirements
To install the dependencies, you can create a virtual environment with
```
conda create -n CTPAgent python==3.12
conda activate CTPAgent
pip install -r requirements.txt
```

## Files Directory
    CTPAgent
    |
    |--model                                * The python code of model.
    |    |--model_utils
    |    |--agents
    |
    |--utils                                * The python code of utils.
    |
    |--data                                 * Put the downloaded datasets here.
    |    |--ClinicalTrial.Gov                           
    | 
    | 
    |--checkpoint                           * The checkpoints of saved model.

### 1. `algortithm/`
Contains the **algorithm code** for traning a PDSensing model. 

#### Train the Predictor and Critic
`python train_critic.py`

#### Train the Actor
`python train_actor.py`


## Example of user interface. 
<div style="display: flex; justify-content: center;">
  <div style="text-align: center; margin-right: 20px;">
    <img src="pic/ui.jpg" style="width:25%;">
    <img src="pic/ui-review.jpg" style="width:25%;">
  </div>
</div>
