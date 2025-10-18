# CTPAgent

## Abstract

Clinical trials are essential for drug development but are often hindered by challenges such as lengthy timelines, high costs, and frequent failures due to factors like insufficient participant recruitment or unmet efficacy outcomes. Accurate clinical trial outcome prediction can enhance investment decisions and improve trial success rates. Current prediction methods, however, rely solely on trial-specific data and fail to anticipate terminations beyond safety and efficacy concerns (e.g. limited eligible patient populations that make participant recruitment infeasible).
To address these limitations, we propose CTPAgent, the first framework for clinical trial outcome prediction that combines a multi-agent system with the capability to retrieve real-world data from electronic health records (EHRs) and external knowledge sources (e.g. DrugBank). Specifically, CTPAgent utilizes three specialized retrieval agents to evaluate critical factors influencing trial outcomes: (1) the Cohort Retrieval Agent, which interprets complex study cohort definitions from trial protocols, generates SQL queries to identify eligible participants in EHR, and assesses recruitment feasibility; (2) the Adverse Drug Event (ADE) Retrieval Agent, which searches for reported ADEs to evaluate drug safety; and (3) the Mechanism of Action (MOA) Retrieval Agent, which retrieves pharmacological evidence to assess treatment efficacy. Additionally, a Reasoning Agent synthesizes prediction scores into comprehensive outcome reports to support decision-making. Experiments on real-world clinical trials demonstrate that for Phases I, II, and III, CTPAgent achieves ROC-AUC scores of 0.913, 0.951, and 0.952 for predicting recruitment success; 0.597, 0.628, and 0.593 for identifying drug safety concerns; and 0.656, 0.553, and 0.698 for forecasting low efficacy. For overall clinical trial outcome prediction, CTPAgent attains ROC-AUC scores of 0.811, 0.722, and 0.701, outperforming state-of-the-art methods by 0.151 and 0.075 for the first two phases, and achieving comparable performance in the third phase.
Moreover, we developed an interactive web interface that allows clinical trialists to refine external knowledge retrieved by the system, dynamically adjust trial parameters, and view explainable outcome reports. This interactive platform empowers researchers to optimize trial design and decision-making, paving the way for more effective and efficient clinical trials.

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


## Email
If you have any questions, please email to: [chen.11773@osu.edu](mailto:chen.11773@osu.edu)
