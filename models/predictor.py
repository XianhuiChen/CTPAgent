"""CTPAgent predictors.

AccrualPredictor  trial accrual prediction from the Cohort Retrieval Agent: diseases, criteria, target accrual, and
                  EHR cohort features when they are given (data/phase_<P>_ehr_only.csv). Target accrual enters
                  CTPAgent only here.
TextPredictor     drug safety (kind="ade") or efficacy (kind="moa") prediction from the ADE / MOA Retrieval Agent text
                  (frozen Bio_ClinicalBERT embedding) and the trial embedding.
CTPPredictor      overall outcome: [trial embedding, e_a, e_s, e_f] -> ResNet -> self-attention -> MLP. `factors` holds
                  the factor predictors of the agents that are switched on (any subset of a, s, f); they are initialised
                  from stage 1 and fine-tuned jointly.
"""
import torch
from torch import nn

from models.model_utils.encoders import D, ResNet, TrialEncoder


class AccrualPredictor(nn.Module):
    """e_a = FC([trial embedding, FC(target accrual), FC(EHR cohort features)]); y_a = sigmoid(W e_a)."""

    def __init__(self, codes, device, ehr_dim=0):
        super().__init__()
        self.trial = TrialEncoder(codes, device, use_drug=False, use_year=False, use_ta=False)
        self.ehr = nn.Linear(ehr_dim, D) if ehr_dim else None
        self.ta = nn.Linear(1, D)
        self.fc = nn.Sequential(nn.Linear((3 if ehr_dim else 2) * D, D), nn.ReLU())
        self.cls = nn.Linear(D, 1)

    def forward(self, b):
        parts = [self.trial(b), self.ta(b["ta"].unsqueeze(1))]
        if self.ehr is not None:
            parts.append(self.ehr(b["ehr"]))
        e = self.fc(torch.cat(parts, 1))
        return e, torch.sigmoid(self.cls(e)).squeeze(-1)


class TextPredictor(nn.Module):
    """e = ResNet([trial embedding, W text]); y = sigmoid(MLP(e)). kind = "ade" (safety) or "moa" (efficacy)."""

    def __init__(self, codes, device, kind):
        super().__init__()
        self.kind = kind
        self.trial = TrialEncoder(codes, device, use_drug=True, use_year=False, use_ta=False)
        self.text = nn.Linear(768, D, bias=False)
        self.resnet = ResNet(num_filters=D, num_channels=2)
        self.fc = nn.Sequential(nn.Linear(D, D), nn.ReLU())
        self.cls = nn.Linear(D, 1)

    def forward(self, b):
        x = torch.stack([self.trial(b), self.text(b[self.kind])], 1)
        e = self.fc(self.resnet(x))
        return e, torch.sigmoid(self.cls(e)).squeeze(-1)


class CTPPredictor(nn.Module):
    def __init__(self, codes, device, factors, extra_dims=None, hidden=64):
        super().__init__()
        self.trial = TrialEncoder(codes, device, use_ta=False, extra_dims=extra_dims)
        self.factors = nn.ModuleDict(factors)
        self.resnet = ResNet(num_filters=hidden, num_channels=1 + len(factors))
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4, batch_first=True)
        self.cls = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b):
        embs, scores = [self.trial(b)], {}
        for k, m in self.factors.items():
            e, s = m(b)
            embs.append(e)
            scores[k] = s
        x = self.resnet(torch.stack(embs, 1)).unsqueeze(1)
        x, _ = self.attn(x, x, x)
        return torch.sigmoid(self.cls(x.squeeze(1))).squeeze(-1), scores


def make_factor(kind, codes, device, ehr_dim=0):
    """Factor predictor of agent a (cohort / accrual), s (ADE / safety), or f (MOA / efficacy)."""
    if kind == "a":
        return AccrualPredictor(codes, device, ehr_dim).to(device)
    return TextPredictor(codes, device, "ade" if kind == "s" else "moa").to(device)
