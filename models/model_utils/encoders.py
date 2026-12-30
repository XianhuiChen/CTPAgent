"""Trial encoder: disease (GRAM over ICD-10 codes), drug (MPNN over SMILES), eligibility criteria (frozen
Bio_ClinicalBERT sentence embeddings), plus optional tokens for start year, target accrual, and extra feature blocks."""
import torch
from torch import nn

from config import MOLECULE_CKPT
from models.model_utils.molecule_encode import MPNN, smiles2mpnnfeature
from models.model_utils.module import Highway

D = 50


def ancestors(code):
    """'L03.314' -> ['L03.31', 'L03.3', 'L03']"""
    out, c = [], code
    while len(c) > 3:
        c = c[:-1]
        if c.endswith("."):
            c = c[:-1]
        out.append(c)
    return out


class GRAM(nn.Module):
    """Attention over a code and its ancestors (Choi et al. 2017), mean over a trial's codes."""

    def __init__(self, codes, maxlen=5):
        super().__init__()
        vocab = {"<pad>": 0}
        for c in codes:
            for x in [c] + ancestors(c):
                vocab.setdefault(x, len(vocab))
        self.vocab = vocab
        pad = torch.zeros(len(vocab), maxlen, dtype=torch.long)
        mask = torch.zeros(len(vocab), maxlen)
        for c, i in vocab.items():
            chain = ([i] + [vocab[a] for a in ancestors(c)])[:maxlen] if i else [0]
            pad[i, :len(chain)] = torch.tensor(chain)
            mask[i, :len(chain)] = 1
        self.register_buffer("pad", pad)
        self.register_buffer("mask", mask)
        self.emb = nn.Embedding(len(vocab), D)
        self.att = nn.Linear(2 * D, 1)
        self.maxlen = maxlen

    def forward(self, code_lists):
        dev = self.emb.weight.device
        idx, owner = [], []
        for b, codes in enumerate(code_lists):
            ids = [self.vocab[c] for c in codes if c in self.vocab] or [0]
            idx += ids
            owner += [b] * len(ids)
        idx = torch.tensor(idx, device=dev)
        owner = torch.tensor(owner, device=dev)
        anc = self.emb(self.pad[idx])                                   # n, 5, D
        cur = self.emb(idx).unsqueeze(1).expand(-1, self.maxlen, -1)    # n, 5, D
        w = torch.exp(self.att(torch.cat([anc, cur], 2)).squeeze(-1)) * self.mask[idx]
        w = w / w.sum(1, keepdim=True)
        code_emb = (anc * w.unsqueeze(-1)).sum(1)                       # n, D
        out = torch.zeros(len(code_lists), D, device=dev).index_add_(0, owner, code_emb)
        cnt = torch.zeros(len(code_lists), device=dev).index_add_(0, owner, torch.ones_like(owner, dtype=torch.float))
        return out / cnt.unsqueeze(1)


class Molecule(nn.Module):
    """MPNN (Gilmer et al. 2017) initialised from HINT's ADMET-pretrained encoder; mean over a trial's drugs."""

    def __init__(self, device):
        super().__init__()
        self.mpnn = MPNN(mpnn_hidden_size=D, mpnn_depth=3, device=device)
        sd = torch.load(MOLECULE_CKPT, map_location="cpu")
        self.mpnn.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("molecule_encoder.")})
        self.cache = {}
        self.device = device

    def feat(self, s):
        if s not in self.cache:
            try:
                f = smiles2mpnnfeature(s)[:4]
            except Exception:
                f = None
            self.cache[s] = f
        return self.cache[s]

    def forward(self, smiles_lists):
        out = []
        for smiles in smiles_lists:
            embs = []
            for s in smiles:
                f = self.feat(s)
                if f is not None and f[0].shape[0] > 0:
                    embs.append(self.mpnn.single_feature_forward(*f))
            out.append(torch.cat(embs, 0).mean(0, keepdim=True) if embs else torch.zeros(1, D, device=self.device))
        return torch.cat(out, 0)


class TrialEncoder(nn.Module):
    """h = mean(Highway([drug, year, accrual, inclusion, exclusion, disease, extra blocks])); parts can be switched off.

    extra_dims: {block name: input size} for design-stage feature blocks (phase, design, precedents).
    """

    def __init__(self, codes, device, use_drug=True, use_year=True, use_ta=True, extra_dims=None):
        super().__init__()
        self.use_drug, self.use_year, self.use_ta = use_drug, use_year, use_ta
        self.mol = Molecule(device) if use_drug else None
        self.gram = GRAM(codes)
        self.crit = nn.Sequential(nn.Linear(768, D), nn.ReLU())
        self.year = nn.Linear(1, D) if use_year else None
        self.ta = nn.Linear(1, D) if use_ta else None
        self.proj = Highway(D, 2)
        if extra_dims:
            self.extra = nn.ModuleDict({k: nn.Sequential(nn.Linear(d, D), nn.ReLU(), nn.Linear(D, D)) for k, d in extra_dims.items()})
        else:
            self.extra = None

    def forward(self, b):
        toks = []
        if self.use_drug:
            toks.append(self.mol(b["smiles"]))
        if self.use_year:
            toks.append(self.year(b["year"].unsqueeze(1)))
        if self.use_ta:
            toks.append(self.ta(b["ta"].unsqueeze(1)))
        c = self.crit(b["crit"])                 # B, 2, D
        toks += [c[:, 0], c[:, 1], self.gram(b["icd"])]
        if self.extra is not None:
            toks += [m(b[k]) for k, m in self.extra.items()]
        return self.proj(torch.stack(toks, 1)).mean(1)


class ResNet(nn.Module):
    """1-d convolutions over the embedding axis, inputs stacked as channels."""

    def __init__(self, num_filters=64, kernel_size=3, dropout_prob=0.2, num_channels=2, num_cov=2):
        super().__init__()
        self.mapping = nn.Conv1d(num_channels, num_filters, kernel_size=kernel_size, padding=1)
        self.conv_layers_x1 = nn.Sequential(nn.Conv1d(num_filters, num_filters, kernel_size=kernel_size, padding=1),
                                            nn.MaxPool1d(kernel_size=2, stride=2), nn.ReLU(inplace=True))
        self.conv_layers_x2 = nn.Sequential(nn.Conv1d(num_filters, num_filters, kernel_size=kernel_size, padding=1),
                                            nn.MaxPool1d(kernel_size=2, stride=2), nn.ReLU(inplace=True), nn.Dropout(p=dropout_prob))
        self.maxpooling = nn.MaxPool1d(kernel_size=2, stride=2)
        self.adaptivepooling = nn.AdaptiveMaxPool1d(1)
        self.num_cov = num_cov

    def forward(self, x):
        x = self.mapping(x)
        for _ in range(self.num_cov):
            f = self.conv_layers_x1(x)
            x = self.maxpooling(x)
            f = f + x
        x = f
        for _ in range(self.num_cov):
            f = self.conv_layers_x2(x)
            x = self.maxpooling(x)
            f = f + x
        return self.adaptivepooling(f).squeeze(-1)
