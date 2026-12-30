"""Paths and model locations. Every value can be overridden with an environment variable."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# Trial tables and the optional EHR files (see data/README.md)
DATA_DIR = os.environ.get("CTP_DATA", os.path.join(ROOT, "data"))
# Cached embeddings, agent texts, runs, and tables
OUT_DIR = os.environ.get("CTP_OUT", os.path.join(ROOT, "out"))

# LLM behind the ADE, MOA, and Reasoning agents (local Hugging Face path or hub id)
LLM_PATH = os.environ.get("CTP_LLM", "Qwen/Qwen3.5-9B")
# Frozen text encoder for criteria and agent texts
BERT_PATH = os.environ.get("CTP_BERT", "emilyalsentzer/Bio_ClinicalBERT")
# ADMET-pretrained MPNN from HINT (copy save_model/... from the HINT repository, see README)
MOLECULE_CKPT = os.environ.get("CTP_MOLECULE_CKPT", os.path.join(ROOT, "pretrained_model", "molecule_encoder",
                                                                  "admet_model_state_dict.ckpt"))
