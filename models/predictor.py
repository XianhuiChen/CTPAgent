from torch import nn
import torch
import torch.nn.init as nn_init
import os
import math
import wget
import pdb
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.model_utils.molecule_encode import MPNN, ADMET
from models.model_utils.icdcode_encode import GRAM
from models.model_utils.module import Highway
from models.agents.ADEAgent import ADERetrievalAgent
from models.agents.MOARetrievalAgent import MOARetrievalAgent
from models.agents.ReasoningAgent import OutcomeExplanationAgent
from utils.bert import BERT

import warnings
warnings.filterwarnings("ignore", category=UserWarning)



# __all__ = ['SPOT']

class constants:
    YEAR_RANGE = [1950, 2050]
    ICDCODE_ANCESTOR_FILENAME = './demo_data/icdcode_data/icdcode2ancestor_dict.pkl'
    ICDCODE_LIST_FILENAME = './demo_data/icdcode_data/raw_data.csv'
    RAW_DATA_FILENAME = './demo_data/icdcode_data/raw_data.csv'
    INC_EMB_FILENAME = './demo_data/criteria_data/nct2inc_embedding.pkl'
    EXC_EMB_FILENAME = './demo_data/criteria_data/nct2exc_embedding.pkl'
    WEIGHT_NAME = 'pytorch_model.bin'
    CONFIG_NAME = 'config.json'
    TOPIC_DISCOVER_NAME = 'topic_discover.pkl'
    MODEL_OBJECT_NAME = 'spot_model.pkl'
    SEQDATA_NAME = 'seqtrial_data.pkl'
    TRAINING_PARAMETERS = ['batch_size','learning_rate','epochs','weight_decay','warmup_ratio','evaluation_steps','seed']
    # used for downloading pretrained embeddings / preprocessed data
    BENCHMARK_DATA_URL = 'https://storage.googleapis.com/pytrial/HINT-benchmark-data/hint_benchmark_dataset_w_date.zip'
    ICDCODE_ANCESTOR_URL = 'https://storage.googleapis.com/pytrial/HINT-benchmark-data/icdcode2ancestor_dict.pkl'
    INC_EMB_URL = 'https://storage.googleapis.com/pytrial/HINT-benchmark-data/nct2inc_embedding.pkl'
    EXC_EMB_URL = 'https://storage.googleapis.com/pytrial/HINT-benchmark-data/nct2exc_embedding.pkl'
    ADMET_MODEL_URL = 'https://storage.googleapis.com/pytrial/HINT-benchmark-data/admet_model_state_dict.ckpt'

    
class ResNet(nn.Module):
    def __init__(self, num_filters=64, kernel_size=3, dropout_prob=0.2, num_channels=6, num_cov = 2):
        super(ResNet, self).__init__()
        self.mapping = nn.Conv1d(num_channels, num_filters, kernel_size=kernel_size, padding=1)
        self.conv_layers_x1 = nn.Sequential(
            nn.Conv1d(num_filters, num_filters, kernel_size=kernel_size, padding=1),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )
        self.conv_layers_x2 = nn.Sequential(
            nn.Conv1d(num_filters, num_filters, kernel_size=kernel_size, padding=1),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_prob),
        )
        self.maxpooling = nn.MaxPool1d(kernel_size=2, stride=2)
        self.adaptivepooling = nn.AdaptiveMaxPool1d(1)
        self.num_cov = num_cov
    def forward(self, x):
        x = self.mapping(x)

        
        for i in range(self.num_cov):
            f = self.conv_layers_x1(x)
            x = self.maxpooling(x)
            f = f + x
        x = f
        for i in range(self.num_cov):
            f = self.conv_layers_x2(x)
            x = self.maxpooling(x)
            f = f + x
        x = self.adaptivepooling(f)
        return x


class MoleculeEncoder(nn.Module):
    '''
    Load pretrained MPNN and ADMET models.
    '''
    def __init__(self, input_dir=None, device='cuda'):
        super(MoleculeEncoder, self).__init__()
        if input_dir is None:
            input_dir = './pretrained_model/molecule_encoder'
        if not os.path.exists(input_dir):
            os.makedirs(input_dir)
            # download pretrained model if not exist from the url ADMET_MODEL_URL
            self._download_pretrained(input_dir)
        
        # load pretrained admet model and mpnn model
        state_dict = torch.load(os.path.join(input_dir, 'admet_model_state_dict.ckpt'))
        self.mpnn = MPNN(mpnn_hidden_size=50, mpnn_depth=3, device=device)
        self.admet = ADMET(molecule_encoder=self.mpnn,
            highway_num=2,
            device=device,
            epoch=None,
            lr=None,
            weight_decay=None,
            save_name=None,
            )
        self.admet.load_state_dict(state_dict)

        # freeze admet model
        # for param in self.admet.parameters():
        #     param.requires_grad = False
             
        self.pk_fc = nn.Linear(50 * 5, 50)
        self.pk_highway = Highway(50, 2)
    
    def forward(self, smiles):
        # get molecule features
        res = self.mpnn.forward_smiles_lst(smiles) # (n_molecule, 50)
        # if w/o admet, return mpnn features
        return res

    def _download_pretrained(self, input_dir):
        wget.download(constants.ADMET_MODEL_URL, input_dir)

class DiseaseEncoder(nn.Module):
    def __init__(self, device) -> None:
        super().__init__()
        self.gram = GRAM(
            embedding_dim=50, 
            icdcode2ancestor=None, 
            device=device,
        )
        self.device = device
    
    def forward(self, icdcode):
        # in one sample, icdcode is a list of list of icdcode belonging to the same trial
        res = self.gram.forward_code_lst2(icdcode)
        return res

class ProtocolEncoder(nn.Module):
    def __init__(self, output_dim=50) -> None:
        super().__init__()
        self.nct2incemb = nn.ParameterDict({})
        self.nct2excemb = nn.ParameterDict({})
        self.fc = nn.Linear(768, output_dim)
        self.activation = nn.ReLU()

    def forward(self, nctid):
        '''
        Get the pre-encoded protocol embeddings.
        '''
        device = self.fc.weight.device
        # say if nctid in the dict, return the embedding
        # else return an all zero embedding
        if nctid in self.nct2incemb:
            inc_emb = self.nct2incemb[nctid][None].to(device)
        else:
            inc_emb = torch.zeros(1, 768).to(device)

        if nctid in self.nct2excemb:
            exc_emb = self.nct2excemb[nctid][None].to(device)
        else:
            exc_emb = torch.zeros(1, 768).to(device)

        emb = torch.cat([inc_emb, exc_emb], dim=0) # [2, 768]
        emb = self.fc(emb)
        emb = self.activation(emb) # [2, 50]
        return emb
    
    def update_criteria_emb(self, inc_emb_dict=None, exc_emb_dict=None):
        '''
        Update the nct2incemb and nct2excemb dict.
        '''
        if inc_emb_dict is not None:
            self.nct2incemb.update(inc_emb_dict)
            self._disable_grad(self.nct2incemb)
                
        if exc_emb_dict is not None:
            self.nct2excemb.update(exc_emb_dict)
            self._disable_grad(self.nct2excemb)

    def _disable_grad(self, nct2incemb):
        for k,v in nct2incemb.items():
            nct2incemb[k] = v.requires_grad_(False)
        return nct2incemb

class YearEncoder(nn.Module):
    def __init__(self, input_dim, output_dim=50):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        nn_init.uniform_(self.fc.weight, a=-1/math.sqrt(output_dim),b=1/math.sqrt(output_dim))

        # assign each year an embedding, drawback is that some years are not available in the training data
        self.embed = nn.Embedding(150, output_dim)
        nn_init.uniform_(self.embed.weight, a=-1/math.sqrt(output_dim),b=1/math.sqrt(output_dim))
    def forward(self, x):
        '''
        Currently only encode year.
        Args:
            x: int
        '''
        # assign each year an embedding, drawback is that some years are not available in the training data
        # x = torch.tensor(x-1900).long().to(self.embed.weight.device)
        # x = self.embed(x)[None]

        # x maps to [0, 1], assume x is in [1950, 2050]
        start, end = constants.YEAR_RANGE
        x = torch.tensor((x - start)/(end-start), device=self.fc.weight.device).unsqueeze(0)
        x = self.fc(x)[None]
        return x

class FeatureEncoder(nn.Module):
    def __init__(self, input_dim, output_dim=50):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        nn_init.uniform_(self.fc.weight, a=-1/math.sqrt(output_dim),b=1/math.sqrt(output_dim))

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.fc(x)
        return x


class EHREncoder(nn.Module):
    def __init__(self, output_dim):
        super(EHREncoder, self).__init__()
        self.mlp = nn.Linear(1, output_dim)
        nn_init.uniform_(self.mlp.weight, a=-1/math.sqrt(output_dim),b=1/math.sqrt(output_dim))   
    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.mlp(x)
        return x
class ClinicalTrial(nn.Module):
    def __init__(self, output_dim=50, n_trial_projector=2, 
                 checkpoint='./pretrained_model', device='cuda'):
        super(ClinicalTrial, self).__init__()
        self.molecule_encoder = MoleculeEncoder(input_dir=os.path.join(checkpoint, 'molecule_encoder'),
                                                    device=device)
        self.disease_encoder = DiseaseEncoder(device=device)
        self.protocol_encoder = ProtocolEncoder()
        self.time_encoder = YearEncoder(1, output_dim)
        self.accrual_encoder = FeatureEncoder(1, output_dim)

        self.trial_projector = Highway(50, n_trial_projector)
    def init_criteria_embedding(
        self, 
        input_data,
        criteria_column="criteria"
        ):
        assert criteria_column in input_data.df.columns, f"{criteria_column} is not in the input data."
        _ = input_data.get_ec_sentence_embedding(criteria_column)

        nct2emb = input_data.get_nct_to_ec_emb()
        self.protocol_encoder.update_criteria_emb(
            inc_emb_dict=nct2emb['nct2incemb'],
            exc_emb_dict=nct2emb['nct2excemb'],
            )
    def fit(self, train_data, valid_data=None, criteria_column='criteria'):
        self.init_criteria_embedding(train_data, criteria_column)
        if valid_data is not None:
            # will add the criteria embedding for the validation data
            self.init_criteria_embedding(valid_data, criteria_column)
    def forward(self, x_nctid, x_icdcode, x_drug=None, x_accrual=None, x_year=None):
        features = []
        if x_drug is not None:
            mol_emb = self.molecule_encoder(x_drug) 
            if torch.isnan(mol_emb).any():
                pdb.set_trace()
            else:
                features.append(mol_emb)
        if x_year is not None:
            year_emb = self.time_encoder(x_year) 
            if torch.isnan(year_emb).any():
                pdb.set_trace()
            else:
                features.append(year_emb)
        if x_accrual is not None:
            accrual_emb = self.accrual_encoder(x_accrual).unsqueeze(0) 
            if torch.isnan(accrual_emb).any():
                pdb.set_trace()
            else:
                features.append(accrual_emb)

        protocol_emb = self.protocol_encoder(x_nctid)
        if torch.isnan(protocol_emb).any():
            pdb.set_trace()
        features.append(protocol_emb)
        disease_emb = self.disease_encoder(x_icdcode) # [1, 50]
        if torch.isnan(disease_emb).any():
            pdb.set_trace()
        features.append(disease_emb)
        trial_emb = torch.cat(features, dim=0) 
        trial_emb = torch.unsqueeze(trial_emb, dim=0)
        trial_emb = self.trial_projector(trial_emb)
        return trial_emb.mean(dim=1) 

class AccrualPredictor(nn.Module):
    def __init__(self, output_dim, n_trial_projector=2, 
                 checkpoint='./pretrained_model', device='cuda', alpha = 0.5, 
                 criteria_column='criteria'):
        super(AccrualPredictor, self).__init__()
        self.device = device
        self.ehr_encoder = EHREncoder(output_dim)
        self.accrual_encoder = FeatureEncoder(1, output_dim)
        self.trial_encoder = ClinicalTrial(output_dim, n_trial_projector, device=device, checkpoint=checkpoint)
        self.resnet = ResNet(num_filters=output_dim, num_channels=2)
        self.fc = nn.Sequential(
            nn.Linear(output_dim * 3, output_dim),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 1),
            nn.Sigmoid()
        )

    def prepare_input(self, x_nctid, x_icd):
        trial_embeddings = []
        for nctid, icd in zip(x_nctid, x_icd):
            embed_trial = self.trial_encoder(nctid, icd)
            trial_embeddings.append(embed_trial)
        return torch.cat(trial_embeddings, dim=0)
    
    def fit(self, train_data, valid_data=None):
        self.trial_encoder.fit(train_data, valid_data, self.config['criteria_column'])
    def forward(self,x_nctid, x_ehr, x_icd, x_target_accrual, get_embeddings = False): 
        trial_embeddings = self.prepare_input(x_nctid, x_icd)
        ehr_embeddings = self.ehr_encoder(x_ehr)
        accrual_embeddings = self.accrual_encoder(x_target_accrual)
        x = torch.cat([trial_embeddings, ehr_embeddings, accrual_embeddings], dim=1)
        x = self.fc(x)
        score = self.classifier(x)
        if get_embeddings:
            return x, score
        return score

class SafetyPredictor(nn.Module):
    def __init__(self, output_dim, hidden_dim = 64, n_trial_projector=2, 
                 checkpoint='./pretrained_model', device='cuda', 
                 criteria_column='criteria'):
        super(SafetyPredictor, self).__init__()
        self.device = device
        self.trial_encoder = ClinicalTrial(output_dim, n_trial_projector, device=device, checkpoint=checkpoint)

        self.fc1 = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.ReLU()
        )
        self.fc2 = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU()
        )
        self.classifier1 = nn.Sequential(
            nn.Linear(output_dim, 1),
            nn.Sigmoid()
        )
        self.classifier2 = nn.Sequential(
            nn.Linear(output_dim, 1),
            nn.Sigmoid()
        )
        self.ADEAgent = ADERetrievalAgent()
        self.bert = BERT(device='cuda', proj_dim=50) 
        self.resnet = ResNet(num_filters=50, num_channels=2)
        self.retrieval_text = {}

    def prepare_input(self, x_nctid, x_icd, x_drug):
        trial_embeddings = []

        for nctid, icd, drug  in zip(x_nctid, x_icd, x_drug):
            embed_trial = self.trial_encoder(nctid, icd, drug)     
            trial_embeddings.append(embed_trial)
        return torch.cat(trial_embeddings, dim=0)
    
    def fit(self, train_data, valid_data=None):
        self.trial_encoder.fit(train_data, valid_data, self.config['criteria_column'])

    def forward(self, x_nctid, drug, icd, get_embeddings = False):
        x_icd, disease_name = icd[0], icd[1]
        x_drug, drug_name = drug[0], drug[1]
        trial_embeddings = self.prepare_input(x_nctid, x_icd, x_drug)

        queries = [(d, c) for d, c in zip(drug_name, disease_name)]
        safety_embeddings = [None] * len(queries)
        safety_texts = [None] * len(queries)

        to_query_llm = []  
        idx_map = {} 

        for i, (d, c) in enumerate(queries):
            key = (d, c)
            if key not in self.retrieval_text:
                idx_map[len(to_query_llm)] = i
                to_query_llm.append(key)
        if to_query_llm:
            contexts = [{"drug": d, "disease": c} for d, c in to_query_llm]
            results = self.ADEAgent.run_batch(contexts)
            batch_texts = [r['safety_summary'] for r in results]
            for j, key in enumerate(to_query_llm):
                self.retrieval_text[key] = batch_texts[j]
        
        for i, (d, c) in enumerate(queries):
            key = (d, c)
            text = self.retrieval_text[key]  # 一定存在
            safety_embeddings[i] = self.bert.encode([text])[0]
            safety_texts[i] = text

        if any(se is None for se in safety_embeddings):
            raise ValueError("Some safety embeddings are None — caching or mapping failed.")
        safety_embeddings = torch.stack(safety_embeddings).to(self.device)
        x = torch.cat([trial_embeddings.unsqueeze(1), safety_embeddings.unsqueeze(1)], dim=1)
        x = self.resnet(x).squeeze()
        x = self.fc2(x)
        score = self.classifier2(x)
        if get_embeddings:
            return x, score
        return score


class EfficacyPredictor(nn.Module):
    def __init__(self, output_dim, hidden_dim=64, n_trial_projector=2,
                 checkpoint='./pretrained_model', device='cuda',
                 criteria_column='criteria'):
        super(EfficacyPredictor, self).__init__()
        self.device = device
        self.trial_encoder = ClinicalTrial(output_dim, n_trial_projector, device=device, checkpoint=checkpoint)

        self.fc1 = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU()
        )
        self.fc2 = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 1),
            nn.Sigmoid()
        )


        self.MOAAgent = MOARetrievalAgent()
        self.bert = BERT(device=device, proj_dim=50)
        self.resnet = ResNet(num_filters=50, num_channels=2)
        self.retrieval_text = {}

    def prepare_input(self, x_nctid, x_icd, x_drug):
        trial_embeddings = []
        for nctid, icd, drug in zip(x_nctid, x_icd, x_drug):
            embed_trial = self.trial_encoder(nctid, icd, drug)
            trial_embeddings.append(embed_trial)
        return torch.cat(trial_embeddings, dim=0)
        
    def fit(self, train_data, valid_data=None):
        self.trial_encoder.fit(train_data, valid_data, self.config['criteria_column'])

    def forward(self, x_nctid, drug, icd ,get_embeddings = False):
        x_icd, disease_name = icd[0], icd[1]
        x_drug, drug_name = drug[0], drug[1]

        trial_embeddings = self.prepare_input(x_nctid, x_icd, x_drug)

        queries = [(d, c) for d, c in zip(drug_name, disease_name)]
        efficacy_embeddings = [None] * len(queries)
        efficacy_texts = [None] * len(queries)

        to_query_llm = []
        idx_map = {}
        for i, (d, c) in enumerate(queries):
            key = (d, c)
            if key not in self.retrieval_text:
                idx_map[len(to_query_llm)] = i
                to_query_llm.append(key)

        if to_query_llm:
            contexts = [{"drug": d, "disease": c} for d, c in to_query_llm]
            results = self.MOAAgent.run_batch(contexts)
            batch_texts = [r['efficacy_summary'] for r in results]
            for j, key in enumerate(to_query_llm):
                self.retrieval_text[key] = batch_texts[j]

        for i, (d, c) in enumerate(queries):
            key = (d, c)
            text = self.retrieval_text[key]
            efficacy_embeddings[i] = self.bert.encode([text])[0]
            efficacy_texts[i] = text
        if any(ee is None for ee in efficacy_embeddings):
            raise ValueError("Some efficacy embeddings are None — caching or mapping failed.")

        efficacy_embeddings = torch.stack(efficacy_embeddings).to(self.device)

        x = torch.cat([trial_embeddings.unsqueeze(1), efficacy_embeddings.unsqueeze(1)], dim=1)
        x = self.resnet(x).squeeze()
        x = self.fc2(x)
        score = self.classifier(x)
        if get_embeddings:
            return x, score
        return score

class CTPPredictor(nn.Module):
    def __init__(self, accrual_predictor, safety_predictor, efficacy_predictor, hidden_dim, output_dim, n_trial_projector=2, 
                 checkpoint='./pretrained_model', device='cuda', get_report=False):
        super().__init__()
        self.device = device
        self.to(device)
        self.accrual_predictor = accrual_predictor
        self.safety_predictor = safety_predictor
        self.efficacy_predictor = efficacy_predictor
        self.ehr_encoder = EHREncoder( output_dim)
        self.trial_encoder = ClinicalTrial(output_dim, n_trial_projector, device=device, checkpoint=checkpoint)
        self.resnet = ResNet(num_channels=4, num_filters= hidden_dim)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.report_agent = OutcomeExplanationAgent()
        
    
    def prepare_input(self, x_nctid, x_icd, x_drug, x_target_accrual, x_year):
        trial_embeddings = []
        for nctid, icd, drug, accrual, year in zip(x_nctid, x_icd, x_drug, x_target_accrual, x_year):
            embed_trial = self.trial_encoder(nctid, icd, drug, accrual, year)
            trial_embeddings.append(embed_trial)
        return torch.cat(trial_embeddings, dim=0)


    def fit(self, train_data, valid_data=None, criteria_column='criteria'):
        self.trial_encoder.fit(train_data, valid_data, criteria_column)

    def forward(self, x_nctid, x_ehr, x_drug, x_icd, x_target_accrual, x_year, criteria, report = False):
        trial_embeddings = self.prepare_input(x_nctid, x_icd[0], x_drug[0], x_target_accrual, x_year=x_year) 
        trial_embeddings = self.prepare_input(x_nctid, x_icd[0], x_drug[0], x_year=x_year) 
        accrual_embeddings, accrual_score = self.accrual_predictor(x_nctid, x_ehr, x_icd[0], x_target_accrual, get_embeddings= True)
        safety_embeddings, safety_score = self.safety_predictor(x_nctid, x_drug, x_icd, get_embeddings= True)
        efficacy_embeddings, efficacy_score = self.efficacy_predictor(x_nctid,x_drug,  x_icd, get_embeddings= True)
        x = torch.stack([trial_embeddings, accrual_embeddings, safety_embeddings, efficacy_embeddings], dim=1)
        x = self.resnet(x) 
        x = x.permute(0, 2, 1) 
        x, _ = self.attn(x, x, x)
        output = self.classifier(x)
        
        if report:
            assert len(x_nctid) == len(output) == len(accrual_score) == len(safety_score) == len(efficacy_score)
            assert len(x_nctid) == len(x_drug[1]) == len(x_icd[1]) == len(x_target_accrual) == len(criteria)
            
            context = [
                {
                    "outcome_score": output[i].item(),
                    "cohort": accrual_score[i].item() if torch.is_tensor(accrual_score[i]) else accrual_score[i],
                    "safety": safety_score[i].item() if torch.is_tensor(safety_score[i]) else safety_score[i],
                    "efficacy": efficacy_score[i].item() if torch.is_tensor(efficacy_score[i]) else efficacy_score[i],
                    "trial": f"NCTID: {x_nctid[i]}, Drugs: {x_drug[1][i]}, Diseases: {x_icd[1][i]}, Target Accrual: {x_target_accrual[i]}, criteria: {criteria[i]}"
                }
                for i in range(len(x_nctid))
            ]
            
            res = self.report_agent.run_batch(context)
            print(res)
        return output
