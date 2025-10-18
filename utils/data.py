'''Implement the data class for trial outcome task'''

import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import torch
import os

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from CTPAgent.utils.process_factors import get_accrual_label, get_year, get_safety_label, get_efficacy_label
from utils.bert import BERT
class Vocab(object):
    def __init__(self):
        self.idx2word = {}
        self.word2idx = {}
    
    def __len__(self):
        return len(self.idx2word.keys())
    
    @property
    def words(self):
        '''All the words in the vocab.

        Returns
        -------
        words: list[str]
        '''
        return list(self.word2idx.keys())
    
    @property
    def vocab(self):
        '''The vocabulary where key is the index and value is the word.

        Returns
        -------
        vocab: dict[int, str]
        '''
        return self.idx2word

    def add_sentence(self, sentence):
        '''
        Add a list of words to the vocabulary. If one word is in the vocab, then ignore it.
        Otherwise, add it to the vocab.
        
        Parameters
        ----------
        sentence : list[str]
            A list of words.
        '''
        if isinstance(sentence, list):
            if len(sentence) == 0:
                return    
            for word in sentence:
                self._add_word(word)
        else:
            self._add_word(sentence)
    
    def _add_word(self, word):
        if word not in self.word2idx:
            self.idx2word[len(self.word2idx)] = word
            self.word2idx[word] = len(self.word2idx)

class DatasetBase(Dataset):
    '''
    The basic trial datasets loader.

    Parameters
    ----------
    data: pd.DataFrame
        Contain the trial document in tabular format.

    criteria_column: str
        The column name of eligibility criteria in the dataframe.
    '''
    inc_ec_embedding = None # inclusion criteria embedding
    inc_vocab = None # inclusion criteria vocab
    exc_ec_embedding = None # exclusion criteria embedding
    exc_vocab = None # exclusion criteria vocab

    def __init__(self, data, criteria_column='criteria'):
        self.df = data
        self._process_ec(criteria_column=criteria_column)
        self._collect_cleaned_sentence_set()
    
    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        return self.df.iloc[index:index+1]
    
    def get_ec_sentence_embedding(self):
        '''
        Process the eligibility criteria of each trial,
        get the criterion-level emebddings stored in dict.

        Parameters
        ----------
        criteria_column: str
            The column name of eligibility criteria in the dataframe.
        '''
        if self.inc_ec_embedding is None or self.exc_ec_embedding is None:
            self._get_ec_emb()
        
        return self.inc_ec_embedding, self.exc_ec_embedding
    def safe_split(self, x):

        try:
            return self._split_protocol(x)
        except Exception as e:
            print(f"Error with x = {x}")
            print(f"Exception: {e}")
            return None 
    def _process_ec(self, criteria_column):
        
        print('nan:',self.df.loc[self.df[criteria_column].isna(), 'nctid'])
        self.df[criteria_column].fillna('', inplace=True)
        res = self.df[criteria_column].apply(lambda x: self._split_protocol(x))

        self.df['inclusion_criteria'] = res.apply(lambda x: x[0])
        self.df['exclusion_criteria'] = res.apply(lambda x: x[1])

    def _get_ec_emb(self):
        # create EC embedding with indexed ECs
        # check if cuda is available
        if torch.cuda.is_available():
            device = 'cuda:0'
        else:
            device = 'cpu'
        bert_model = BERT(device=device)
        self.inc_ec_embedding = bert_model.encode(self.inc_vocab.words, batch_size=64)
        self.exc_ec_embedding = bert_model.encode(self.exc_vocab.words, batch_size=64)
        self.inc_ec_embedding = self.inc_ec_embedding.cpu()
        self.exc_ec_embedding = self.exc_ec_embedding.cpu()

    def _collect_cleaned_sentence_set(self):
        # create a vocab for ec sentences
        self.inc_vocab = Vocab()
        self.exc_vocab = Vocab()
        self.inc_vocab.add_sentence(['[PAD]']) # 0 belongs to the pad token
        self.exc_vocab.add_sentence(['[PAD]']) # 0 belongs to the pad token

        inc_index_set, exc_index_set = [], []
        for idx, row in self.df.iterrows():
            row_inc_set, row_exc_set = [], []
            inc = row['inclusion_criteria']
            exc = row['exclusion_criteria']
            for sent in inc:
                self.inc_vocab.add_sentence(sent)
                row_inc_set.append(self.inc_vocab.word2idx[sent])
            for sent in exc:
                self.exc_vocab.add_sentence(sent)
                row_exc_set.append(self.exc_vocab.word2idx[sent])
            inc_index_set.append(list(set(row_inc_set)))
            exc_index_set.append(list(set(row_exc_set)))
        self.df['inclusion_criteria_index'] = inc_index_set
        self.df['exclusion_criteria_index'] = exc_index_set

    def _clean_protocol(self, protocol):
        protocol = protocol.lower()
        protocol_split = protocol.split('\n')
        filter_out_empty_fn = lambda x: len(x.strip())>0
        strip_fn = lambda x: x.strip()
        protocol_split = list(filter(filter_out_empty_fn, protocol_split))	
        protocol_split = list(map(strip_fn, protocol_split))
        return protocol_split

    def _split_protocol(self, protocol):
        protocol_split = self._clean_protocol(protocol)
        inclusion_idx, exclusion_idx = len(protocol_split), len(protocol_split)	
        for idx, sentence in enumerate(protocol_split):
            if "inclusion" in sentence:
                inclusion_idx = idx
                break
        for idx, sentence in enumerate(protocol_split):
            if "exclusion" in sentence:
                exclusion_idx = idx 
                break 		
        if inclusion_idx + 1 < exclusion_idx + 1 < len(protocol_split):
            inclusion_criteria = protocol_split[inclusion_idx:exclusion_idx]
            exclusion_criteria = protocol_split[exclusion_idx:]
            if not (len(inclusion_criteria) > 0 and len(exclusion_criteria) > 0):
                print(len(inclusion_criteria), len(exclusion_criteria), len(protocol_split))
                exit()
            return inclusion_criteria, exclusion_criteria ## list, list 
        else:
            return protocol_split, []


class TrialDatasetBase(DatasetBase):
    columns = ['nctid', 'accrual_label', 'count_cohort', 'smiless', 'icdcodes', 
               'criteria', 'target_accrual', 'year'] 

    def __init__(self, data, split='train', columns=None, task='CTP', scaler=None) -> None:
        self.data = get_accrual_label(data)
        self.data = get_year(self.data)
        self.data = get_safety_label(data)
        self.data = get_efficacy_label(data)
        if task == 'CTP':
            columns = ['nctid', 'label', 'count_cohort', 'smiless', 'icdcodes', 
                       'criteria', 'target_accrual', 'year', 'diseases', 'drugs']
            self.data['target_accrual'].fillna(value=0, inplace=True)
        elif task == 'Accrual':
            columns = ['nctid', 'accrual_label', 'count_cohort', 'smiless', 'icdcodes', 
                       'criteria', 'target_accrual']
            self.data.dropna(subset=['accrual_label', 'target_accrual'], inplace=True)
        elif task == 'Safety':
            columns = ['nctid', 'safety_label', 'smiless', 'icdcodes', 'criteria', 'diseases', 'drugs']
            self.data.dropna(subset=['safety_label'], inplace=True)
        elif task == 'Efficacy':
            columns = ['nctid', 'efficacy_label', 'smiless', 'icdcodes', 'criteria', 'diseases', 'drugs']
            self.data.dropna(subset=['efficacy_label'], inplace=True)

        if columns is not None:
            self.columns = columns

        self.split = split
        self.task = task

        if task in ['CTP', 'Accrual']:
            features = ['target_accrual', 'count_cohort']
            if split == 'train':
                self.scaler = StandardScaler()
                self.data[features] = self.scaler.fit_transform(self.data[features])

            else:
                if scaler is None:
                    raise ValueError("Scaler must be provided for validation/test splits.")
                self.scaler = scaler
                self.data[features] = self.scaler.transform(self.data[features])   
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        row = self.data.iloc[index]
        if self.task == 'Safety' or self.task == 'Efficacy':
            return row[self.columns[0]], torch.tensor(row[self.columns[1]], dtype=torch.float),\
                    (row[self.columns[2]], row[self.columns[6]]), (row[self.columns[3]], row[self.columns[5]]), row[self.columns[4]]

        elif self.task == 'Accrual':
            return row[self.columns[0]], torch.tensor(row[self.columns[1]], dtype=torch.float),\
                torch.tensor([row[self.columns[2]], row[self.columns[6]]], dtype=torch.float),\
                    row[self.columns[3]], row[self.columns[4]], row[self.columns[5]], \
                        torch.tensor(row[self.columns[6]], dtype=torch.float)
    
        elif self.task == 'CTP':
            return row[self.columns[0]], torch.tensor(row[self.columns[1]], dtype=torch.float),\
                torch.tensor([row[self.columns[2]], row[self.columns[6]]], dtype=torch.float),\
                    (row[self.columns[3]], row[self.columns[9]]), (row[self.columns[4]], row[self.columns[8]]), row[self.columns[5]], \
                        torch.tensor(row[self.columns[6]], dtype=torch.float), \
                        torch.tensor(row[self.columns[7]], dtype=torch.float)
    
class TrialDataset(TrialDatasetBase):

    def __init__(self, data, task='CTP', split='train', scaler=None):
        super().__init__(data, split, task=task, scaler=scaler)
        self.df = data
        self.nct2inc_emb = None
        self.nct2exc_emb = None

    def get_ec_sentence_embedding(self, criteria_column='criteria'):
        '''
        Process the eligibility criteria of each trial,
        get the criterion-level emebddings stored in dict.

        Parameters
        ----------
        criteria_column: str
            The column name of eligibility criteria in the dataframe.
        '''
        if self.inc_ec_embedding is None or self.exc_ec_embedding is None:
            self.criteria_column = criteria_column
            self._process_ec(criteria_column=criteria_column)
            self._collect_cleaned_sentence_set()
            # get the embedding of each criterion
            self._get_ec_emb()

        return {
            "inc_ec_emb": self.inc_ec_embedding, 
            "exc_ec_emb": self.exc_ec_embedding,
            "inc_ec": self.inc_vocab,
            "exc_ec": self.exc_vocab,
            }

    def get_nct_to_ec_emb(self):
        '''
        Get the ec embedding on trial-level, i.e., the average of criterion embeddings.
        Only used when the criterion-level embedding is already obtained by `self.get_ec_sentence_embedding`.
        '''
        if self.inc_ec_embedding is None or self.exc_ec_embedding is None:
            raise ValueError("""The criterion-level embedding is not obtained yet. You should call `self.get_ec_sentence_embedding` first.""")

        if self.nct2inc_emb is None or self.nct2exc_emb is None:
            self.nct2exc_emb = {}
            self.nct2inc_emb = {}
            for idx, row in self.df.iterrows():
                if len(row['inclusion_criteria_index']) > 0:
                    self.nct2inc_emb[row['nctid']] = self.inc_ec_embedding[row['inclusion_criteria_index']].mean(axis=0)
                
                if len(row['exclusion_criteria_index']) > 0:
                    self.nct2exc_emb[row['nctid']] = self.exc_ec_embedding[row['exclusion_criteria_index']].mean(axis=0)

        return {
            "nct2incemb": self.nct2inc_emb,
            "nct2excemb": self.nct2exc_emb,
            }