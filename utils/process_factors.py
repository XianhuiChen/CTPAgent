import numpy as np
import pandas as pd
def get_accrual_label(df):
    df['accrual_label'] = np.nan
    df.loc[df['label'] == 1, 'accrual_label'] = 1
    mask = df['why_stop'].str.contains(r'enrollment|accrual', case=False, na=False)
    df.loc[mask, 'accrual_label'] = 0
    return df

def get_safety_label(df):
    df['safety_label'] = np.nan
    df.loc[df['label'] == 1, 'safety_label'] = 1
    mask = df['why_stop'].str.contains(r'safety|toxicity|adverse', case=False, na=False)
    df.loc[mask, 'safety_label'] = 0
    return df

def get_efficacy_label(df):
    df['efficacy_label'] = np.nan
    df.loc[df['label'] == 1, 'efficacy_label'] = 1
    mask = df['why_stop'].str.contains(r'efficacy|futility|lack of benefit', case=False, na=False)
    df.loc[mask, 'efficacy_label'] = 0
    return df

def get_year(df):
    def extract_year(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, str):
            if '/' in x:  # e.g. "05/12/2019"
                parts = x.split('/')
                return int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else np.nan
            elif '-' in x:  # e.g. "2019-05-12"
                return int(x.split('-')[0]) if x.split('-')[0].isdigit() else np.nan
        return np.nan
    
    df['year'] = df['study_first_submitted_date'].apply(extract_year)
    return df