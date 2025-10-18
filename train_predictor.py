import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0' 

import torch
import pandas as pd
import argparse
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data import TrialDataset
from models.predictor import AccrualPredictor, SafetyPredictor, EfficacyPredictor, CTPPredictor
from utils.save_model import load_model, save_model
from utils.evaluation import evaluate, bootstrap_evaluate


parser = argparse.ArgumentParser()
parser.add_argument('-e', '--epoch', type=int, default=30, help='Number of epochs')
parser.add_argument('--phase', type=str, default='II', help='phase I, II, III')
parser.add_argument('--task', type=str, default='CTP', help='task: Accrual, Safety, Efficacy, CTP')
parser.add_argument('--checkpoint_dir', type=str, default='./checkpoint', help='path to check pioint directory')
parser.add_argument('--data_dir', type=str, default='/home/xianhui/clinical-trial-outcome-prediction', help='path to data directory')
parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
opt = parser.parse_args()


def train_eval(train_loader, device, model, optimizer, p_dict, phase='train'):
    if phase == 'train':
        for k in model:
            model[k].train()
    else:
        for k in model:
            model[k].eval()
    if p_dict['task'] == 'Accrual':
        key = 'accrual_predictor'
    elif p_dict['task'] == 'Safety':
        key = 'safety_predictor'
    elif p_dict['task'] == 'Efficacy':
        key = 'efficacy_predictor'
    elif p_dict['task'] == 'CTP':
        key = 'ctp_predictor'
        model['accrual_predictor'].eval()
        model['safety_predictor'].eval()
        model['efficacy_predictor'].eval()
    pred_list, label_list = [], []
    loss = []
    reward_res = []
    device = p_dict['device']
    
    try:
        for i, batch in enumerate(train_loader):

            optimizer[key].zero_grad()
            if p_dict['task'] == 'Accrual':
                nctid = batch[0]
                label = batch[1].to(device)
                ehr = batch[2].to(device)
                smiless = batch[3]
                icdcodes = batch[4]
                criteria = batch[5]
                target_accrual = batch[6].to(device)
                pred = model[key](nctid, ehr, icdcodes, target_accrual)
            elif p_dict['task'] == 'Safety' or p_dict['task'] == 'Efficacy':
                nctid = batch[0]
                label = batch[1].to(device)
                smiless = batch[2]
                icdcodes = batch[3]
                criteria = batch[4]
                pred = model[key](nctid, smiless, icdcodes)
            elif p_dict['task'] == 'CTP':
                nctid = batch[0]
                label = batch[1].to(device)
                ehr = batch[2].to(device)
                smiless = batch[3]
                icdcodes = batch[4]
                criteria = batch[5]
                target_accrual = batch[6].to(device)
                year = batch[7].to(device)
                if phase == 'test':
                    outcome = True
                else:
                    outcome = False
                pred = model[key](nctid, ehr, smiless, icdcodes, target_accrual, year, criteria, report = outcome)
            
            loss_fn = torch.nn.BCELoss()
            # loss_fn = TAMELoss()
            pred = pred.squeeze()
            pred = pred.view(-1)
            label = label.view(-1)
            try:
                loss_accrual = loss_fn(pred, label)
            except:
                print(pred)
                print(nctid, ehr, icdcodes, target_accrual)
            loss_total = loss_accrual
            if phase == 'train':
                loss_total.backward()
                optimizer[key].step()
            pred_list.append(pred.detach().cpu())
            label_list.append(label.detach().cpu())
            loss.append(loss_total.item())
    except TypeError as e:
        pass
    pred_list = torch.cat(pred_list, dim=0).numpy()
    label_list = torch.cat(label_list, dim=0).numpy()
    avg_loss = sum(loss) / len(loss)
    
    if phase != 'train':   
        if phase == 'valid':
            if avg_loss < p_dict.get('best_valid_loss', float('inf')):
                p_dict['best_valid_loss'] = avg_loss
                p_dict['best_epoch'] = p_dict['epoch']
                save_model(p_dict, model, optimizer, keys=p_dict['key'], phase=opt.phase)
                print(f"Best model saved at epoch {p_dict['epoch']} with loss {avg_loss:.4f}")
        if phase == 'test':
                bootstrap_evaluate(pred_list, label_list)
    return avg_loss



def main():
    # load data
    bs = 16
    p_dict = {}

    p_dict['phase'] = opt.phase
    p_dict['train_accrual'] = opt.train_accrual
    start_epoch = 0
    p_dict['model_folder'] = opt.checkpoint_dir 
    # + f"/ablation"
    if not os.path.exists(p_dict['model_folder']):
        os.makedirs(p_dict['model_folder'])
    p_dict['epoch'] = start_epoch

    train_file = os.path.join(opt.data_dir, f"phase_{opt.phase}_cohort_count_train.csv")
    valid_file = os.path.join(opt.data_dir, f"phase_{opt.phase}_cohort_count_valid.csv")
    test_file = os.path.join(opt.data_dir, f"phase_{opt.phase}_cohort_count_test.csv")

    df_train = pd.read_csv(train_file)
    df_valid = pd.read_csv(valid_file)
    df_test = pd.read_csv(test_file)


    if opt.task in ['Accrual', 'CTP']:
        if opt.task == 'Accrual':
            keys = ['accrual_predictor']
        else:
            keys = ['ctp_predictor']
        train_data = TrialDataset(df_train, split='train', task=opt.task)
        valid_data = TrialDataset(df_valid, split='valid', task=opt.task, scaler=train_data.scaler)
        test_data = TrialDataset(df_test, split='test', task=opt.task, scaler=train_data.scaler)
    elif opt.task in ['Safety', 'Efficacy']:

        if opt.task == 'Safety':
            keys = ['safety_predictor']
        else:
            keys = ['efficacy_predictor']
        train_data = TrialDataset(df_train, split='train', task=opt.task)
        valid_data = TrialDataset(df_valid, split='valid', task=opt.task)
        test_data = TrialDataset(df_test, split='test', task=opt.task)

    p_dict['task'] = opt.task
    p_dict['key'] = keys
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=bs, shuffle=True, collate_fn=None)
    valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=bs, shuffle=False, collate_fn=None)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=bs, shuffle=False, collate_fn=None)


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    p_dict['device'] = device
    accrual_model = AccrualPredictor(output_dim=50, alpha=0.2, device=device).to(device)
    safety_model = SafetyPredictor(output_dim=50, device=device).to(device)
    efficacy_model = EfficacyPredictor(output_dim=50, device=device).to(device)

    model = {
        'accrual_predictor': accrual_model,
        'safety_predictor': safety_model,
        'efficacy_predictor': efficacy_model,
    }
    if opt.task == 'CTP':
        load_model(p_dict, model, keys=['accrual_predictor','safety_predictor', 'efficacy_predictor'], phase=opt.phase)

    ctp_model = CTPPredictor(model['accrual_predictor'],model['safety_predictor'],model['efficacy_predictor'], output_dim=50, \
                             hidden_dim=64, device=device).to(device)

    model['ctp_predictor'] = ctp_model
    load_model(p_dict, model, keys=['ctp_predictor'], phase=opt.phase)

    
    p_dict['save_cache_dir'] = '/home/xianhui/EHR_CTP/pretrained_model'
    os.makedirs(p_dict['save_cache_dir'], exist_ok=True)
    
    optimizer = {
        'accrual_predictor': torch.optim.Adam(model['accrual_predictor'].parameters(), opt.lr),
        'safety_predictor': torch.optim.Adam(model['safety_predictor'].parameters(), opt.lr),
        'efficacy_predictor': torch.optim.Adam(model['efficacy_predictor'].parameters(), opt.lr),
        'ctp_predictor': torch.optim.Adam(model['ctp_predictor'].parameters(), opt.lr),
    }

    model['accrual_predictor'].fit(train_data, valid_data)
    model['ctp_predictor'].fit(train_data, valid_data)
    


    # Training and validation
    for epoch_i in range(start_epoch, opt.epoch):
        # p_dict['epoch'] = epoch_i
        train_eval(train_loader, device, model, optimizer, p_dict, phase='train')
        train_eval(valid_loader, device, model, optimizer, p_dict, phase='valid')                                                                                                                                                                                                                                                                                                                               
    print('-'*40+'Evaluation'+'-'*40)
    # # Evaluation on the test set    
    model = {
        'accrual_predictor': accrual_model,
        'safety_predictor': safety_model,
        'efficacy_predictor': efficacy_model,
    }
    if opt.task == 'CTP':
        load_model(p_dict, model, keys=['accrual_predictor','safety_predictor', 'efficacy_predictor'],phase=opt.phase)
        ctp_model = CTPPredictor(model['accrual_predictor'],model['safety_predictor'],model['efficacy_predictor'], output_dim=50, \
                             hidden_dim=64, device=device).to(device)
        model['ctp_predictor'] = ctp_model
        load_model(p_dict, model, keys=['ctp_predictor'],phase=opt.phase)
    else:
        load_model(p_dict, model, keys=keys,phase=opt.phase)
    
    train_eval(test_loader, device, model, optimizer, p_dict, phase='test')

if __name__ == '__main__':
    main()