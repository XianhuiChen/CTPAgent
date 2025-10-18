import os
import torch
import sklearn.metrics
import json

def load_model(p_dict, model, optimizer=None, keys=['accrual_predictor'], phase='I'):
    for key in keys:
        path = os.path.join(p_dict['model_folder'], f'{phase}_best.{key}.ckpt')
        chkpoint = torch.load(path, map_location='cuda')
        model[key].load_state_dict(chkpoint['model'][key], strict=False)
        if optimizer is not None:
            optimizer[key].load_state_dict(chkpoint['optimizer'][key])
        p_dict['epoch'] = chkpoint['epoch']

def save_model(p_dict, model, optimizer, keys, phase):
    for key in keys:
        save_path = os.path.join(p_dict['model_folder'], f'{phase}_best.{key}.ckpt')
        print(f'save to {save_path}')
        torch.save({
            'model': {
                key: model[key].state_dict()
                },
            'epoch': p_dict['epoch'],
            'optimizer': {
                key: optimizer[key].state_dict(),
                },
            },
            save_path)
    

def load_retrieval_text(model, keys, cache_dir="./cache",phase = 'I'):
    """加载已经存在的 retrieval_text 到模型"""
    for key in keys:
        cache_file = os.path.join(cache_dir, f"{phase}_{key}_retrieval_text_epoch.json")
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            model[key].retrieval_text = {tuple(k.split("|||")): v for k, v in data.items()}
            print(f"✅ Loaded retrieval_text from {cache_file}")
        else:
            model[key].retrieval_text = {}
            print(f"⚠️ {cache_file} not found. Will generate at epoch 0.")

def save_retrieval_text(model, keys, cache_dir="./cache", phase= 'I'):
    for key in keys:
        cache_file = os.path.join(cache_dir, f"{phase}_{key}_retrieval_text_epoch.json")
        safe_dict = {f"{d}|||{c}": t for (d, c), t in model[key].retrieval_text.items()}
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(safe_dict, f, ensure_ascii=False, indent=2)
        print(f'Retrieval Text saved to {cache_file}')