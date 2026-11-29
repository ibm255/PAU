"""Prefix-only state inputs; response-independent context budget and stable IDs."""
import hashlib
import json
import torch
from torch.utils.data import Dataset

FORBIDDEN={'emotion','emotion_raw','mental_state','va','vad','valence','arousal','belief','intent',
           'emotion_intensity','initial_emotion','final_emotion','emotion_intensity_initial',
           'emotion_intensity_final','emotion_score','dialog_meta'}


def load_examples(path):
    rows=[json.loads(x) for x in open(path,encoding='utf-8') if x.strip()]
    for r in rows:
        if FORBIDDEN.intersection(r):raise ValueError('Evaluation annotations in training record')
    return rows


def group_id(x):
    if x is None or str(x) in ['-1','None','']:return -1
    return int.from_bytes(hashlib.sha256(str(x).encode()).digest()[:7],'little')


class PANEDataset(Dataset):
    def __init__(self,examples,tokenizer,max_len=512,max_target_len=128):
        if max_len-max_target_len<8 or max_target_len<1:raise ValueError('Invalid token budget')
        self.examples,self.tokenizer=examples,tokenizer
        self.max_len,self.max_target_len=max_len,max_target_len

    def __len__(self):return len(self.examples)

    def __getitem__(self,i):
        r=self.examples[i];tok=self.tokenizer
        # Fixed reserve: even response LENGTH cannot change the prefix state.
        prompt=tok(r['prompt'],add_special_tokens=False)['input_ids'][-(self.max_len-self.max_target_len):]
        if not prompt:raise ValueError('Empty prefix')
        target=tok(r['response'],add_special_tokens=False)['input_ids']
        if tok.eos_token_id is not None:target=target+[tok.eos_token_id]
        target=target[:self.max_target_len]
        return dict(input_ids=prompt+target,labels=[-100]*len(prompt)+target,
                    prefix_input_ids=prompt,P=r['P'],strategy=r.get('strategy',-1),
                    feedback=-1 if r.get('feedback') is None else r['feedback'],
                    group_id=group_id(r.get('dialog_id')),id=r.get('id',i))


def collate(batch,pad_id=0):
    out={}
    for key,fill in [('input_ids',pad_id),('prefix_input_ids',pad_id),('labels',-100)]:
        n=max(len(x[key]) for x in batch)
        out[key]=torch.tensor([x[key]+[fill]*(n-len(x[key])) for x in batch])
    out['attention_mask']=torch.tensor([[1]*len(x['input_ids'])+[0]*(out['input_ids'].shape[1]-len(x['input_ids'])) for x in batch])
    out['prefix_attention_mask']=torch.tensor([[1]*len(x['prefix_input_ids'])+[0]*(out['prefix_input_ids'].shape[1]-len(x['prefix_input_ids'])) for x in batch])
    out['P']=torch.tensor([x['P'] for x in batch],dtype=torch.float32)
    for k in ['strategy','feedback','group_id']:out[k]=torch.tensor([x[k] for x in batch],dtype=torch.long)
    out['ids']=[x['id'] for x in batch]
    return out
