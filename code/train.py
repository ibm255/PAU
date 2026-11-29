"""Corrected end-to-end training/evaluation. All state inputs are prefix-only.

python -m pau.train --backbone <local-model> --head pot --seed 42 --out runs/new
The original 1122 checkpoints are deliberately rejected by the schema guard.
"""
import argparse
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from .config import PAUConfig
from .data import PANEDataset,collate,load_examples
from .pau_torch import PANEModel,ranking_loss


class ConversationBatches(Sampler):
    """Keep conversation turns together; singleton unknown IDs remain separate."""
    def __init__(self,rows,batch_size,seed):
        self.rows,self.batch_size,self.seed=rows,batch_size,seed
    def __iter__(self):
        from collections import defaultdict
        groups=defaultdict(list)
        for i,r in enumerate(self.rows):
            gid=r.get('dialog_id');groups[('unknown',i) if gid is None else ('known',str(gid))].append(i)
        rng=random.Random(self.seed);items=list(groups.values());rng.shuffle(items)
        pending=[]
        for group in items:
            rng.shuffle(group)
            for i in range(0,len(group),self.batch_size):
                chunk=group[i:i+self.batch_size]
                if len(chunk)==self.batch_size:yield chunk
                else:
                    pending.extend(chunk)
                    while len(pending)>=self.batch_size:
                        yield pending[:self.batch_size];pending=pending[self.batch_size:]
        if pending:yield pending


def move(batch,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


def forward(model,b):
    return model(b['input_ids'],b['attention_mask'],b['P'],
                 prefix_input_ids=b['prefix_input_ids'],prefix_attention_mask=b['prefix_attention_mask'])


def losses(out,b,args):
    labels=b['labels'][:,1:].contiguous()
    nll=F.cross_entropy(out['logits'][:,:-1].contiguous().view(-1,out['logits'].shape[-1]),
                        labels.view(-1),ignore_index=-100,reduction='sum')
    tokens=(labels!=-100).sum()
    lm=nll/tokens.clamp_min(1)
    valid=b['strategy']>=0
    probe=F.cross_entropy(out['probe_logits'][valid],b['strategy'][valid]) if valid.any() else lm*0
    rank,npairs=ranking_loss(out['rank_scores'],b['feedback'],b['group_id'],args.margin)
    return lm+args.lam_rank*rank+args.lam_probe*probe,dict(nll=nll,tokens=tokens,rank=rank,npairs=npairs)


@torch.no_grad()
def evaluate(model,loader,device,args,path):
    model.eval();records=[];nll=0.;tokens=0
    for b in loader:
        b=move(b,device);out=forward(model,b);_,ls=losses(out,b,args)
        nll+=float(ls['nll']);tokens+=int(ls['tokens'])
        for i,sid in enumerate(b['ids']):
            records.append(dict(id=sid,group_id=int(b['group_id'][i]),label=int(b['strategy'][i]),
                                prediction=int(out['probe_logits'][i].argmax()),
                                probabilities=out['probe_logits'][i].softmax(-1).cpu().tolist(),
                                state=out['state'][i].float().cpu().tolist()))
    valid=[r for r in records if r['label']>=0]
    metrics=dict(protocol='prefix_only_v2',seed=args.seed,head=args.head,n=len(records),
                 labelled=len(valid),response_tokens=tokens,ppl=math.exp(min(nll/max(tokens,1),30)),
                 strategy_accuracy=sum(r['prediction']==r['label'] for r in valid)/max(len(valid),1))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(dict(metrics=metrics,predictions=records),indent=2),encoding='utf-8')
    return metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backbone',required=True);p.add_argument('--data',default='Data/processed_pane')
    p.add_argument('--out',required=True);p.add_argument('--head',choices=['pot','mlp3','mlp10','backbone'],default='pot')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch_size',type=int,default=4);p.add_argument('--max_len',type=int,default=512)
    p.add_argument('--max_target_len',type=int,default=128);p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--lr_backbone',type=float,default=3.5e-5)
    p.add_argument('--lam_rank',type=float,default=2.);p.add_argument('--lam_probe',type=float,default=.2)
    p.add_argument('--margin',type=float,default=.2);p.add_argument('--freeze_backbone',action='store_true')
    p.add_argument('--lora',action='store_true');p.add_argument('--allow_download',action='store_true')
    p.add_argument('--eval_checkpoint');p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.head=='backbone':args.lam_rank=0
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(args.backbone,local_files_only=not args.allow_download)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    backbone=AutoModelForCausalLM.from_pretrained(args.backbone,local_files_only=not args.allow_download)
    if args.lora:
        from peft import LoraConfig,get_peft_model
        backbone=get_peft_model(backbone,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
                                                  target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM'))
    cfg=PAUConfig(d_model=backbone.config.hidden_size)
    model=PANEModel(cfg,backbone,tok,freeze_backbone=args.freeze_backbone and not args.lora,head_type=args.head).to(device)
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    (dest/'config.json').write_text(json.dumps(dict(args=vars(args),model=asdict(cfg),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters())),indent=2),encoding='utf-8')
    loaders={}
    for split in ['train','dev','test']:
        rows=load_examples(Path(args.data)/f'{split}.jsonl')
        if args.limit:rows=rows[:args.limit]
        ds=PANEDataset(rows,tok,args.max_len,args.max_target_len)
        kw=dict(collate_fn=partial(collate,pad_id=tok.pad_token_id))
        if split=='train':kw['batch_sampler']=ConversationBatches(rows,args.batch_size,args.seed)
        else:kw['batch_size']=args.batch_size
        loaders[split]=DataLoader(ds,**kw)
    if args.eval_checkpoint:
        ck=torch.load(args.eval_checkpoint,map_location='cpu',weights_only=False)
        if ck.get('schema_version')!=cfg.schema_version:raise ValueError('Legacy/incompatible checkpoint')
        model.load_state_dict(ck['model'])
    else:
        bb=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.')]
        rest=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
        opt=torch.optim.AdamW([dict(params=bb,lr=args.lr_backbone),dict(params=rest,lr=args.lr)],weight_decay=.01)
        best=math.inf
        for epoch in range(args.epochs):
            model.train()
            for step,b in enumerate(loaders['train']):
                b=move(b,device);opt.zero_grad(set_to_none=True)
                loss,_=losses(forward(model,b),b,args);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
                if step%50==0:print(json.dumps(dict(epoch=epoch,step=step,loss=float(loss.detach()))),flush=True)
            met=evaluate(model,loaders['dev'],device,args,dest/f'dev_epoch{epoch}.json')
            if met['ppl']<best:
                best=met['ppl'];torch.save(dict(schema_version=cfg.schema_version,model=model.state_dict()),dest/'best.pt')
        model.load_state_dict(torch.load(dest/'best.pt',map_location=device,weights_only=False)['model'])
    print(json.dumps(evaluate(model,loaders['test'],device,args,dest/'test_predictions.json')),flush=True)


if __name__=='__main__':main()
