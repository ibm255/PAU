"""Generate from corrected checkpoints, storing outputs for blinded human review.

This tool does not use an LLM judge or send data to an external API.
python -m pau.evaluate_generation --checkpoint runs/new/best.pt --backbone gpt2 --out runs/new/generation.jsonl
"""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from .config import PAUConfig
from .data import load_examples
from .pau_torch import PANEModel


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--backbone',required=True)
    p.add_argument('--data',default='Data/processed_pane/test.jsonl');p.add_argument('--out',required=True)
    p.add_argument('--head',choices=['pot','mlp3','mlp10','backbone'],default='pot')
    p.add_argument('--prefix_tokens',type=int);p.add_argument('--new_tokens',type=int,default=128)
    p.add_argument('--limit',type=int);args=p.parse_args()
    cfg_path=Path(args.checkpoint).parent/'config.json'
    cfg_data=json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    if args.prefix_tokens is None:
        args.prefix_tokens=(cfg_data['args']['max_len']-cfg_data['args']['max_target_len']) if cfg_data else 256
    if cfg_data and cfg_data['args'].get('lora'):
        raise ValueError('LoRA generation requires rebuilding the recorded adapter configuration; do not load into a plain backbone')
    tok=AutoTokenizer.from_pretrained(args.backbone,local_files_only=True);tok.pad_token=tok.eos_token
    backbone=AutoModelForCausalLM.from_pretrained(args.backbone,local_files_only=True)
    cfg=PAUConfig(**cfg_data['model']) if cfg_data else PAUConfig(d_model=backbone.config.hidden_size)
    if cfg_data and cfg_data['args']['head']!=args.head:raise ValueError('Checkpoint head mismatch')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('schema_version')!=cfg.schema_version:raise ValueError('Legacy checkpoint rejected')
    model=PANEModel(cfg,backbone,tok,head_type=args.head)
    model.load_state_dict(ck['model']);device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device).eval()
    rows=load_examples(args.data)
    if args.limit:rows=rows[:args.limit]
    dest=Path(args.out);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8') as f:
        for r in rows:
            # Generation context length is explicit and independent of the true reply.
            ids=tok(r['prompt'],add_special_tokens=False)['input_ids'][-args.prefix_tokens:]
            ids=torch.tensor([ids],device=device);mask=torch.ones_like(ids)
            generated=model.generate(ids,mask,torch.tensor([r['P']],device=device),max_new_tokens=args.new_tokens,
                                     do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            f.write(json.dumps(dict(id=r['id'],dialog_id=r.get('dialog_id'),protocol=cfg.schema_version,
                 prefix_tokens=args.prefix_tokens,generation=tok.decode(generated[0,len(ids[0]):],skip_special_tokens=True),
                 reference=r['response']),ensure_ascii=False)+'\n')
    print('Saved',len(rows),'generations to',dest)


if __name__=='__main__':main()
