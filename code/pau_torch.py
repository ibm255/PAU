"""Corrected PAU: independent bounded parameters and general-field geometry.

Root selection is global minimum, tie broken by ascending phi. Implicit
derivatives apply only to a unique regular minimum. At nonregular points the
declared training convention returns zero derivative for phi and exposes a flag;
this is a convention, not an assertion of differentiability at a transition.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .config import PAUConfig

STATE_FEAT_NAMES = ["V", "A", "chi_n", "stability", "r", "H", "T_offset",
                    "h_ext", "h_int", "discriminant"]
N_STATE_FEATS = len(STATE_FEAT_NAMES)


def canonical(T, he, hi, cfg):
    a = cfg.a0 * (T - cfg.T0)
    r = a - hi.square() / (3 * cfg.b)
    H = he + a * hi / (3 * cfg.b) - 2 * hi.pow(3) / (27 * cfg.b ** 2)
    delta = (H / (2 * cfg.b)).square() + (r / (3 * cfg.b)).pow(3)
    return r, H, delta


@torch.no_grad()
def solve_landscape(T, he, hi, cfg):
    shape = T.shape
    t, e, h = [x.reshape(-1).double() for x in (T, he, hi)]
    r, H, delta = canonical(t, e, h, cfg)
    p, q = r / cfg.b, -H / cfg.b
    # A strictly negative discriminant has three distinct real roots.
    multi = delta < 0
    radius = 2 * torch.sqrt((-p / 3).clamp_min(0))
    denom = torch.sqrt((-(p / 3).pow(3)).clamp_min(1e-300))
    angle = torch.acos((-q / 2 / denom).clamp(-1, 1)) / 3
    trig = torch.stack([radius * torch.cos(angle - 2*k*torch.pi/3)
                        for k in range(3)], -1)
    sq = torch.sqrt(delta.clamp_min(0))
    def cbrt(x):
        return x.sign() * x.abs().pow(1/3)
    one = cbrt(-q/2 + sq) + cbrt(-q/2 - sq)
    ys = torch.where(multi[:, None], trig, one[:, None].expand(-1, 3))
    u = cbrt(-q/2)
    repeated = torch.stack([2*u,-u,-u],-1)
    ys = torch.where((delta==0)[:,None],repeated,ys)
    roots = (ys - h[:, None]/(3*cfg.b)).sort(-1).values
    a = cfg.a0 * (t - cfg.T0)
    # Refine well-conditioned roots; protects against Cardano cancellation.
    for _ in range(3):
        f = cfg.b*roots.pow(3) + h[:, None]*roots.square() + a[:, None]*roots-e[:, None]
        c = 3*cfg.b*roots.square()+2*h[:, None]*roots+a[:, None]
        roots = roots - torch.where(c.abs()>1e-10, f/c.where(c.abs()>1e-10, 1), 0)
    energy = (-e[:, None]*roots + a[:, None]*roots.square()/2
              + h[:, None]*roots.pow(3)/3 + cfg.b*roots.pow(4)/4)
    idx = energy.argmin(-1, keepdim=True)
    phi = roots.gather(-1, idx).squeeze(-1)
    curvature = a + 2*h*phi + 3*cfg.b*phi.square()
    gap = energy.sort(-1).values[:, 1] - energy.sort(-1).values[:, 0]
    regular = (curvature > cfg.curvature_floor) & (~multi | (gap > cfg.branch_tolerance))
    unique = torch.cat([torch.ones_like(roots[:, :1], dtype=torch.bool),
                        (roots[:, 1:] - roots[:, :-1]).abs() > 1e-7], -1)
    rc = a[:, None]+2*h[:, None]*roots+3*cfg.b*roots.square()
    n_minima = ((rc > cfg.curvature_floor) & unique).sum(-1)
    return dict(phi=phi.reshape(shape).to(T.dtype), regular=regular.reshape(shape),
                curvature=curvature.reshape(shape).to(T.dtype),
                n_minima=n_minima.reshape(shape), roots=roots, r=r, H=H, delta=delta)


class Equilibrium(torch.autograd.Function):
    @staticmethod
    def forward(ctx, T, he, hi, cfg):
        sol = solve_landscape(T, he, hi, cfg)
        phi = sol['phi']
        ctx.save_for_backward(T, hi, phi, sol['regular'])
        ctx.cfg = cfg
        return phi

    @staticmethod
    def backward(ctx, grad):
        T, hi, phi, regular = ctx.saved_tensors
        cfg = ctx.cfg
        c = (cfg.a0*(T-cfg.T0)+2*hi*phi+3*cfg.b*phi.square()).clamp_min(cfg.curvature_floor)
        g = grad * regular.to(grad.dtype)
        return -g*cfg.a0*phi/c, g/c, -g*phi.square()/c, None


class PotHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.fc1 = nn.Linear(cfg.d_res+cfg.n_percept, cfg.d_pot1)
        self.fc2 = nn.Linear(cfg.d_pot1, cfg.d_pot2)
        self.fc3 = nn.Linear(cfg.d_pot2, 3)

    def forward(self, x):
        # No LayerNorm across the three physical coordinates.
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))

    def physical(self, z):
        cfg = self.cfg
        mid = cfg.T0 + (cfg.dT_hi-cfg.dT_lo)/2
        half = (cfg.dT_hi+cfg.dT_lo)/2
        return (mid+half*torch.tanh(z[..., 0]),
                cfg.dh*torch.tanh(z[..., 1]), cfg.dh*torch.tanh(z[..., 2]))


class PAU(nn.Module):
    def __init__(self, cfg, head_type='pot'):
        super().__init__()
        if head_type not in ['pot', 'mlp3', 'mlp10']:
            raise ValueError(head_type)
        self.cfg, self.head_type = cfg, head_type
        self.perception = nn.Sequential(nn.Linear(cfg.d_model+8, cfg.d_perc), nn.GELU(),
                                        nn.Dropout(cfg.dropout), nn.Linear(cfg.d_perc,cfg.d_perc2),
                                        nn.GELU(), nn.LayerNorm(cfg.d_perc2))
        self.pot = PotHead(cfg)
        if head_type == 'mlp10':
            self.pot.fc3 = nn.Linear(cfg.d_pot2, 10)
        self.affective = nn.Sequential(nn.Linear(cfg.d_res+10,cfg.d_cond),nn.GELU(),
                                       nn.Dropout(cfg.dropout),nn.Linear(cfg.d_cond,cfg.d_cond))

    def forward(self, h_trunk, P):
        cfg = self.cfg
        h = self.perception(torch.cat([h_trunk, P], -1))
        res, aff = h.split(cfg.d_res, -1)
        z = self.pot(torch.cat([aff, P], -1))
        out = dict(head_type=self.head_type, z=z)
        if self.head_type == 'pot':
            # Float32 read-out outside mixed precision; float64 inputs remain float64.
            z = z.float() if z.dtype in [torch.bfloat16, torch.float16] else z
            T, he, hi = self.pot.physical(z)
            phi = Equilibrium.apply(T, he, hi, cfg)
            a = cfg.a0*(T-cfg.T0)
            A = he*phi-a*phi.square()/2-hi*phi.pow(3)/3-cfg.b*phi.pow(4)/4
            curvature = a+2*hi*phi+3*cfg.b*phi.square()
            chi = curvature.clamp_min(cfg.curvature_floor).reciprocal()
            S = 1/(1+chi/cfg.chi_ref)
            r,H,delta = canonical(T,he,hi,cfg)
            state = torch.stack([phi,A,torch.tanh(chi/cfg.chi_ref),S,r,H,
                                 T-cfg.T0,he,hi,torch.tanh(delta)],-1)
            sol = solve_landscape(T,he,hi,cfg)
            out.update(T=T,h_ext=he,h_int=hi,phi=phi,A=A,chi=chi,S=S,r=r,H=H,
                       delta=delta,regular=sol['regular'],n_minima=sol['n_minima'])
        elif self.head_type == 'mlp3':
            u,v,w = torch.tanh(z).unbind(-1)
            # All outputs are used; 10 deterministic features, same learned head budget.
            state = torch.stack([u,v,w,u*u,v*v,w*w,u*v,u*w,v*w,u*v*w],-1)
        else:
            state = torch.tanh(z)
        out['state'] = state
        out['c'] = self.affective(torch.cat([res,state.to(res.dtype)],-1))
        return out


class FiLMController(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.down=nn.Linear(cfg.d_cond,cfg.d_film_rank)
        self.up=nn.ModuleList([nn.Linear(cfg.d_film_rank,2*cfg.d_model)
                              for _ in range(cfg.n_film_layers)])
        for layer in self.up:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)

    def modulate(self,h,c,i):
        gamma,beta=self.up[i](F.gelu(self.down(c))).chunk(2,-1)
        return h*(1+torch.tanh(gamma)).unsqueeze(1)+beta.unsqueeze(1)


class PANEModel(nn.Module):
    def __init__(self,cfg,backbone,tokenizer=None,freeze_backbone=False,head_type='pot'):
        super().__init__()
        self.cfg,self.backbone,self.tokenizer,self.head_type=cfg,backbone,tokenizer,head_type
        self.pau=PAU(cfg,head_type) if head_type!='backbone' else None
        self.film=FiLMController(cfg) if self.pau is not None else None
        probe_dim=10 if self.pau is not None else cfg.d_model
        self.probe=nn.Sequential(nn.Linear(probe_dim,256),nn.GELU(),nn.Linear(256,8))
        self.margin=nn.Sequential(nn.Linear(probe_dim,256),nn.GELU(),nn.Linear(256,1))
        if freeze_backbone:
            for p in backbone.parameters(): p.requires_grad_(False)

    def _base_model(self):
        b=self.backbone.get_base_model() if hasattr(self.backbone,'get_base_model') else self.backbone
        return getattr(b,'transformer',None) or getattr(b,'model',None)

    def _blocks(self):
        base=self._base_model()
        layers=getattr(base,'h',None)
        return list(layers if layers is not None else base.layers)

    def read_pass(self,ids,mask):
        # Explicitly frozen read path, including for full-finetuning experiments.
        with torch.no_grad():
            hidden=self._base_model()(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            w=mask.unsqueeze(-1).to(hidden.dtype)
            return ((hidden*w).sum(1)/w.sum(1).clamp_min(1)).detach()

    def condition(self,prefix_input_ids,prefix_attention_mask,P):
        h=self.read_pass(prefix_input_ids,prefix_attention_mask)
        if self.pau is None: return {'state':h,'h_trunk':h,'head_type':'backbone'}
        out=self.pau(h,P.to(h.dtype));out['h_trunk']=h
        return out

    def _install(self,c):
        blocks=self._blocks()
        if self.cfg.n_film_layers>len(blocks): raise ValueError('too many FiLM layers')
        handles=[]
        for j,block in enumerate(blocks[-self.cfg.n_film_layers:]):
            def hook(module,args,output,j=j):
                if isinstance(output,tuple): return (self.film.modulate(output[0],c,j),)+output[1:]
                return self.film.modulate(output,c,j)
            handles.append(block.register_forward_hook(hook))
        return handles

    def forward(self,input_ids,attention_mask,P,*,prefix_input_ids,prefix_attention_mask):
        # Prefix is mandatory; callers cannot silently fall back to full response input.
        out=self.condition(prefix_input_ids,prefix_attention_mask,P)
        handles=self._install(out['c']) if self.pau is not None else []
        try:
            out['logits']=self.backbone(input_ids=input_ids,attention_mask=attention_mask,use_cache=False).logits
        finally:
            for h in handles:h.remove()
        out['probe_logits']=self.probe(out['state'].detach())
        out['rank_scores']=self.margin(out['state']).squeeze(-1)
        return out

    @torch.no_grad()
    def generate(self,input_ids,attention_mask,P,**kwargs):
        # State is computed once, from the original prefix, and held fixed during decoding.
        out=self.condition(input_ids,attention_mask,P)
        handles=self._install(out['c']) if self.pau is not None else []
        try:return self.backbone.generate(input_ids=input_ids,attention_mask=attention_mask,**kwargs)
        finally:
            for h in handles:h.remove()


def ranking_loss(scores,feedback,groups,margin=.2):
    # Unknown conversation IDs never form a synthetic shared group.
    valid=(feedback>0)&(groups>=0)
    pairs=(groups[:,None]==groups[None,:])&valid[:,None]&valid[None,:]&(feedback[:,None]>feedback[None,:])
    if not pairs.any():return scores.sum()*0,0
    dif=scores[:,None]-scores[None,:]
    return F.relu(margin-dif[pairs]).mean(),int(pairs.sum())
