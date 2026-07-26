#!/usr/bin/env python3
"""Token selection rules shared by PI0.5 label/MSE/online adapters.

Pure EMA version: alpha=0.6 temporal smoothing for V3Mix methods only.
All other methods and parameters unchanged from original.
"""
from __future__ import annotations
import math, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
try: import torch
except Exception: torch = None

from code_for_analysis.pi05_pruning.schema import Method, SelectorConfig
from causal_pruning.common.training_free_selectors import (
    VLAADPConfig,
    VLAADPState,
    VLAPrunerConfig,
    VLAPrunerState,
    vla_adp_select_mask,
    vla_pruner_select_mask,
)
from causal_pruning.common.vla_iap_selector import VLAIAPConfig, VLAIAPState, vla_iap_select_mask

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(OPENVLA_OFT) not in sys.path: sys.path.insert(0, str(OPENVLA_OFT))

# ── original utility functions (unchanged) ──
def normalize01(x): x=np.nan_to_num(np.asarray(x,dtype=np.float32).reshape(-1),nan=0.0,posinf=0.0,neginf=0.0); lo,hi=float(x.min()),float(x.max()); return np.zeros_like(x,dtype=np.float32) if hi-lo<1e-8 else ((x-lo)/(hi-lo)).astype(np.float32)
def grid_positions(n): h=max(1,int(round(math.sqrt(max(n,1))))); w=max(1,int(math.ceil(n/h))); rows=np.arange(n,dtype=np.int64)//w; cols=np.arange(n,dtype=np.int64)%w; return np.stack([rows/max(h-1,1),cols/max(w-1,1)],axis=-1).astype(np.float32)
def view_metadata(view_lengths): pos,cam=[],[]; [pos.append(grid_positions(int(n))) or cam.append(np.full((int(n),),view_id,dtype=np.int64)) for view_id,n in enumerate(view_lengths)]; return np.concatenate(pos,axis=0),np.concatenate(cam,axis=0)
def valid_view_metadata(view_lengths,valid_token_mask):
    positions,cam_ids=view_metadata(view_lengths)
    valid=np.ones(int(sum(view_lengths)),dtype=bool)
    if valid_token_mask is not None:
        candidate=np.asarray(valid_token_mask,dtype=bool).reshape(-1)
        if candidate.size==valid.size: valid=candidate
    return positions,cam_ids,valid
def target_keep_count(n,prune_rate): return max(1,min(int(n),int(round(int(n)*(1.0-float(prune_rate))))))
def topk_mask(scores,k):
    scores=np.asarray(scores,dtype=np.float32).reshape(-1)
    k=max(0,min(int(k),int(scores.size)))
    mask=np.zeros(scores.size,dtype=bool)
    if k<=0: return mask
    if k>=scores.size: mask[:]=True; return mask
    idx=np.argpartition(-scores,k-1)[:k]; mask[idx]=True; return mask
def topk_mask_valid(scores,k,valid):
    scores=np.asarray(scores,dtype=np.float32).reshape(-1); valid=np.asarray(valid,dtype=bool).reshape(-1)
    out=np.zeros(scores.size,dtype=bool); idx=np.where(valid)[0]
    if idx.size==0: return out
    keep=topk_mask(scores[idx],min(int(k),int(idx.size)))
    out[idx[keep]]=True; return out
def per_view_topk(scores,cam_ids,prune_rate):
    scores=np.asarray(scores,dtype=np.float32).reshape(-1); cam_ids=np.asarray(cam_ids).reshape(-1)
    out=np.zeros(scores.size,dtype=bool)
    for cam in sorted(set(cam_ids.tolist())):
        idx=np.where(cam_ids==cam)[0]; k=target_keep_count(idx.size,prune_rate); out[idx]=topk_mask(scores[idx],k)
    return out
def per_view_topk_valid(scores,cam_ids,prune_rate,valid):
    scores=np.asarray(scores,dtype=np.float32).reshape(-1); cam_ids=np.asarray(cam_ids).reshape(-1)
    valid=np.asarray(valid,dtype=bool).reshape(-1); out=np.zeros(scores.size,dtype=bool)
    for cam in sorted(set(cam_ids[valid].tolist())):
        idx=np.where((cam_ids==cam)&valid)[0]; k=target_keep_count(idx.size,prune_rate); out[idx]=topk_mask(scores[idx],k)
    return out
def bounded_view_topk(scores,cam_ids,prune_rate,min_share,max_share): scores=normalize01(scores); cam_ids=np.asarray(cam_ids).reshape(-1); n=scores.size; total_k=target_keep_count(n,prune_rate); cams=sorted(set(cam_ids.tolist())); return topk_mask(scores,total_k) if not cams else _bounded(scores,cam_ids,total_k,min_share,max_share,cams,n)
def _bounded(scores,cam_ids,total_k,min_share,max_share,cams,n):
    mass=np.asarray([float(scores[cam_ids==c].sum()) for c in cams],dtype=np.float64)
    if float(mass.sum())<=1e-8: mass[:]=1.0
    shares=mass/mass.sum(); shares=np.clip(shares,float(min_share),float(max_share))
    shares=shares/shares.sum(); budgets=np.floor(shares*total_k).astype(np.int64)
    budgets=np.maximum(1,budgets)
    while int(budgets.sum())>total_k:
        j=int(np.argmax(budgets))
        if budgets[j]>1: budgets[j]-=1
        else: break
    while int(budgets.sum())<total_k: budgets[int(np.argmax(shares))]+=1
    out=np.zeros(n,dtype=bool)
    for c,k in zip(cams,budgets.tolist()):
        idx=np.where(cam_ids==c)[0]; out[idx]=topk_mask(scores[idx],int(k))
    return out
def bounded_view_topk_valid(scores,cam_ids,prune_rate,min_share,max_share,valid):
    scores=normalize01(scores); cam_ids=np.asarray(cam_ids).reshape(-1)
    valid=np.asarray(valid,dtype=bool).reshape(-1); n_valid=int(valid.sum())
    out=np.zeros(scores.size,dtype=bool)
    if n_valid<=0: return out
    total_k=target_keep_count(n_valid,prune_rate)
    cams=sorted(set(cam_ids[valid].tolist()))
    if not cams: return topk_mask_valid(scores,total_k,valid)
    mass=np.asarray([float(scores[(cam_ids==c)&valid].sum()) for c in cams],dtype=np.float64)
    if float(mass.sum())<=1e-8: mass[:]=1.0
    shares=mass/mass.sum(); shares=np.clip(shares,float(min_share),float(max_share))
    shares=shares/shares.sum(); budgets=np.floor(shares*total_k).astype(np.int64)
    budgets=np.maximum(1,budgets)
    max_per_cam=np.asarray([int(((cam_ids==c)&valid).sum()) for c in cams],dtype=np.int64)
    budgets=np.minimum(budgets,max_per_cam)
    while int(budgets.sum())>total_k:
        candidates=np.where(budgets>1)[0]
        if candidates.size==0: break
        j=int(candidates[np.argmax(budgets[candidates])]); budgets[j]-=1
    while int(budgets.sum())<total_k:
        candidates=np.where(budgets<max_per_cam)[0]
        if candidates.size==0: break
        j=int(candidates[np.argmax(shares[candidates])]); budgets[j]+=1
    for cam,k in zip(cams,budgets.tolist()):
        idx=np.where((cam_ids==cam)&valid)[0]; out[idx]=topk_mask(scores[idx],int(k))
    return out
def exact_view_bounded_topk(scores, k, cam_ids, min_share=0.0, max_share=1.0):
    scores=np.asarray(scores,dtype=np.float32).reshape(-1); cam_ids=np.asarray(cam_ids).reshape(-1)
    n=scores.size; k=max(0,min(int(k),n)); out=np.zeros(n,dtype=bool)
    if k<=0: return out
    cams=sorted(set(cam_ids.tolist()))
    if len(cams)<=1 or (float(min_share)<=0.0 and float(max_share)>=1.0):
        return topk_mask(scores,k)
    groups={c:np.where(cam_ids==c)[0] for c in cams}
    floors={c:min(groups[c].size,int(np.floor(k*float(min_share)))) for c in cams}
    caps={c:min(groups[c].size,max(floors[c],int(np.ceil(k*float(max_share))))) for c in cams}
    if sum(floors.values())>k: floors={c:0 for c in cams}
    if sum(caps.values())<k: caps={c:groups[c].size for c in cams}
    selected=[]; counts={c:0 for c in cams}
    for c in cams:
        idx=groups[c]; kk=min(idx.size,floors[c])
        if kk>0:
            loc=idx[np.argpartition(-scores[idx],kk-1)[:kk]]
            selected.extend([int(x) for x in loc.tolist()]); counts[c]=int(kk)
    selected_set=set(selected)
    for token_idx in np.argsort(-scores).tolist():
        if len(selected_set)>=k: break
        if token_idx in selected_set: continue
        c=int(cam_ids[token_idx])
        if counts.get(c,0)>=caps.get(c,0): continue
        selected_set.add(int(token_idx)); counts[c]=counts.get(c,0)+1
    if len(selected_set)<k:
        for token_idx in np.argsort(-scores).tolist():
            if token_idx not in selected_set:
                selected_set.add(int(token_idx))
                if len(selected_set)>=k: break
    chosen=np.fromiter(selected_set,dtype=np.int64)
    if chosen.size>k: chosen=chosen[np.argpartition(-scores[chosen],k-1)[:k]]
    out[chosen]=True
    return out
def per_view_adaptive_topk_valid(scores,cam_ids,prune_rate,min_share,max_share,valid):
    """Per-view-first adaptive selection on valid PI0.5 visual tokens only."""
    scores=np.asarray(scores,dtype=np.float32).reshape(-1); cam_ids=np.asarray(cam_ids).reshape(-1)
    valid=np.asarray(valid,dtype=bool).reshape(-1); out=np.zeros(scores.size,dtype=bool)
    n_valid=int(valid.sum())
    if n_valid<=0: return out
    total_k=target_keep_count(n_valid,prune_rate)
    cams=sorted(set(cam_ids[valid].tolist()))
    if not cams: return topk_mask_valid(scores,total_k,valid)
    floors=[]; caps=[]; masses=[]; sizes=[]
    for cam in cams:
        idx=np.where((cam_ids==cam)&valid)[0]; sizes.append(int(idx.size))
        floors.append(min(int(idx.size),int(np.floor(total_k*float(min_share)))))
        caps.append(min(int(idx.size),max(int(np.floor(total_k*float(min_share))),int(np.ceil(total_k*float(max_share))))))
        local=normalize01(scores[idx])
        k0=target_keep_count(int(idx.size),prune_rate)
        keep=np.flatnonzero(topk_mask(local,k0))
        masses.append(float(local[keep].sum())+1e-6)
    floors=np.asarray(floors,dtype=np.int64); caps=np.asarray(caps,dtype=np.int64); sizes=np.asarray(sizes,dtype=np.int64)
    if int(floors.sum())>total_k:
        base=total_k//max(1,len(cams)); rem=total_k-base*len(cams)
        floors=np.minimum(sizes,base); caps=sizes.copy()
        order=np.argsort([-m for m in masses])
        for j in order[:rem]:
            if floors[j]<sizes[j]: floors[j]+=1
    if int(caps.sum())<total_k: caps=sizes.copy()
    mass=np.asarray(masses,dtype=np.float64)
    if float(mass.sum())<=1e-8: mass[:]=1.0
    raw=mass/mass.sum()*total_k
    budgets=np.maximum(floors,np.minimum(caps,np.floor(raw).astype(np.int64)))
    while int(budgets.sum())>total_k:
        candidates=np.where(budgets>floors)[0]
        if candidates.size==0: break
        j=int(candidates[np.argmax(budgets[candidates]-raw[candidates])]); budgets[j]-=1
    while int(budgets.sum())<total_k:
        candidates=np.where(budgets<caps)[0]
        if candidates.size==0: break
        j=int(candidates[np.argmax(raw[candidates]-budgets[candidates])]); budgets[j]+=1
    for cam,k in zip(cams,budgets.tolist()):
        idx=np.where((cam_ids==cam)&valid)[0]; out[idx]=topk_mask(scores[idx],int(k))
    if int(out.sum())!=total_k:
        fixed=normalize01(scores).copy(); fixed[out]+=10.0; out=topk_mask_valid(fixed,total_k,valid)
    return out
def spatial_redundancy_scores(scores,positions,lambda_redundancy): scores=normalize01(scores); positions=np.asarray(positions,dtype=np.float32); return scores if positions.shape[0]!=scores.size else scores+float(lambda_redundancy)*normalize01(1.0-np.linalg.norm(positions-0.5,axis=-1)/np.sqrt(0.5))
def random_scores(n,seed): return np.random.default_rng(int(seed)).random(int(n),dtype=np.float32)

@dataclass
class SelectorInputs:
    token_features: np.ndarray; view_lengths: list[int]; valid_token_mask: np.ndarray|None=None; instruction_embedding: np.ndarray|None=None; state: np.ndarray|None=None; teacher_scores: np.ndarray|None=None; action_attn_scores: np.ndarray|None=None; text_attn_scores: np.ndarray|None=None; semantic_scores: np.ndarray|None=None; images: tuple[np.ndarray,...]|None=None; frame_index: int=0

class GateScorer:
    def __init__(self,checkpoint,device="cuda"):
        if torch is None: raise RuntimeError("PyTorch required")
        from code_for_analysis.pi05_pruning.gate_aligned import load_pi05_gate_checkpoint
        self.model,ckpt=load_pi05_gate_checkpoint(checkpoint,device=device); self.device=torch.device(device); self.config=self.model.config
    @torch.no_grad()
    def __call__(self,x):
        feat=torch.as_tensor(x.token_features,dtype=torch.float32,device=self.device)
        if feat.dim()==2: feat=feat.unsqueeze(0)
        vl=[int(v) for v in x.view_lengths]; pos_np,cam_np=view_metadata(vl); pos=torch.as_tensor(pos_np,dtype=torch.float32,device=self.device).unsqueeze(0); cam=torch.as_tensor(cam_np,dtype=torch.long,device=self.device).unsqueeze(0)
        instr=feat.mean(dim=1) if x.instruction_embedding is None else torch.as_tensor(x.instruction_embedding,dtype=torch.float32,device=self.device)
        if instr.dim()==1: instr=instr.unsqueeze(0)
        state=None
        if x.state is not None: state=torch.as_tensor(x.state,dtype=torch.float32,device=self.device)
        if state is not None and state.dim()==1: state=state.unsqueeze(0)
        # Keep the full proprio vector. Pi05Gate pads or truncates to its
        # configured proprio_dim, so Franka can retain the gripper dimension.
        logits=self.model(feat,pos.expand(feat.shape[0],-1,-1),cam.expand(feat.shape[0],-1),instr,state)
        return logits[0].detach().float().cpu().numpy()

class RiskScorer:
    def __init__(self,checkpoint,device="cuda"):
        if torch is None: raise RuntimeError("PyTorch required")
        from causal_pruning.common.risk import load_risk_head
        self.model,self.ckpt=load_risk_head(checkpoint,device=device); self.model.eval(); self.device=torch.device(device)
    @torch.no_grad()
    def __call__(self,scores,x,base_mask):
        from causal_pruning.common.risk import EvidenceRiskConfig,risk_feature_dict,risk_feature_vector
        positions,cam_ids=view_metadata([int(v) for v in x.view_lengths]); feat=torch.as_tensor(x.token_features,dtype=torch.float32); features=risk_feature_dict(scores,base_mask,cam_ids,positions,semantic_scores=x.semantic_scores if x.semantic_scores is not None else x.text_attn_scores,token_features=feat,config=EvidenceRiskConfig()); vec=risk_feature_vector(features).to(self.device).unsqueeze(0); pred=self.model(vec)[0].detach().float().cpu().numpy()
        return {"alpha_redundancy":float(pred[0]),"alpha_view":float(pred[1]),"alpha_semantic":float(pred[2])}

class Pi05Selector:
    def __init__(self,config,device="cuda"):
        self.config=config; self.device=device; self._gate=None; self._risk=None; self._iap_prev=None; self._iap_prev2=None; self._iap_motion=None
        self._openvla_iap_state=VLAIAPState(); self._openvla_iap_instruction=None; self._openvla_adp_state=VLAADPState(); self._openvla_adp_instruction=None
        self._vla_pruner_state=VLAPrunerState(); self._vla_pruner_instruction=None
        self._adp_prev_feat=None; self._adp_prev_proprio=None; self._specprune_prev_feat=None; self._specprune_prev_proprio=None; self._specprune_global_scores=None; self._specprune_instruction=None
        # Temporal EMA for long-horizon stability
        self._gate_score_ema: np.ndarray | None = None
        if config.gate_checkpoint: self._gate=GateScorer(config.gate_checkpoint,device=device)
        if config.risk_checkpoint: self._risk=RiskScorer(config.risk_checkpoint,device=device)

    def _score(self,x):
        n=int(sum(x.view_lengths)); method=self.config.method
        if method in {Method.OURS_GATE_V1,Method.OURS_V3MIX_GUARDED,Method.OURS_V3MIX_RISK}:
            if self._gate is None:
                if x.teacher_scores is not None: return normalize01(x.teacher_scores)[:n]
                raise RuntimeError(f"{method.value} requires gate_checkpoint")
            return normalize01(self._gate(x))[:n]
        if method==Method.VLA_IAP: return self._iap_scores(x)
        if method in {Method.FASTV_PRELLM, Method.FASTV_LAYER}:
            if x.action_attn_scores is not None: return normalize01(x.action_attn_scores)[:n]
            raise RuntimeError("FastV requires genuine shallow-layer attention")
        if method==Method.ACTION_ATTN:
            if x.action_attn_scores is not None: return normalize01(x.action_attn_scores)[:n]
            raise RuntimeError("Action-attention baseline requires genuine Gemma action attention")
        if method==Method.TEXT_ATTN:
            if x.text_attn_scores is not None: return normalize01(x.text_attn_scores)[:n]
            raise RuntimeError("Text-attention baseline requires genuine Gemma text attention")
        if method==Method.SPECPRUNE_VLA:
            if x.text_attn_scores is not None:
                return normalize01(x.text_attn_scores)[:n]
            fn=np.linalg.norm(x.token_features,axis=-1).astype(np.float32)
            return normalize01(fn)[:n]
        if method in {Method.VLA_ADP,Method.VLA_PRUNER_PRELLM,Method.VLA_PRUNER_LAYER,Method.VLA_CACHE_PRELLM,Method.VLA_CACHE_KV}:
            fn=np.linalg.norm(x.token_features,axis=-1).astype(np.float32); spec=normalize01(fn)[:n]
            if x.semantic_scores is not None: spec=normalize01(0.5*spec+0.5*normalize01(x.semantic_scores)[:n])
            return spec
        if method==Method.RANDOM: return random_scores(n,self.config.seed+int(x.frame_index)*1009)
        raise RuntimeError(f"{method.value} requires dedicated layer/KV adapter")

    # ── IAP/ADP/SpecPrune methods (unchanged from original) ──
    def _iap_scores(self,x):
        n=int(sum(x.view_lengths))
        if x.semantic_scores is not None:
            return normalize01(x.semantic_scores)[:n]
        instr=np.asarray(
            x.instruction_embedding if x.instruction_embedding is not None else np.zeros(x.token_features.shape[-1],dtype=np.float32),
            dtype=np.float32,
        )
        feat=np.asarray(x.token_features,dtype=np.float32)
        denom=np.maximum(np.linalg.norm(feat,axis=-1)*max(float(np.linalg.norm(instr)),1e-8),1e-8)
        return normalize01((feat@instr)/denom)[:n]

    def _active_images(self,x,valid):
        images=[]; start=0
        raw_images=list(x.images or [])
        for view_id,length in enumerate([int(v) for v in x.view_lengths]):
            end=start+length
            if bool(np.asarray(valid[start:end],dtype=bool).any()) and view_id<len(raw_images):
                images.append(np.asarray(raw_images[view_id]))
            start=end
        return images if images else raw_images

    def _select_iap_openvla(self,x):
        import torch as _torch
        positions,cam_ids,valid=valid_view_metadata([int(v) for v in x.view_lengths],x.valid_token_mask)
        valid_idx=np.flatnonzero(valid); n=int(sum(x.view_lengths)); out=np.zeros(n,dtype=bool)
        if valid_idx.size==0: return out
        instr=np.asarray(
            x.instruction_embedding if x.instruction_embedding is not None else np.zeros(x.token_features.shape[-1],dtype=np.float32),
            dtype=np.float32,
        )
        sig=instr.tobytes()
        reset=sig!=self._openvla_iap_instruction
        if reset: self._openvla_iap_instruction=sig
        projected=_torch.as_tensor(np.asarray(x.token_features[valid],dtype=np.float32)).unsqueeze(0)
        instr_t=_torch.as_tensor(instr,dtype=_torch.float32).unsqueeze(0)
        local_cam=np.asarray(cam_ids[valid],dtype=np.int64)
        cfg=VLAIAPConfig(
            min_view_share=float(self.config.extra.get("min_view_share",0.15)),
            max_view_share=float(self.config.extra.get("max_view_share",0.85)),
        )
        local_mask,info=vla_iap_select_mask(
            projected_vision=projected,
            instr_embed=instr_t,
            images=self._active_images(x,valid),
            keep_ratio=1.0-float(self.config.prune_rate),
            cam_ids=local_cam,
            state=self._openvla_iap_state,
            reset=reset,
            config=cfg,
        )
        out[valid_idx]=np.asarray(local_mask,dtype=bool)
        self._iap_last=info
        return out

    def _select_adp_openvla(self,x):
        import torch as _torch
        positions,cam_ids,valid=valid_view_metadata([int(v) for v in x.view_lengths],x.valid_token_mask)
        valid_idx=np.flatnonzero(valid); n=int(sum(x.view_lengths)); out=np.zeros(n,dtype=bool)
        if valid_idx.size==0: return out
        instr=np.asarray(
            x.instruction_embedding if x.instruction_embedding is not None else np.zeros(x.token_features.shape[-1],dtype=np.float32),
            dtype=np.float32,
        )
        sig=instr.tobytes()
        reset=sig!=self._openvla_adp_instruction
        if reset: self._openvla_adp_instruction=sig
        projected=_torch.as_tensor(np.asarray(x.token_features[valid],dtype=np.float32)).unsqueeze(0)
        instr_t=_torch.as_tensor(instr,dtype=_torch.float32).unsqueeze(0)
        local_cam=np.asarray(cam_ids[valid],dtype=np.int64)
        cfg=VLAADPConfig(
            min_view_share=float(self.config.extra.get("min_view_share",0.0)),
            max_view_share=float(self.config.extra.get("max_view_share",1.0)),
        )
        local_mask,info=vla_adp_select_mask(
            projected_vision=projected,
            instr_embed=instr_t,
            proprio=None if x.state is None else np.asarray(x.state,dtype=np.float32),
            keep_ratio=1.0-float(self.config.prune_rate),
            cam_ids=local_cam,
            state=self._openvla_adp_state,
            reset=reset,
            config=cfg,
        )
        out[valid_idx]=np.asarray(local_mask,dtype=bool)
        self._adp_last=info
        return out
    @staticmethod
    def _edge_patches(image,patches):
        image=np.asarray(image,dtype=np.float32)
        if image.ndim==4: image=image[0]
        if image.ndim==3: image=image.mean(axis=-1)
        if image.ndim!=2: return np.zeros(patches,dtype=np.float32)
        gx,gy=np.zeros_like(image),np.zeros_like(image); gx[:,1:-1]=image[:,2:]-image[:,:-2]; gy[1:-1,:]=image[2:,:]-image[:-2,:]; magnitude=np.sqrt(gx*gx+gy*gy); side=int(round(math.sqrt(patches)))
        return np.full(patches,float(magnitude.mean()),dtype=np.float32) if side*side!=patches else np.asarray([magnitude[np.ix_(r,c)].mean() for r in np.array_split(np.arange(magnitude.shape[0]),side) for c in np.array_split(np.arange(magnitude.shape[1]),side)],dtype=np.float32)

    def select_visual_mask(self,x):
        n=int(sum(x.view_lengths))
        if self.config.method==Method.FULL or self.config.prune_rate<=0:
            _,_,valid=valid_view_metadata([int(v) for v in x.view_lengths],x.valid_token_mask); return valid
        positions,cam_ids,valid=valid_view_metadata([int(v) for v in x.view_lengths],x.valid_token_mask)
        if self.config.method==Method.VLA_IAP: return self._select_iap_openvla(x)
        if self.config.method==Method.VLA_ADP: return self._select_adp_openvla(x)
        if self.config.method in {Method.VLA_PRUNER_PRELLM, Method.VLA_PRUNER_LAYER}: return self._select_vla_pruner(x,n,valid,cam_ids)
        if self.config.method==Method.SPECPRUNE_VLA: return self._select_specprune(x,self._score(x),n,valid,cam_ids,positions)
        scores=self._score(x)
        if self.config.method in {Method.FASTV_PRELLM,Method.FASTV_LAYER}:
            # FastV is a single-image VLM method.  A direct global top-k over
            # PI0.5's two valid LIBERO views collapses almost all kept tokens
            # into one camera because cross-view attention magnitudes are not
            # calibrated.  The clean multi-view adaptation is to apply the same
            # FastV attention criterion independently inside each valid camera
            # and then concatenate the selected visual tokens.  This does not
            # use any learned Gate/RiskHead/safeguard signal.
            return per_view_topk_valid(scores,cam_ids,self.config.prune_rate,valid)
        if self.config.enable_guard or self.config.method in {Method.OURS_V3MIX_GUARDED,Method.OURS_V3MIX_RISK}:
            min_share=float(self.config.view_min_budget_share); max_share=float(self.config.view_max_budget_share); lambda_redundancy=float(self.config.lambda_redundancy)
            import os; _env_sem=os.environ.get("GATE_SEMANTIC",""); semantic_anchor_ratio=float(_env_sem) if _env_sem else float(self.config.semantic_anchor_ratio)
            if self.config.enable_risk and self._risk is not None:
                base_mask=per_view_topk_valid(scores,cam_ids,self.config.prune_rate,valid); risk=self._risk(scores,x,base_mask); lambda_redundancy*=0.5+risk["alpha_redundancy"]; semantic_anchor_ratio*=0.5+risk["alpha_semantic"]; view_alpha=risk["alpha_view"]; min_share=min(0.48,min_share+0.08*view_alpha); max_share=max(0.52,max_share-0.08*view_alpha)
            if self.config.semantic_anchor_ratio>0 and x.semantic_scores is not None: sem=normalize01(x.semantic_scores)[:n]; scores=normalize01(scores)+semantic_anchor_ratio*sem
            scores=spatial_redundancy_scores(scores,positions,lambda_redundancy)
            if str(self.config.extra.get("base_budget_policy","per_view_adaptive"))=="view_adaptive":
                return bounded_view_topk_valid(scores,cam_ids,self.config.prune_rate,min_share,max_share,valid)
            if str(self.config.extra.get("base_budget_policy","per_view_adaptive"))=="global_topk":
                idx=np.flatnonzero(valid); keep_count=target_keep_count(int(idx.size),self.config.prune_rate); chosen=idx[np.argsort(-scores[idx],kind="stable")[:keep_count]]; out=np.zeros(valid.size,dtype=bool); out[chosen]=True; return out
            return per_view_adaptive_topk_valid(scores,cam_ids,self.config.prune_rate,min_share,max_share,valid)
        if str(self.config.extra.get("base_budget_policy","per_view_adaptive"))=="global_topk":
            idx=np.flatnonzero(valid); keep_count=target_keep_count(int(idx.size),self.config.prune_rate); chosen=idx[np.argsort(-scores[idx],kind="stable")[:keep_count]]; out=np.zeros(valid.size,dtype=bool); out[chosen]=True; return out
        return per_view_topk_valid(scores,cam_ids,self.config.prune_rate,valid)

    def _select_vla_pruner(self, x, n, valid, cam_ids):
        """VLA-Pruner-style semantic/action-history selector with true prefix deletion.

        The official method prunes inside the backbone after collecting
        action-to-vision attention.  PI0.5's stable path uses the same scoring
        idea at the prefix boundary, then physically gathers the selected visual
        tokens before building the prefix KV cache.
        """
        import torch as _torch
        valid_idx = np.flatnonzero(valid)
        out = np.zeros(n, dtype=bool)
        if valid_idx.size == 0:
            return out
        instr = np.asarray(
            x.instruction_embedding if x.instruction_embedding is not None else np.zeros(x.token_features.shape[-1], dtype=np.float32),
            dtype=np.float32,
        )
        sig = instr.tobytes()
        reset = sig != self._vla_pruner_instruction
        if reset:
            self._vla_pruner_instruction = sig
        projected = _torch.as_tensor(np.asarray(x.token_features[valid], dtype=np.float32)).unsqueeze(0)
        instr_t = _torch.as_tensor(instr, dtype=_torch.float32).unsqueeze(0)
        local_cam = np.asarray(cam_ids[valid], dtype=np.int64)
        # For the official layer-pruning reproduction, use the real shallow
        # Gemma attention score collected at the trigger layer as VLA-Pruner's
        # action-side signal.  The older PI0.5 proxy used feature norms here,
        # which is intentionally avoided for clean baseline runs.
        if x.action_attn_scores is not None:
            cur_action = normalize01(np.asarray(x.action_attn_scores, dtype=np.float32).reshape(-1)[valid])
            if self._vla_pruner_state.action_proxy_scores is None or self._vla_pruner_state.action_proxy_scores.size != cur_action.size:
                self._vla_pruner_state.action_proxy_scores = cur_action
            else:
                gamma = float(self.config.extra.get("temporal_gamma", 0.80))
                self._vla_pruner_state.action_proxy_scores = normalize01(
                    gamma * self._vla_pruner_state.action_proxy_scores + (1.0 - gamma) * cur_action
                )
        cfg = VLAPrunerConfig(
            temporal_gamma=0.80,
            semantic_weight=0.55,
            action_weight=0.45,
            candidate_ratio=float(self.config.extra.get("candidate_ratio", 2.0)),
            lambda_redundancy=float(self.config.extra.get("lambda_redundancy", 0.0)),
            min_view_share=float(self.config.extra.get("min_view_share", 0.0)),
            max_view_share=float(self.config.extra.get("max_view_share", 1.0)),
        )
        local_mask, info = vla_pruner_select_mask(
            projected_vision=projected,
            instr_embed=instr_t,
            keep_ratio=1.0 - float(self.config.prune_rate),
            cam_ids=local_cam,
            state=self._vla_pruner_state,
            reset=reset,
            config=cfg,
        )
        out[valid_idx] = local_mask
        self._vla_pruner_last = info
        return out

    @staticmethod
    def _feature_dynamic_scores(cur: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
        cur = np.asarray(cur, dtype=np.float32)
        if prev is None or np.asarray(prev).shape != cur.shape:
            return np.zeros(cur.shape[0], dtype=np.float32)
        prev = np.asarray(prev, dtype=np.float32)
        c = cur / np.maximum(np.linalg.norm(cur, axis=-1, keepdims=True), 1e-6)
        p = prev / np.maximum(np.linalg.norm(prev, axis=-1, keepdims=True), 1e-6)
        return normalize01(1.0 - np.sum(c * p, axis=-1))

    @staticmethod
    def _proprio_speed(cur: np.ndarray | None, prev: np.ndarray | None) -> float:
        if cur is None or prev is None:
            return 0.0
        a = np.asarray(cur, dtype=np.float32).reshape(-1)
        b = np.asarray(prev, dtype=np.float32).reshape(-1)
        m = min(a.size, b.size)
        if m <= 0:
            return 0.0
        return float(np.linalg.norm(a[:m] - b[:m]) / np.sqrt(m))

    def _select_specprune(self, x, scores, n, valid, cam_ids, positions):
        """SpecPrune-VLA paper-style pre-LLM approximation for PI0.5.

        It keeps the paper signals that are available without an unstable
        shape-changing scanned Gemma path: global history, current local
        attention/semantic evidence, dynamic frame-change evidence, geometry
        evidence, and action-speed control.  It deliberately avoids the old
        project MMR/min-redundancy routine that was marked invalid.
        """
        valid_idx = np.flatnonzero(valid)
        out = np.zeros(n, dtype=bool)
        if valid_idx.size == 0:
            return out
        local = normalize01(scores[valid])
        dyn = self._feature_dynamic_scores(np.asarray(x.token_features[valid], dtype=np.float32), self._specprune_prev_feat)
        geo = normalize01(1.0 - np.linalg.norm(np.asarray(positions[valid], dtype=np.float32) - 0.5, axis=-1) / np.sqrt(0.5))
        if self._specprune_global_scores is None or self._specprune_global_scores.size != valid_idx.size:
            global_scores = local.copy()
        else:
            global_scores = normalize01(self._specprune_global_scores)
        proprio = None if x.state is None else np.asarray(x.state, dtype=np.float32)
        speed = self._proprio_speed(proprio, self._specprune_prev_proprio)
        ctrl = 1.0 / (1.0 + np.exp(-20.0 * (speed - 0.03)))
        # Stable/slow frames lean on global history; active manipulation leans
        # on local + dynamic evidence. Geometry is a light structural prior.
        gw = 0.45 * (1.0 - 0.5 * ctrl)
        lw = 0.40 * (0.75 + 0.5 * ctrl)
        dw = 0.15 * (0.75 + 0.5 * ctrl)
        score = normalize01(gw * global_scores + lw * local + dw * dyn + 0.05 * geo)
        k = target_keep_count(int(valid_idx.size), float(self.config.prune_rate))
        local_cam = np.asarray(cam_ids[valid], dtype=np.int64)
        local_mask = exact_view_bounded_topk(
            score,
            k,
            local_cam,
            min_share=float(self.config.extra.get("min_view_share", 0.0)),
            max_share=float(self.config.extra.get("max_view_share", 1.0)),
        )
        out[valid_idx] = local_mask
        self._specprune_global_scores = normalize01(0.85 * global_scores + 0.15 * local)
        self._specprune_prev_feat = np.asarray(x.token_features[valid], dtype=np.float32).copy()
        self._specprune_prev_proprio = None if proprio is None else proprio.reshape(-1).copy()
        self._specprune_last = {
            "mode": "specprune_vla_pi05_prellm",
            "kept_tokens": int(local_mask.sum()),
            "target_keep_tokens": int(k),
            "controller": float(ctrl),
            "proprio_speed": float(speed),
            "global_weight_effective": float(gw),
            "local_weight_effective": float(lw),
            "dynamic_weight_effective": float(dw),
            "mmr_redundancy": 0.0,
        }
        return out
