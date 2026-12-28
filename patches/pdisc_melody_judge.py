# Recovered 2 Dec 2026, verbatim, from the 24 Aug 2026 build chat (the final version after its three fixes, as it ran
# in the "pdiscfen4" run: PDISC_STATE armed=True lambda=0.050 start=1, params=175105). Default-track amendment
# (Bible §16): melody judge ON at lambda 0.05 for clean-class voices. Enable: MELODY_JUDGE=1 in training/train_official.sh.
#!/usr/bin/env python3
"""C1 — THE MELODY JUDGE (prosody-curve discriminator), as an anchored patch.

Applied on the box by vb_boot (this file ships in the payload NAMED patch_pros.py,
which the frozen boot invokes if present). All inserts are guarded by
os.environ["PDISC"]=="1" — UNARMED, the training run is behaviourally identical.

Design (from the one written proposal + the record's laws):
 * a small Conv1d discriminator over stacked (F0, N) curve segments (~260 ms
   receptive field via k=21 stack) judges REAL curve shape vs the predictor's.
 * LSGAN: D trained real-vs-fake(detached); the generator term is ADDED to the
   existing g_loss — the smooth-L1 anchor STAYS (the law: never replace the
   objective, only bend it; the judge cannot push off-mean unboundedly).
 * dose small by default (PDISC_LAMBDA=0.05) — the critic's dose-curve lesson.
 * D lives OUTSIDE the model dict and is NEVER saved: checkpoints stay
   byte-compatible everywhere (phantom-load safety).
Usage:  python3 patch_pdisc.py TARGET_TREE      (idempotence guarded)
Self-test is external (selftest_pdisc.py) — py_compile + functional smoke.
"""
import os,sys,py_compile

SENT="KOMODO_PDISC_V1"
def die(m): print(f"PDISC_PATCH_FAIL: {m}",flush=True); sys.exit(1)
def rd(p): return open(p,encoding="utf-8").read()
def wr(p,s): open(p,"w",encoding="utf-8").write(s)

A_INIT="""    print('BERT', optimizer.optimizers['bert'])
    print('decoder', optimizer.optimizers['decoder'])"""

I_INIT=A_INIT+"""

    # ---- """+SENT+""": the melody judge --------------------------------------
    import os as _pd_os
    # ARMING: env is config-time-only in this pipeline (learned on pdiscfen3 —
    # the train process env carries NOTHING from TRAIN_ENVS). The cfg-step hook
    # therefore writes ~/pdisc.flag ("<lambda> <start>"); env kept as fallback.
    _PDISC=False; _PDISC_LAMBDA=0.05; _PDISC_START=1
    _pf=_pd_os.path.expanduser("~/pdisc.flag")
    if _pd_os.path.isfile(_pf):
        try:
            _v=open(_pf).read().split()
            _PDISC=True; _PDISC_LAMBDA=float(_v[0]); _PDISC_START=int(_v[1])
        except Exception as _e:
            raise RuntimeError("PDISC flag unreadable: %r"%_e)   # die over drift
    elif _pd_os.environ.get("PDISC","0")=="1":
        _PDISC=True
        _PDISC_LAMBDA=float(_pd_os.environ.get("PDISC_LAMBDA","0.05"))
        _PDISC_START=int(_pd_os.environ.get("PDISC_START","1"))
    # UNCONDITIONAL state print — silence must be impossible either way
    print("PDISC_STATE armed=%s lambda=%.3f start=%d"%(_PDISC,_PDISC_LAMBDA,_PDISC_START),flush=True)
    _pdisc_net=None; _pdisc_opt=None; _pdisc_steps=0
    if _PDISC:
        import torch.nn as _pdnn
        class _PDisc(_pdnn.Module):
            def __init__(s_):
                super().__init__()
                s_.net=_pdnn.Sequential(
                    _pdnn.Conv1d(2,64,21,padding=10), _pdnn.LeakyReLU(0.2),
                    _pdnn.Conv1d(64,64,21,stride=2,padding=10), _pdnn.LeakyReLU(0.2),
                    _pdnn.Conv1d(64,64,21,stride=2,padding=10), _pdnn.LeakyReLU(0.2),
                    _pdnn.Conv1d(64,1,3,padding=1))
            def forward(s_,x): return s_.net(x).mean(dim=(1,2))
        _pdisc_net=_PDisc().to(device)
        _pdisc_opt=torch.optim.AdamW(_pdisc_net.parameters(),lr=1e-4,betas=(0.5,0.99))
        print("PDISC_ARMED lambda=%.3f start_epoch=%d params=%d"
              %(_PDISC_LAMBDA,_PDISC_START,sum(p.numel() for p in _pdisc_net.parameters())),flush=True)
    def _pdisc_pack(f0,n):
        # (B,T) curves -> (B,2,T') fixed crop, normalised; None if too short
        T=min(f0.shape[-1],n.shape[-1])
        if T<96: return None
        L=min(192,T); st=0 if T==L else int(torch.randint(0,T-L,(1,)).item())
        x=torch.stack([f0[...,st:st+L]/100.0, n[...,st:st+L]],dim=1)
        return x
"""

A_LOSS="""            loss_F0_rec =  (F.smooth_l1_loss(F0_real, F0_fake)) / 10
            loss_norm_rec = F.smooth_l1_loss(N_real, N_fake)"""

I_LOSS=A_LOSS+"""

            # ---- PDISC: judge step + generator term (anchor loss above KEPT) ----
            _pdisc_g = 0.0
            if _PDISC and epoch >= _PDISC_START:
                _xr=_pdisc_pack(F0_real.detach(), N_real.detach())
                _xf=_pdisc_pack(F0_fake, N_fake)
                if _xr is not None and _xf is not None:
                    _pdisc_opt.zero_grad()
                    _dr=_pdisc_net(_xr); _df=_pdisc_net(_xf.detach())
                    _dl_=((_dr-1)**2).mean()+(_df**2).mean()
                    _dl_.backward(); _pdisc_opt.step()
                    _pdisc_g=((_pdisc_net(_xf)-1)**2).mean()
                    _pdisc_steps+=1
                    if _pdisc_steps % 50 == 0:
                        print("PDISC_ACTIVE steps=%d d_loss=%.3f g=%.3f"
                              %(_pdisc_steps,float(_dl_),float(_pdisc_g)),flush=True)
"""

A_SUM="""                     loss_params.lambda_sty * loss_sty + \\
                     loss_params.lambda_diff * loss_diff"""
I_SUM="""                     loss_params.lambda_sty * loss_sty + \\
                     loss_params.lambda_diff * loss_diff + \\
                     (_PDISC_LAMBDA * _pdisc_g if _PDISC else 0.0)"""

def apply(target):
    p=os.path.join(target,"train_second.py")
    if not os.path.isfile(p): die(f"{p} not found")
    s=rd(p)
    if SENT in s: print("PDISC already applied — skipping"); return
    for a,tag in ((A_INIT,"init"),(A_LOSS,"loss"),(A_SUM,"sum")):
        n=s.count(a)
        if n!=1: die(f"anchor '{tag}' matched {n}x (need exactly 1)")
    orig=s
    s=s.replace(A_INIT,I_INIT,1).replace(A_LOSS,I_LOSS,1).replace(A_SUM,I_SUM,1)
    wr(p,s)
    try:
        py_compile.compile(p,doraise=True)
    except Exception as e:
        wr(p,orig)                      # transactional: never leave a broken tree
        die(f"compile failed, original restored: {e}")
    print(f"PDISC_PATCH_OK {p}",flush=True)

if __name__=="__main__":
    apply(sys.argv[1] if len(sys.argv)>1 else os.path.expanduser("~/st2"))
