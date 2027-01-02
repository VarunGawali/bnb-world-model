"""Stage 5 feasibility: selection bias of matched down-child entity labels (training 1600-1639). PYTHONPATH=. python tools/stage5_label_bias.py"""
from bnb_wm.threads import limit; limit()
import numpy as np, json
from multiprocessing import get_context
import tools.stage4a2_checks as S
def job(seed):
    A,b,c,d,bits=S.load(seed); pairs=S.match(d,bits)
    md={t for (t,u,side,j) in pairs if side==1}
    out=[]
    for t in range(len(d["v"])):
        j=int(d["choice"][t]); q=int(np.flatnonzero(d["top"][t]==j)[0])
        for qq in range(3):
            jj=int(d["top"][t,qq])
            if jj<0: continue
            g=d["kid_graw"][t,qq,1]; cp=d["comp"][t,qq,1]
            out.append(dict(chosen=qq==q, matched=(qq==q and t in md), g=float(g), other=float(cp[1]/max(g,1e-9)), col=float((cp[2]+cp[3])/max(g,1e-9)),
                            depth=int(d["depth"][t]), nF=int(d["nF"][t]), rank=qq, traj=seed%2, tfrac=t/len(d["v"])))
    return out
if __name__ == '__main__':
  with get_context("spawn").Pool(4) as p: R=[x for r in p.map(job, list(range(1600,1640))) for x in r]
  def summ(X,nm):
      a=lambda k: np.array([x[k] for x in X],float)
      print(f"{nm:28s} n={len(X):7d} g med {np.median(a('g')):.3f} mean {a('g').mean():.3f} | other share {np.nanmedian(a('other')):.3f} col share {np.nanmedian(a('col')):.3f} | depth {np.median(a('depth')):.0f} nF {np.median(a('nF')):.0f} | A-3 rank0 {np.mean(a('rank')==0):.2f} | SB3-traj {np.mean(a('traj')):.2f} | late-search {np.mean(a('tfrac')>0.5):.2f}")
  summ(R,"all down children (top-3)")
  summ([x for x in R if x["chosen"]],"chosen-candidate down")
  summ([x for x in R if x["matched"]],"matched (entity labels)")
  summ([x for x in R if x["chosen"] and not x["matched"]],"chosen, unmatched")
  summ([x for x in R if not x["chosen"]],"non-chosen (aggregate only)")
