import numpy as np, sys
V,H,L=248320,2560,64
rec=4+4*(V+2+H+L+L)
def load(p):
    b=np.fromfile(p,dtype=np.uint8); n=len(b)//rec; b=b[:n*rec].reshape(n,rec)
    tok=b[:,:4].copy().view(np.int32)[:,0]; f=b[:,4:].copy().view(np.float32)
    return tok,f[:,:V],f[:,V:V+2],f[:,V+2:V+2+H],f[:,V+2+H:V+2+H+L]
def lsm(x):
    x=x.astype(np.float64); x=x-x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
ta,la,sa,ha,za=load(sys.argv[1]); tb,lb,sb,hb,zb=load(sys.argv[2]); n=min(len(ta),len(tb))
T=0.7
# a run with HARU_VOCAB gives the tokens it leaves out -1e30: both distributions are taken over the tokens it keeps
keep=(lb[:n]>-1e29).all(0)&(la[:n]>-1e29).all(0)
out=1-np.exp(lsm(la[:n]/T))[:,keep].sum(1)
la=la[:n][:,keep]; lb=lb[:n][:,keep]
pa=lsm(la/T); pb=lsm(lb/T)
kl=(np.exp(pa)*(pa-pb)).sum(1)
cos=lambda a,b:(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
top=(la[:n].argmax(1)==lb[:n].argmax(1)).mean()
if not keep.all(): print(f"  tokens compared {keep.sum()} of {len(keep)}; reference probability outside them: mean {out.mean():.5f} max {out.max():.4f}")
print(f"frames {n}  KLD(T=0.7) mean {kl.mean():.4f} median {np.median(kl):.4f} p90 {np.quantile(kl,.9):.4f} max {kl.max():.3f}  top1-agree {top*100:.1f}%  hidden cos {cos(ha[:n],hb[:n]).mean():.5f}  latent cos {cos(za[:n],zb[:n]).mean():.4f}  latent rel-err {np.linalg.norm(za[:n]-zb[:n])/np.linalg.norm(za[:n]):.4f}")
