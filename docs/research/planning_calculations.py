"""Stage 01 planning calculations. Simulated and arithmetic only: uses no market data.

Supports the figures quoted in docs/research. Needs numpy and scipy.
Run: python docs/research/planning_calculations.py
"""
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(7)
print("A. Minimum detectable mean IC, one-sided, 80% power")
print("IC sd = sqrt(1/(Neff-1)+s2), s=0.05 true-IC time variation (assumption)")
for N in (50,100,500):
  for frac in (1.0,0.5):
    ne=N*frac; sd=np.sqrt(1/(ne-1)+.05**2)
    row=[]
    for lab,T in (("5y weekly",260),("8y weekly",416),("8y monthly",96)):
      for t in (1.645,3.0):
        row.append(f"{lab} t>{t}: {(t+norm.ppf(.8))*sd/np.sqrt(T):.4f}")
    print(f"N={N} Neff={ne:.0f} sd={sd:.3f} | "+" | ".join(row))
print("\nB. Expected best annualised Sharpe among K independent zero-skill trials")
g=0.5772156649
for yrs in (5,8):
  for K in (10,100,1000,10000):
    e=(1-g)*norm.ppf(1-1/K)+g*norm.ppf(1-1/(K*np.e)); print(f"{yrs}y K={K}: {e/np.sqrt(yrs):.2f}")
print("\nC. False rejection of zero-IC when 5-day labels sampled daily, nominal one-sided 5%")
T,N,R,h=1260,50,400,5
rej={"naive":0,"NW lag4":0,"NW lag10":0,"non-overlap":0}
for _ in range(R):
  r=rng.standard_normal((T+h,N)); 
  s=np.zeros((T,N)); s[0]=rng.standard_normal(N)
  e=rng.standard_normal((T,N))
  for t in range(1,T): s[t]=.98*s[t-1]+np.sqrt(1-.98**2)*e[t]   # persistent signal
  c=np.vstack([np.zeros(N),r.cumsum(0)]); y=c[1+h:T+1+h]-c[1:T+1]
  y=y[:T]; S=s[:len(y)]
  rk=lambda a:a.argsort(1).argsort(1).astype(float)
  a,b=rk(S),rk(y); a-=a.mean(1,keepdims=True); b-=b.mean(1,keepdims=True)
  ic=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
  def nw(x,L):
    d=x-x.mean(); n=len(x); v=d@d/n
    for l in range(1,L+1): v+=2*(1-l/(L+1))*(d[l:]@d[:-l]/n)
    return x.mean()/np.sqrt(v/n)
  rej["naive"]+=nw(ic,0)>1.645; rej["NW lag4"]+=nw(ic,4)>1.645; rej["NW lag10"]+=nw(ic,10)>1.645; rej["non-overlap"]+=nw(ic[::h],0)>1.645
print({k:round(v/R,3) for k,v in rej.items()}, f"MC s.e. ~{np.sqrt(.05*.95/R):.3f}")
print("\nD. Delivery cost, bps, ex-brokerage/DP")
stt=10;stamp=1.5;ex=.307;sebi=.01;gst=.18*(ex+sebi)
buy=stt+stamp+ex+sebi+gst; sell=stt+ex+sebi+gst
print(f"buy {buy:.2f} sell {sell:.2f} round trip {buy+sell:.2f}")
for slip in (0,5,10,20):
  rt=buy+sell+2*slip
  print(f"slippage {slip}/side RT {rt:.1f}bps; annual drag at one-way turnover per rebalance: "+", ".join(f"{lab} {to:.0%}: {rt/1e4*to*n:.1%}" for lab,n,to in (("weekly",52,.2),("weekly",52,.5),("monthly",12,.2),("monthly",12,.5))))

print("\nE. Proposed split, 80% power, one-sided 5%")
print("Paired difference assumes the two models' weekly ICs correlate at 0.7 (assumption)")
z=1.645+norm.ppf(.8)
for ne in (25,50,100,250):
  sd=np.sqrt(1/(ne-1)+.05**2); d=sd*np.sqrt(2*(1-.7))
  print(f"Neff={ne}: "+" | ".join(f"{lab} ({T}w) mean IC {z*sd/np.sqrt(T):.4f}, IC difference {z*d/np.sqrt(T):.4f}" for lab,T in (("OOS 2018-23",312),("holdout 2024-26",156))))
