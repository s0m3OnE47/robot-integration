"""Reduce timing-only traces. No CAN device, motor data or special packages needed."""
from pathlib import Path
import csv,gzip,math,collections
def pct(x,p):
 return round(sorted(x)[math.ceil(len(x)*p)-1]/1e6,4)
base=Path(__file__).resolve().parent
def reduce():
 rates=collections.defaultdict(list)
 with gzip.open(base/'hardware.csv.gz','rt') as stream:
  rows=csv.reader(stream);assert next(rows)==['hz','trial','round','channel','motor','sent_ns','read_ns']
  for row in rows:
   hz,*r=map(int,row)
   rates[hz].append(r)
 assert set(rates)=={10,50,100,250}
 out=[]
 for hz,rows in sorted(rates.items()):
  T=10**9//hz
  times,late,gaps,first,last,prev=[],[],[],{}, {},{}
  keys=set()
  for rep,i,c,j,s,r in rows:
   k=rep,i,c,j
   assert rep in (1,2,3) and 0<=i<10*hz
   assert k not in keys and r>=s and c in (0,1) and 1<=j<=8
   keys.add(k)
   times.append(r-s)
   if r-s>T: late.append((c,j))
   first[rep,i]=min(s,first.get((rep,i),s))
   last[rep,i]=max(r,last.get((rep,i),r))
   if (rep,c,j) in prev:gaps.append(abs(r-prev[rep,c,j]-T))
   prev[rep,c,j]=r
  spans=[last[k]-first[k] for k in first]
  assert len(rows)==len(first)*16==hz*30*16
  for (rep,i),s in first.items():
   if i>0: assert s>=last[rep,i-1]
  hz_avg=sum((10*hz-1)*1e9/(first[rep,10*hz-1]-first[rep,0]) for rep in (1,2,3))/3
  out.append(dict(target_hz=hz,mean_hz=round(hz_avg,3),requests=len(rows),replies=len(times),missing=len(rows)-len(times),median_ms=pct(times,.5),p99_ms=pct(times,.99),max_ms=pct(times,1),jitter_p99_ms=pct(gaps,.99),over_period=len(late),rounds=len(spans),rounds_over_period=sum(v>T for v in spans),round_max_ms=pct(spans,1)))
  print(out[-1])
 with open(base/'hardware-summary.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n');w.writeheader();w.writerows(out)
if __name__=='__main__':reduce()
