"""Rebuild the response timing figure from the physical status checks."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
root=Path(__file__).parent
rows=list(csv.DictReader((root/'hardware-summary.csv').open()))
ink,gray,teal,orange='#102e45','#445d70','#00786e','#b54019'
fig,ax=plt.subplots(figsize=(9.6,4.15))
ax.set_xlim(0,6.15)
ax.set_ylim(-.6,3.85)
ax.spines[:].set_visible(False)
ax.grid(axis='x',color='#e1e9ee',lw=.9)
ax.set_axisbelow(True)
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.set_yticks([3,2,1,0],[r['target_hz']+' / sec' for r in rows])
ax.tick_params(axis='both',colors=ink,labelsize=12,length=0,pad=8)
ax.set_xlabel('Time from request to reply (milliseconds)',fontsize=12,color=gray,labelpad=10)
for i,r in enumerate(rows):
 y=3-i
 typical,tail,worst=[float(r[k]) for k in ['median_ms','p99_ms','max_ms']]
 ax.plot([0,worst],[y,y],lw=3,color='#bdd4d9')
 for j,(x,c,mark,label) in enumerate(zip([typical,tail,worst],[teal,ink,orange],['o','s','D'],['Middle reply','99% arrived by','Slowest reply'])):
  ax.plot(x,y,marker=mark,color=c,ms=8,label=label if not i else None)
  ax.text(x,y+(.18 if j!=2 else -.31),f'{x:.2f}',color=c,fontsize=11,fontweight='bold',ha='center')
ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(-.02,.96),frameon=False,fontsize=11,labelcolor=ink,handletextpad=.2)
fig.savefig(root/'hardware.png',dpi=185,bbox_inches='tight',pad_inches=.17)
