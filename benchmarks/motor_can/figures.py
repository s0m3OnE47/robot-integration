"""Recompute each row from the raw trace, then draw the report figures."""
import csv
import json
from statistics import median
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import bench

ROOT = Path(__file__).resolve().parent
navy, teal, orange, grey = '#152f46', '#00786e', '#c95022', '#486376'
plt.rcParams.update({'font.size':12, 'text.color':navy, 'axes.labelcolor':grey,
                     'xtick.color':grey, 'ytick.color':grey, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False,
                     'axes.edgecolor':'#c8d4dc', 'axes.titleweight':'bold',
                     'axes.titlecolor':navy, 'axes.axisbelow':True})


def summary():
    rows = []
    for trace in sorted((ROOT/'results').glob('*.csv.gz')):
        name = trace.name.split('.')[0]
        r = bench.analyse(*bench.load(trace))
        if json.loads(json.dumps(r)) != json.loads((trace.parent/(name+'.json')).read_text()):
            raise ValueError(name)
        rows.append(dict(run=name, hz=r['meta']['hz'], requests=r['requests'],
                         replies=r['replies'], missing=r['missing'],
                         estimated=sum(m['gap_slots_est'] for m in r['motors'].values()),
                         extra_silence=sum(e[2:] == ('silence','alarm') for e in r['alarms'])-1,
                         **{'rtt_'+k+'_us':v for k,v in r['latency_us'].items()},
                         jitter_p99_us=r['abs_jitter_us']['p99'],
                         **{k+'_'+m:v for k,d in r['faults'].items() for m,v in d.items()}))
    with (ROOT/'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for hz in [100,250,500]:
        print(hz, {k:median(row[k] for row in rows if row['hz']==hz) for k in rows[0] if k.endswith('_us')})
    return rows


def style(ax):
    ax.grid(axis='y', color='#dae3e9', linewidth=.8)
    ax.tick_params(length=0, pad=7)


def save(fig, name):
    fig.savefig(ROOT/(name+'.png'), dpi=175, bbox_inches='tight', pad_inches=.18, facecolor='white')
    plt.close(fig)


def plots(rows):
    x = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(10,3.8))
    style(ax)
    ax.set_title('Missing replies in four seconds  /  eight simulated motors', loc='left', pad=16)
    bars = ax.bar(x, [r['estimated'] for r in rows], width=.62, color='#a6c2d4')
    ax.bar_label(bars, padding=4, color=navy, fontweight='bold')
    ax.axhline(12, color=orange, lw=2.3, ls='--')
    ax.text(.1, 41, '12 replies deliberately withheld\nSequence count confirmed 12 every time',
            color=orange, fontsize=12, weight='bold')
    ax.text(.1, 59, 'Bars show the gap estimate', color=grey)
    ax.set_xticks([1,4,7], ['100 Hz','250 Hz','500 Hz'])
    ax.set_yticks([0,12,24,36,48,60])
    ax.set_ylim(0,70)
    for xc in [2.5,5.5]:
        ax.axvline(xc,color='#d5dfe7',lw=1)
    save(fig,'missing')
    fig, axes = plt.subplots(1,2,figsize=(10,3.45),sharey=True)
    for ax, key, title, color in zip(axes,['rtt_p99_us','jitter_p99_us'],
                                      ['Round trip','Absolute interval error'],[teal,orange]):
        style(ax)
        ax.set_title(title+'  /  p99 in µs',loc='left',pad=15)
        for i in range(3):
            a=[r[key] for r in rows[3*i:3*i+3]]
            ax.scatter([i-.15,i,i+.15],a,color=color,s=52)
            ax.plot([i-.26,i+.26],[median(a)]*2,color=navy,lw=1.6)
            ax.text(i,max(a)+14,f'{median(a):.0f}', ha='center',weight='bold')
        ax.set_xticks(range(3),['100 Hz','250 Hz','500 Hz'])
        ax.set_xlim(-.5,2.5)
        ax.set_ylim(0,350)
    fig.text(.5,-.07,'One dot per run. The line and number show the median of three runs.',ha='center',color=grey)
    save(fig,'timing')
    _, trace = bench.load(ROOT/'results/500-1.csv.gz')
    fig, ax = plt.subplots(figsize=(10,2.95))
    ax.set_title('J2 at 500 Hz  /  a timeout with every reply accounted for',loc='left',pad=16)
    ax.axvspan(1928.165,1934.195,color='#fcece5')
    for j,y in [(2,1),(18,0)]:
        for t,c,data in trace:
            ms=t/1e6
            if c!=j or not 1925<ms<1937:
                continue
            seq=int.from_bytes(data[4:],'big')
            ax.vlines(ms,y-.12,y+.12,color=teal if y else navy,lw=2)
            if seq in [965,966,967]:
                dx={965:-.9,966:0,967:1}[seq]
                ax.annotate(str(seq),(ms,y+(.12 if y else -.12)),(1934.3+dx,y+(.48 if y else -.5)),
                            ha='center',va='center',arrowprops=dict(arrowstyle='-',color=grey))
            else:
                ax.text(ms,y+(.29 if y else -.3),str(seq),ha='center',va='center')
    ax.text(1930.9,.5,'6.03 ms between reads',color=orange,ha='center',va='center',weight='bold')
    ax.set_yticks([0,1],['Reply read','Request sent'])
    ax.set_ylim(-.75,1.75)
    ax.set_xlim(1925.2,1937)
    ax.set_xlabel('Elapsed time in trial 500-1 (ms)',labelpad=8)
    ax.tick_params(length=0)
    ax.grid(axis='y',color='#cedce6')
    save(fig,'burst')


if __name__ == '__main__':
    plots(summary())
