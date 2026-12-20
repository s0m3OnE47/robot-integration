"""Build the fixed December 2026 report from the archived measurements."""
import csv
from pathlib import Path
from statistics import median
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader, simpleSplit

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root/'summary.csv').open()))
assert len(rows)==9 and sum(int(r['estimated']) for r in rows)==252
for font in ('Regular','Bold','Black','Italic'):
    pdfmetrics.registerFont(TTFont(font, '/usr/share/fonts/truetype/lato/Lato-'+font+'.ttf'))
w,h=A4
c=canvas.Canvas(str(root/'OpenArm-CAN-Benchmark.pdf'),pagesize=A4)
c.setTitle('When a timeout looks like a lost frame | OpenArm V1')
c.setAuthor('Aniket Dhere')
ink='#102e45'
teal='#006d65'
gray='#445d70'
rust='#b54019'
faint='#ebf3f5'
base='https://github.com/s0m3OnE47/robot-integration/tree/main/benchmarks/motor_can'
post='https://aniketdhere.com/posts/openarm-can-benchmark/'
def text(x,y,s,sz=11,font='Regular',color=ink,right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font,sz)
    (c.drawRightString if right else c.drawString)(x,h-y,s)
def box(x,y,width,height,color):
    c.setFillColor(HexColor(color))
    c.rect(x,h-y-height,width,height,stroke=0,fill=1)
def para(y,s,sz=11.4,color=ink,width=504,x=45):
    for line in simpleSplit(s,'Regular',sz,width):
        text(x,y,line,sz,'Regular',color)
        y+=sz*1.37
    return y
def link(x,y,label,url):
    text(x,y,label,10,'Bold',teal)
    c.linkURL(url,(x,h-y-3,x+pdfmetrics.stringWidth(label,'Bold',10),h-y+10),relative=0)
def page(n,section,title):
    box(0,0,w,6,teal)
    text(45,39,'OPENARM V1    /    MOTOR DIAGNOSTICS',9,'Black',teal)
    text(w-45,39,section.upper(),9,'Bold',gray,True)
    text(45,87,title,27,'Black')
    box(45,792,w-90,1,'#cedce1')
    text(45,812,'Aniket Dhere    /    20 Dec 2026',9,'Bold',gray)
    link(250,812,'Data and code',base)
    link(350,812,'Technical article',post)
    text(w-45,812,f'0{n}    /    03',9,'Bold',ink,True)
def fig(y,name):
    im=ImageReader(str(root/(name+'.png')))
    iw,ih=im.getSize()
    width=444 if name=="timing" else 505
    height=width*ih/iw
    c.drawImage(im,(w-width)/2,h-y-height,width,height)
    return y+height
def heading(y,s):
    text(45,y,s,15,'Black',teal)
def table(y,heads,keys,scale):
    for i,hz in enumerate([0,100,250,500]):
        if i==0:
            box(45,y,505,25,ink)
        elif i%2:
            box(45,y,505,25,faint)
        group=[r for r in rows if int(r['hz'])==hz]
        labels=heads if not i else [str(hz)+' Hz']+[f'{median(float(r[k]) for r in group)/scale:.{3 if scale>1 else 1}f}' for k in keys]
        for j,lbl in enumerate(labels):
            text([54,211,320,430,539][j],y+16.6,lbl,10,'Bold' if not i or not j else 'Regular','#ffffff' if not i else ink,j>0)
        y+=25
    return y
page(1,'01    /    Findings','When a timeout looks like a lost frame')
para(117,'I withheld 12 replies per trial. At 500 Hz, counting the gaps between reads suggested as many as 60 were missing. Matching each request to its numbered reply explained the difference.',12.4)
for x,val,label,col in [(45,'81,600','requests across nine trials',ink),(217,'108','replies withheld by design',teal),(389,'252','missing slots inferred',rust)]:
    box(x,171,161,63,faint)
    text(x+10,201,val,22,'Black',col)
    text(x+10,220,label,9.4,'Bold',gray)
y=fig(248,'missing')
heading(y+27,'What the counts mean')
y=para(y+49,'The simulator received every request. It sent 81,492 replies, and the monitor matched all of them. No unexplained sequence gaps or receive queue drops were reported. The timing estimate counted 144 more slots than the known omissions.')
heading(y+25,'What I measured')
y=para(y+47,'Two Python processes exchanged Classical CAN frames on an isolated Linux virtual CAN interface. One requested feedback from eight simulated motor IDs. The other replied with a state and sequence number. The experiment exercised SocketCAN, host scheduling and the diagnostic logic.')
y=para(y+13,'The physical adapters were down. These numbers exclude USB transfer, arbitration, wire time, real motor firmware and mechanical recovery. They cannot establish a safe physical polling rate.',11.4,rust)
print('page 1',y)
c.showPage()
page(2,'02    /    Measurements','Timing the replies and the alarms')
para(117,'I ran three four-second trials per rate. Each cycle sent eight requests in a burst. I pooled the eight IDs within each run, then took the median of the three run statistics. Each dot below is one run.',11.5)
y=fig(150,'timing')
y=table(y+12,['Per motor','RTT p50 (µs)','RTT p95 (µs)','RTT p99 (µs)','Jitter p99 (µs)'],['rtt_p50_us','rtt_p95_us','rtt_p99_us','jitter_p99_us'],1)
y=para(y+19,'RTT spans send to matching read. Jitter measures absolute error in each motor’s read interval, including deliberate gaps. Both use monotonic time.',10.3,gray)
heading(y+22,'Two failure modes, two clocks')
y=table(y+34,['Per motor','Silence (ms)','Clear (ms)','Status (ms)','Clear (ms)'],['silence_detect_us','silence_recover_us','status_detect_us','status_recover_us'],1000)
y=para(y+21,'J4 missed eight consecutive replies. The watchdog checked for three periods of silence after the last read. From the first omitted request, about two periods remained. J6 instead sent five consecutive overtemperature codes, visible on the first fault reply.')
y=para(y+9,'Clear time spans the first post-fault request to the third consecutive enabled reply. This measures software recovery only. The monitor never authorizes motion.',11.1,gray)
print('page 2',y)
c.showPage()
page(3,'03    /    Trace and method','Three replies in 0.305 milliseconds')
para(117,'In the first 500 Hz trial, J2 went quiet for 6.03 ms on the receiving side. The monitor raised its 6 ms alarm as it read reply 965. It then read replies 966 and 967 in quick succession.')
y=fig(161,'burst')
heading(y+25,'A deadline can expire even when delivery succeeds')
y=para(y+47,'The request timestamps also bunch together. The trace shows when the host ran the send and receive calls. It cannot tell us exactly where the delay arose. The first and third 500 Hz trials produced seven and eight extra silence alarms, respectively. Every corresponding sequence arrived.')
y=para(y+10,'Three enabled replies can arrive from a backlog. For a hardware trial I would check sample age and sustained on-time arrivals independently before treating the stream as healthy. The current detector measures message counts only for recovery.')
heading(y+24,'How to reproduce the analysis')
y=para(y+46,'The archive contains nine compressed traces, per-motor summaries and regression tests. Each trace stores the run settings followed by elapsed nanoseconds, CAN identifier and payload. ID zero denotes a timer check. The simulator uses a four-byte sequence tag that real feedback lacks.',11.1)
y=para(y+10,'Host    AMD Ryzen 7 5800X   /   Ubuntu 26.04.1   /   Linux 7.0.0-48-generic   /   Python 3.14.4',10.3,teal)
y=para(y+9,'From benchmarks/motor_can in the repository, run the following offline checks. Matplotlib is needed only to rebuild the figures.',10.7,gray)
for cmd in ['python3 -m unittest -v test_bench','python3 bench.py replay results/500-1.csv.gz','python3 figures.py']:
    text(45,y+5,cmd,10.3,'Bold',ink)
    y+=16
print('page 3',y)
c.save()
