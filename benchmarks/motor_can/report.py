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
c.setTitle('Did my robot miss a message? | OpenArm V1')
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
hw=list(csv.DictReader((root/'hardware-summary.csv').open()))
assert sum(int(r['replies']) for r in hw)==196800 and sum(int(r['missing']) for r in hw)==0
vendor='https://www.inno-maker.com/product/usb2can-x2-device/'
page(1,'01    /    Physical test','Did my robot miss a message?')
para(119,'I asked 16 motors on two robot arms for their status. Every request got an answer. At the fastest setting, a few answers took longer than I had allowed.',12.4)
for x,val,label,col in [(45,'196,800','status requests',ink),(217,'0','unanswered requests',teal),(389,'4 of 7,500','late rounds at 250 per second',rust)]:
    box(x,169,161,63,faint)
    text(x+10,199,val,21,'Black',col)
    text(x+10,218,label,9.4,'Bold',gray)
heading(264,'How long did all 16 answers take?')
para(285,'A round starts when I ask the first motor and ends when the computer reads the last answer. One millisecond (ms) is a thousandth of a second. Faster checks leave less time for each round.')
for i,r in enumerate([None]+hw):
    y=325+i*26
    box(45,y,505,26,ink if not i else faint if i%2 else '#ffffff')
    cells=['Checks per second','Time allowed','Slowest round','Late rounds','Replies'] if not i else [
        r['target_hz'], f"{1000/int(r['target_hz']):.0f} ms",f"{float(r['round_max_ms']):.2f} ms",
        f"{r['rounds_over_period']} of {int(r['rounds']):,}",f"{int(r['replies']):,}"]
    for j,label in enumerate(cells):
        text([54,238,347,451,539][j],y+17,label,10.3,'Bold' if not i or not j else 'Regular','#ffffff' if not i else ink,j>0)
heading(490,'Why I’m keeping the adapter')
y=para(514,'The controller is set to check the robot 100 times a second. At that target, the computer read all 16 answers in under 4.79 ms even in the slowest round. That left more than five of the ten milliseconds for other work in this test.')
y=para(y+11,'Each arm has seven joints and a gripper. They share a communication line called CAN. The InnoMaker USB2CAN-X2 connects both lines to the computer. Asking less often leaves more time between questions. The speed of the connection stays the same.')
y=para(y+11,'At the fastest setting, both arms finished late in the same four rounds. The timestamps alone cannot tell me whether the delay came from the computer, the adapter or the motors.')
y=para(y+11,'I kept the motors disabled throughout. I would measure the timing again during normal operation before buying a replacement or relying on a four-millisecond deadline.',11.5,teal)
link(45,759,'InnoMaker USB2CAN-X2 specifications',vendor)
link(321,759,'Physical test results',base.replace('/tree/','/blob/')+'/hardware-summary.csv')
print('page 1',y)
c.showPage()
page(2,'02    /    Physical test','Timing one answer at a time')
para(117,'Each dot shows the time for an individual request and reply. The middle reply splits the observations in half. The square marks the time by which 99 out of every 100 replies had arrived.')
y=fig(158,'hardware')
heading(y+22,'What I measured')
y=para(y+44,'I sent a batch of status questions, alternating arms from joint one through the grippers. I checked the arm, motor number and disabled state of every reply. I waited for the full set before starting a new round. Neither connection reported a drop or an error during the trials.')
y=para(y+10,'At the 100 per second setting, 99% of individual replies arrived within 2.11 ms. At 250 per second, ten individual replies took longer than 4 ms. They occurred in three rounds. A fourth round took more than 4 ms from first question to last answer even though each reply took less than 4 ms from its own question.')
heading(y+23,'How to read the results')
y=para(y+45,'For each target I ran three sets of ten seconds’ worth of requests. I let late rounds finish without rushing the next one. Actual average rates were 9.99, 49.80, 99.31 and 246.51 rounds per second. I pooled individual replies at each setting.')
y=para(y+10,'Both channels used Classical CAN at 1 million bits per second. I timed each exchange on the computer, from just before sending until just after reading. The time includes any waiting inside the computer. The test cannot rule out retries on the wires.',11.1,gray)
print('page 2',y)
c.showPage()
page(3,'03    /    Separate simulation','Why I counted the answers')
para(118,'Imagine taking attendance. There is a pause, then three people answer almost together. If you count the pauses to work out who is absent, you may get the wrong answer.',12)
y=fig(162,'missing')
heading(y+24,'The 48 replies that only looked lost')
y=para(y+46,'Before testing the hardware I made a program play the part of eight motors. I numbered each question and answer. In one run at 500 checks per second, I deliberately left 12 questions unanswered. Counting empty stretches of time suggested 60 were missing. The numbers accounted for the other 48.')
y=para(y+10,'The program went 6.03 ms without reading a reply from the second motor. It raised an alarm, then read answers 965, 966 and 967 within 0.305 ms. Three good answers cleared the alarm, even though they told me little about whether the next one would be on time.')
heading(y+23,'A warning and a silence')
y=para(y+45,'I also made one simulated motor report overheating and another stop answering. At 100 checks per second, the warning showed up in 0.11 ms. Detecting silence took 20.11 ms from the first missed question. After replies returned, both alarms took about 20 ms to clear.')
y=para(y+9,'These are middle values from three software runs. I injected no faults into the real motors. The simulation used no USB adapter or physical wires.',11.1,teal)
print('page 3',y)
c.save()
