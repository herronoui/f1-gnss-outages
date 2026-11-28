"""Animated chart embeds for the presentation deck (each a small self-contained page, <16 KB).
python src/deck_embeds.py  ->  presentation/embed_gap.html, presentation/embed_offmodel.html
Each embed opens on its finished state (what PPTX/PDF stills capture), then replays as an animation."""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures import COL, LAB, load, stack
from experiments import TEST, NAMES, SYNTH, ROOT

OUT = os.path.join(ROOT, 'presentation')
FONT = "'Times New Roman', Times, 'STIX Two Text', serif"


def sig(x, n=3):
    return float(f'{x:.{n}g}')


def gap_embed():
    res = load('outage')
    t = list(np.round(np.arange(2, 101, 2) / 10, 1))
    series = {}
    for n in NAMES:
        med = np.median(stack(res, f'{n}/err', TEST), 1)
        series[n] = [sig(med[int(round(x * 10))]) for x in t]
    data = dict(t=t, s=series, c={n: COL[n] for n in NAMES}, l={n: LAB[n] for n in NAMES}, o=NAMES)
    js = r"""
const D=__DATA__,W=1664,H=600,L=110,R=1210,T=60,B=500,NS='http://www.w3.org/2000/svg';
const sv=document.getElementById('c');
const X=t=>L+(R-L)*t/10, Y=v=>B-(B-T)*(Math.log10(Math.max(v,0.5))-Math.log10(0.5))/(Math.log10(1500)-Math.log10(0.5));
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);(p||sv).appendChild(e);return e}
function tx(x,y,s,a){const e=el('text',Object.assign({x,y,'font-size':26,fill:'#2A2A2A'},a||{}));e.textContent=s;return e}
[[0,3,'#E8F1F8'],[3,5,'#FBEFE6'],[5,10,'#EAF5EF']].forEach(([a,b,c])=>el('rect',{x:X(a),y:T,width:X(b)-X(a),height:B-T,fill:c}));
[1,10,100,1000].forEach(v=>{el('line',{x1:L,x2:R,y1:Y(v),y2:Y(v),stroke:'#D5D5D5','stroke-width':1});tx(L-14,Y(v)+9,v+' m',{'text-anchor':'end'})});
for(let s=0;s<=10;s+=2){tx(X(s),B+36,s,{'text-anchor':'middle'})}
el('rect',{x:L,y:T,width:R-L,height:B-T,fill:'none',stroke:'#333','stroke-width':1.5});
tx((L+R)/2,B+78,'GNSS outage length [s]',{'text-anchor':'middle'});
tx(X(1.5),T+36,'turn-aware wins',{'text-anchor':'middle',fill:'#0B4F7A','font-style':'italic'});
tx(X(4),T+36,'crossover',{'text-anchor':'middle',fill:'#8A3A06','font-style':'italic'});
tx(X(7.5),T+36,'only the map stays bounded',{'text-anchor':'middle',fill:'#0A5C40','font-style':'italic'});
const P={},Q={},dots={},vals={};
function pts(n,k){return D.t.slice(0,k).map((t,i)=>X(t)+','+Y(D.s[n][i])).join(' ')}
D.o.forEach(n=>{const w=['CV','CTRA-P','MAP'].includes(n)?5:3;
 Q[n]=el('polyline',{points:pts(n,D.t.length),fill:'none',stroke:D.c[n],'stroke-width':w,opacity:.22});
 P[n]=el('polyline',{points:pts(n,D.t.length),fill:'none',stroke:D.c[n],'stroke-width':w,'stroke-linejoin':'round'});
 dots[n]=el('circle',{r:8,fill:D.c[n],stroke:'#fff','stroke-width':2.5})});
const cur=el('line',{y1:T,y2:B,stroke:'#222','stroke-width':2,'stroke-dasharray':'6 5'});
const clock=tx(R+40,T+22,'',{'font-size':30,'font-weight':'bold'});
const rows=D.o.map((n,i)=>{const y=T+80+i*62;el('rect',{x:R+40,y:y-20,width:28,height:8,fill:D.c[n]});
 return [n,tx(R+80,y-6,D.l[n],{'font-size':28}),tx(W-20,y-6,'',{'font-size':28,'text-anchor':'end','font-weight':'bold'})]});
const note=tx(R+40,B+40,'',{'font-size':26,fill:'#555'});
function draw(k){const i=Math.max(1,Math.min(D.t.length,k)),t=D.t[i-1];
 D.o.forEach(n=>{P[n].setAttribute('points',pts(n,i));dots[n].setAttribute('cx',X(t));dots[n].setAttribute('cy',Y(D.s[n][i-1]))});
 cur.setAttribute('x1',X(t));cur.setAttribute('x2',X(t));clock.textContent='after '+t.toFixed(1)+' s without GNSS';
 rows.forEach(([n,a,b])=>{const v=D.s[n][i-1];b.textContent=(v<10?v.toFixed(1):Math.round(v))+' m'});
 const r=D.s['CTRA-P'][i-1]/D.s.CV[i-1];note.textContent='CTRA-P vs CV: '+(r<1?'−'+Math.round(100*(1-r))+'%':'+'+Math.round(100*(r-1))+'%')}
draw(D.t.length);
setTimeout(()=>{const t0=performance.now(),dur=9000;
 (function f(now){const k=Math.round(D.t.length*Math.min(1,(now-t0)/dur));draw(k);if(now-t0<dur)requestAnimationFrame(f)})(t0)},1200);
""".replace('__DATA__', json.dumps(data, separators=(',', ':')))
    js = re.sub(r'<(?=[A-Za-z/!?])', '< ', js)
    html = (f"<!doctype html><html><head><meta charset='utf-8'><style>html,body{{margin:0;background:#FBFAF7;"
            f"font-family:{FONT}}}svg{{display:block}}svg text{{font-family:{FONT}}}</style></head><body>"
            f"<svg id='c' width='1664' height='600' viewBox='0 0 1664 600'></svg><script>{js}</script></body></html>")
    return html


def offmodel_embed():
    res = load('synth')
    names = ['CV', 'CA', 'CTRV', 'CTRA-P']
    title = {'constant_turn': 'Control: constant turn', 'chicane': 'Chicane', 'trail_brake_hairpin': 'Trail-braking hairpin'}
    sc = []
    for kind in SYNTH:
        r0 = [r for r in res if r['kind'] == kind and r['seed'] == 0][0]
        rr = [r for r in res if r['kind'] == kind]
        tr, k0, k1 = r0['truth'], r0['k0'], r0['k1']
        o = tr['p'][k0, :2]
        truth = np.round(tr['p'][k0 - 15:k1 + 1, :2] - o).astype(int).tolist()
        M = {n: np.round(r0[f'{n}/M'] - o).astype(int).tolist() for n in names}
        end = {n: float(np.median([r[f'{n}/err'][-1] for r in rr])) for n in NAMES[:-1]}
        best = min(end, key=end.get)
        sc.append(dict(n=title[kind], tr=truth, m=M, e={n: round(end[n]) for n in names}, b=LAB[best],
                       be=round(end[best]), d=(k1 - k0) / 10))
    data = dict(sc=sc, c={n: COL[n] for n in names}, l={n: LAB[n] for n in names}, o=names)
    js = r"""
const D=__DATA__,NS='http://www.w3.org/2000/svg',sv=document.getElementById('c'),PW=540,PH=440,TOP=60;
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);(p||sv).appendChild(e);return e}
function tx(p,x,y,s,a){const e=el('text',Object.assign({x,y,'font-size':28,fill:'#2A2A2A'},a||{}),p);e.textContent=s;return e}
const G=D.sc.map((s,j)=>{const g=el('g',{transform:'translate('+(j*562)+',0)'});
 const all=s.tr.concat(...D.o.map(n=>s.m[n]));const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
 const cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2,sp=1.12*Math.max(Math.max(...xs)-Math.min(...xs),(Math.max(...ys)-Math.min(...ys))*PW/PH);
 const k=PW/sp,X=x=>PW/2+(x-cx)*k,Y=y=>TOP+PH/2-(y-cy)*k;
 el('rect',{x:0,y:TOP,width:PW,height:PH,fill:'#FFFFFF',stroke:'#CFCFCF'},g);
 tx(g,0,36,s.n,{'font-size':32,'font-weight':'bold'});
 el('polyline',{points:s.tr.map(p=>X(p[0])+','+Y(p[1])).join(' '),fill:'none',stroke:'#C9C9C9','stroke-width':14,'stroke-linecap':'round'},g);
 el('polyline',{points:s.tr.map(p=>X(p[0])+','+Y(p[1])).join(' '),fill:'none',stroke:'#1A1A1A','stroke-width':3},g);
 el('rect',{x:X(0)-9,y:Y(0)-9,width:18,height:18,fill:'#1A1A1A'},g);
 const L={},Dt={};D.o.forEach(n=>{L[n]=el('polyline',{fill:'none',stroke:D.c[n],'stroke-width':5,'stroke-linejoin':'round'},g);
  Dt[n]=el('circle',{r:9,fill:D.c[n],stroke:'#fff','stroke-width':2.5},g)});
 const tdot=el('circle',{r:10,fill:'#1A1A1A'},g);
 const win=tx(g,0,TOP+PH+44,'',{'font-size':30});
 return {s,X,Y,L,Dt,tdot,win}});
const leg=D.o.map((n,i)=>{el('rect',{x:20+i*230,y:582,width:36,height:8,fill:D.c[n]});tx(null,66+i*230,594,D.l[n],{'font-size':28})});
tx(null,1000,594,'black: truth',{'font-size':28});tx(null,1240,594,'■ GNSS lost',{'font-size':28});
const clock=tx(null,1664,594,'',{'font-size':28,'text-anchor':'end','font-weight':'bold'});
function draw(f){G.forEach(o=>{const n0=o.s.m[D.o[0]].length,i=Math.max(1,Math.round(f*(n0-1))+1);
 D.o.forEach(n=>{const m=o.s.m[n].slice(0,i);o.L[n].setAttribute('points',m.map(p=>o.X(p[0])+','+o.Y(p[1])).join(' '));
  const q=m[m.length-1];o.Dt[n].setAttribute('cx',o.X(q[0]));o.Dt[n].setAttribute('cy',o.Y(q[1]))});
 const tq=o.s.tr[Math.min(o.s.tr.length-1,15+i-1)];o.tdot.setAttribute('cx',o.X(tq[0]));o.tdot.setAttribute('cy',o.Y(tq[1]));
 o.win.textContent=f>=1?'Best at end: '+o.s.b+' ('+o.s.be+' m)':''});
 clock.textContent='';}
draw(1);
setTimeout(()=>{const t0=performance.now(),dur=5500;(function g(now){const f=Math.min(1,(now-t0)/dur);draw(f);if(f<1)requestAnimationFrame(g)})(t0)},1200);
""".replace('__DATA__', json.dumps(data, separators=(',', ':')))
    js = re.sub(r'<(?=[A-Za-z/!?])', '< ', js)
    html = (f"<!doctype html><html><head><meta charset='utf-8'><style>html,body{{margin:0;background:#FBFAF7;"
            f"font-family:{FONT}}}svg{{display:block}}svg text{{font-family:{FONT}}}</style></head><body>"
            f"<svg id='c' width='1664' height='610' viewBox='0 0 1664 610'></svg><script>{js}</script></body></html>")
    return html


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name, h in [('embed_gap', gap_embed()), ('embed_offmodel', offmodel_embed())]:
        open(os.path.join(OUT, name + '.html'), 'w').write(h)
        print(name, len(h.encode()), 'bytes')
