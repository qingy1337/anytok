#!/usr/bin/env python3
"""Build a compact gallery of presentation-ready tokenizer-transfer figures."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import build_online20_vs_uniform20_report as base
import build_regret40_online20_report as source


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/presentation-figures"
FONT = ROOT / "monitoring/web/Manrope.ttf"

METHODS = (
    {"key": "zett40", "field": "zett40_bpb", "fast": "zett40", "name": "ZeTT sampler", "color": "#A6AAAC"},
    {"key": "uniform", "field": "uniform40_bpb", "fast": "uniform40", "name": "Uniform", "color": "#8EA4B0"},
    {"key": "regret40", "field": "regret40_bpb", "fast": "regret40", "name": "Pool-RL", "color": "#B6927D"},
    {"key": "online", "field": "online20_bpb", "fast": "online20", "name": "Online-RL", "color": "#237A57"},
)


def compact_group(row: dict) -> dict:
    return {
        "label": row["label"],
        "count": row["count"],
        **{method["key"]: row["uniform40" if method["key"] == "uniform"
                              else method["key"]] for method in METHODS},
    }


def load_data() -> dict:
    dashboard = source.read(source.REGRET_ANALYSIS / "dashboard.json")
    zett = source.read(source.ZETT_EXTENSION)
    zett40 = source.read(source.ZETT40_EXTENSION)
    uniform40 = source.read(source.UNIFORM40_EXTENSION)
    regret = source.read(source.REGRET_EXTENSION)

    zett40_main = {row["id"]: row["system"] for row in zett40["main"]}
    uniform40_main = {row["id"]: row["system"] for row in uniform40["main"]}
    dashboard_ids = {row["id"] for row in dashboard["rows"]}
    if set(zett40_main) != dashboard_ids or set(uniform40_main) != dashboard_ids:
        raise ValueError("The 40k endpoints do not cover the complete presentation panel")
    for row in dashboard["rows"]:
        row["zett40_bpb"] = zett40_main[row["id"]]["bpb"]
        row["uniform40_bpb"] = uniform40_main[row["id"]]["bpb"]

    rows = base.intrinsic_unigram_rows(dashboard["rows"])
    if len(rows) != 640:
        raise ValueError(f"Expected 640 main Unigram tokenizers, found {len(rows)}")

    concentration = source.concentration_groups(rows)
    concentration_names = {
        "broad-source-mix": "Broad mix",
        "mixed-source-mix": "Mixed",
        "skewed-source-mix": "Skewed",
        "single-source-mix": "Nearly single-source",
    }
    for row in concentration:
        row["label"] = concentration_names[row["label"]]

    splitting = source.property_groups(
        rows, lambda row: row["pretokenizer"], ("regex", "no-regex", "line256")
    )
    split_names = {"regex": "Regex", "no-regex": "No regex", "line256": "Line ≤256 chars"}
    for row in splitting:
        row["label"] = split_names[row["label"]]

    vocab = source.vocab_groups(rows)
    fast_rows, _ = source.fast_panel(
        source.read(source.FAST_PANEL), zett, zett40, uniform40, regret
    )
    fast_order = (
        "ood48-base", "base64", "ood48-chinese35", "ood48-japanese35",
        "ood48-spanish35", "ood48-books25", "ood48-code50", "ood48-legal40",
        "ood48-math50", "ood48-medical40", "ood48-papers25", "ood48-qa25",
    )
    fast_by_id = {row["paired_bpe_id"]: row for row in fast_rows}
    fast_rows = [fast_by_id[tokenizer_id] for tokenizer_id in fast_order]

    every = [{
        "id": row["id"],
        "group": concentration_names[row["group"]],
        **{method["key"]: row[method["field"]] for method in METHODS},
    } for row in rows]

    matched = [{
        "id": row["paired_bpe_id"],
        "label": row["label"],
        **{method["key"]: row[method["fast"]] for method in METHODS},
    } for row in fast_rows]

    heatmap = []
    for family, grouped in (("Source mix", concentration), ("Splitting", splitting)):
        for row in grouped:
            heatmap.append({
                "family": family,
                "label": row["label"],
                "zett40": row["zett40"] - row["uniform40"],
                "regret40": row["regret40"] - row["uniform40"],
                "online": row["online"] - row["uniform40"],
            })

    means = {
        method["key"]: sum(row[method["key"]] for row in every) / len(every)
        for method in METHODS
    }
    online_fraction = sum(row["online"] < row["uniform"] for row in every) / len(every)
    pool_fraction = sum(row["regret40"] < row["uniform"] for row in every) / len(every)

    training = json.loads(
        (ROOT / "reports/allen-online-regret-20k/dashboard.json").read_text()
    )
    if training["summary"]["updates"] != 20_000:
        raise ValueError("Online-RL training trajectory is not the completed 20k run")
    if training["milestones"][-1]["prefix"] != 20_000:
        raise ValueError("Online-RL held-out milestones do not reach step 20k")
    training_bins = [{
        "step": row["step"],
        "gapMean": row["gap_mean"],
        "gapP90": row["gap_p90"],
        "singleSource": 100 * row["single_domain_fraction"],
        "largestSource": 100 * row["maximum_domain_share"],
    } for row in training["bins"]]

    return {
        "methods": METHODS,
        "concentration": [compact_group(row) for row in concentration],
        "splitting": [compact_group(row) for row in splitting],
        "vocab": [compact_group(row) for row in vocab],
        "matched": matched,
        "every": every,
        "heatmap": heatmap,
        "training": {
            "bins": training_bins,
            "summary": training["summary"],
        },
        "summary": {
            "count": len(every),
            "means": means,
            "onlineFraction": online_fraction,
            "poolFraction": pool_fraction,
        },
    }


CSS = r'''
@font-face{font-family:Manrope;src:url(data:font/ttf;base64,__FONT__) format("truetype");font-weight:200 800;font-display:swap}
:root{font-family:Manrope,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#30332f;background:#f7f7f5;--ink:#30332f;--muted:#747974;--line:#dedfda;--green:#237a57;--soft:#f2f2ef}*{box-sizing:border-box}body{margin:0;background:#f7f7f5}.page{max-width:1180px;margin:0 auto;padding:42px 30px 80px}.topline{display:flex;justify-content:space-between;padding-bottom:17px;border-bottom:1px solid var(--line);color:var(--muted);font-size:10px;font-weight:700;letter-spacing:.07em}.hero{padding:58px 0 34px}.kicker{color:var(--green);font-size:10px;font-weight:750;letter-spacing:.09em;text-transform:uppercase}h1{max-width:850px;margin:11px 0 16px;font-size:45px;line-height:1.08;letter-spacing:-.045em}h2{margin:0;font-size:24px;letter-spacing:-.03em}h3{margin:0;font-size:15px;letter-spacing:-.015em}.lede{max-width:850px;color:#59605a;font-size:16px;line-height:1.7}.method-strip{display:flex;flex-wrap:wrap;gap:9px;margin-top:23px}.method-chip{display:inline-flex;align-items:center;gap:7px;padding:7px 10px;border:1px solid var(--line);border-radius:4px;background:#fff;color:#555b56;font-size:10px;font-weight:650}.method-chip i{display:inline-block;width:13px;height:9px;border-radius:2px}.checkpoint-note{max-width:900px;margin-top:15px;color:var(--muted);font-size:10px;line-height:1.6}.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;overflow:hidden;border:1px solid var(--line);border-radius:6px;background:var(--line)}.summary>div{padding:18px;background:#fff}.summary small{display:block;color:var(--muted);font-size:8px;font-weight:700;letter-spacing:.06em}.summary strong{display:block;margin-top:7px;font-size:22px;letter-spacing:-.035em}.summary span{display:block;margin-top:5px;color:var(--muted);font-size:9px;line-height:1.45}.section{margin-top:68px}.section-heading{display:grid;gap:8px;max-width:870px}.section-heading p{margin:0;color:#5e645f;font-size:12px;line-height:1.7}.figure{margin-top:23px;padding:23px 23px 18px;border:1px solid var(--line);border-radius:7px;background:#fff;box-shadow:0 1px 0 #00000003}.figure-heading{display:flex;justify-content:space-between;align-items:flex-start;gap:18px}.figure-heading p{max-width:720px;margin:6px 0 0;color:var(--muted);font-size:10px;line-height:1.55}.figure-actions{display:flex;gap:8px}.figure-actions button{padding:7px 10px;border:1px solid var(--line);border-radius:4px;background:#fff;color:#4a765f;font:650 9px Manrope;cursor:pointer}.figure-actions button:hover{background:var(--soft)}.chart{position:relative;width:100%;margin-top:14px}.chart svg{display:block;width:100%;height:auto;overflow:visible;font-family:Manrope,sans-serif}.caption{margin:13px 0 0;padding-top:13px;border-top:1px solid #ebebe8;color:#555c56;font-size:11px;line-height:1.65}.caption strong{color:var(--ink)}.tooltip{position:absolute;z-index:4;max-width:290px;padding:9px 11px;border:1px solid var(--line);border-radius:4px;background:#fff;box-shadow:0 6px 20px #00000018;color:#59605a;font-size:9px;line-height:1.55;pointer-events:none}.tooltip strong{display:block;color:var(--ink);font-size:11px}.hidden{display:none}.axis{fill:#7a7f7a;font-size:10px}.axis-title{fill:#3f443f;font-size:11px;font-weight:600}.grid{stroke:#e7e8e4;stroke-width:1}.mini-grid{stroke:#f0f1ee;stroke-width:.7}.zero{stroke:#747974;stroke-width:1.2}.spine{stroke:#bfc3bd;stroke-width:1.1}.bar-value{fill:#4a504b;font-size:9px;font-weight:650}.category{fill:#464b47;font-size:10px;font-weight:600}.line{fill:none;stroke-linejoin:round;stroke-linecap:round}.point{stroke:#fff;stroke-width:1}.online-point{stroke:#fff;stroke-width:1.8}.heat-value{font-size:9px;font-weight:750}.divider{stroke:#cfd1cb;stroke-width:1.5}.footer{margin-top:50px;padding-top:17px;border-top:1px solid var(--line);color:var(--muted);font-size:9px;line-height:1.6}.footer a{color:#4a765f}@media(max-width:760px){.page{padding:28px 15px 55px}.hero{padding:40px 0 27px}h1{font-size:34px}.summary{grid-template-columns:1fr 1fr}.figure{padding:17px 11px}.figure-heading{flex-direction:column}.topline{font-size:8px}}@media(max-width:460px){.summary{grid-template-columns:1fr}}
.figure.narrow{max-width:880px;margin-left:auto;margin-right:auto}
.overview-svg .axis{font-size:13px}.overview-svg .axis-title{font-size:14px}.overview-svg .bar-value{font-size:12px}.overview-svg .category{font-size:13px}.narrow-overview-svg .axis{font-size:15px}.narrow-overview-svg .axis-title{font-size:16px}.narrow-overview-svg .bar-value{font-size:14px}.narrow-overview-svg .category{font-size:15px}
.grid{stroke:#eff0ed;stroke-width:.7}.mini-grid{stroke:#f3f4f1;stroke-width:.6}
.training-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin-top:23px}.training-grid .figure{margin-top:0}.training-svg .axis{font-size:12px}.training-svg .axis-title{font-size:13px}.training-svg .category{font-size:12px}.training-end{font-size:12px;font-weight:750}.training-note{fill:#6d736e;font-size:10px}@media(max-width:860px){.training-grid{grid-template-columns:1fr}.training-grid .figure{max-width:650px;width:100%;margin-left:auto;margin-right:auto}}
'''


JS = r'''
const DATA=JSON.parse(document.getElementById('data').textContent),NS='http://www.w3.org/2000/svg';
const methods=DATA.methods,byKey=Object.fromEntries(methods.map(m=>[m.key,m])),el=id=>document.getElementById(id);
const node=(name,attrs={},textValue)=>{const x=document.createElementNS(NS,name);for(const[k,v]of Object.entries(attrs))x.setAttribute(k,v);if(textValue!==undefined)x.textContent=textValue;return x};
const fmt=(x,d=3)=>Number(x).toFixed(d),signed=(x,d=3)=>`${x>0?'+':x<0?'−':''}${Math.abs(x).toFixed(d)}`;
function extent(values,p=.05){let lo=Math.min(...values),hi=Math.max(...values),span=hi-lo||1;return[lo-span*p,hi+span*p]}
function scale(a,b,c,d){return x=>c+(x-a)*(d-c)/(b-a)}function ticks(a,b,n=5){return Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1))}
function shell(id,width,height,label){const host=el(id),svg=node('svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':label}),tip=document.createElement('div');if(host.classList.contains('overview-chart'))svg.classList.add('overview-svg');if(host.closest('.figure.narrow'))svg.classList.add('narrow-overview-svg');if(host.classList.contains('training-chart'))svg.classList.add('training-svg');tip.className='tooltip hidden';host.replaceChildren(svg,tip);return{host,svg,tip,width,height}}
function line(svg,x1,y1,x2,y2,cls){svg.append(node('line',{x1,y1,x2,y2,class:cls}))}function text(svg,x,y,value,cls='axis',anchor='start'){const t=node('text',{x,y,class:cls,'text-anchor':anchor},value);svg.append(t);return t}
function tip(shell,event,title,lines){shell.tip.replaceChildren();const strong=document.createElement('strong');strong.textContent=title;shell.tip.append(strong);for(const value of lines){const div=document.createElement('div');div.textContent=value;shell.tip.append(div)}shell.tip.classList.remove('hidden');const box=shell.host.getBoundingClientRect(),x=event.clientX-box.left,y=event.clientY-box.top;shell.tip.style.left=`${Math.min(x+12,box.width-shell.tip.offsetWidth-7)}px`;shell.tip.style.top=`${Math.max(7,y-shell.tip.offsetHeight-8)}px`}
function hideTip(shell){shell.tip.classList.add('hidden')}
function legend(svg,x,y,items=methods){items.forEach((m,i)=>{const xx=x+i*150;svg.append(node('rect',{x:xx,y:y-8,width:13,height:9,rx:2,fill:m.color}));text(svg,xx+19,y,m.name,'axis')})}
function groupedBars(id,rows,label){const s=shell(id,1000,430,label),margin={left:72,right:24,top:43,bottom:78},values=rows.flatMap(r=>methods.map(m=>r[m.key])),[rawLo,rawHi]=extent(values,.08),lo=Math.floor(rawLo*100)/100,hi=Math.ceil(rawHi*100)/100,y=scale(lo,hi,s.height-margin.bottom,margin.top),available=s.width-margin.left-margin.right,groupSlots=id==='splitting-chart'?rows.length+.25:rows.length,groupW=available/groupSlots,groupStart=margin.left+(available-groupW*rows.length)/2,maxStep=id==='splitting-chart'?48:42,step=Math.min(maxStep,groupW/(methods.length+.8)),barW=step*.8,base=y(lo);for(const v of ticks(lo,hi)){line(s.svg,margin.left,y(v),s.width-margin.right,y(v),'grid');text(s.svg,margin.left-9,y(v)+4,fmt(v,2),'axis','end')}rows.forEach((row,i)=>{const cx=groupStart+(i+.5)*groupW;methods.forEach((m,j)=>{const x=cx+(j-(methods.length-1)/2)*step-barW/2,py=y(row[m.key]),bar=node('rect',{x,y:py,width:barW,height:Math.max(1,base-py),rx:2,fill:m.color});bar.onpointerenter=e=>tip(s,e,row.label,[`${m.name}: ${fmt(row[m.key],4)} BPB`,`${row.count} tokenizers`]);bar.onpointermove=e=>tip(s,e,row.label,[`${m.name}: ${fmt(row[m.key],4)} BPB`,`${row.count} tokenizers`]);bar.onpointerleave=()=>hideTip(s);s.svg.append(bar);text(s.svg,x+barW/2,py-6,fmt(row[m.key],3),'bar-value','middle')});text(s.svg,cx,base+24,row.label,'category','middle');text(s.svg,cx,base+42,`n=${row.count}`,'axis','middle')});const yl=text(s.svg,17,margin.top+(s.height-margin.bottom-margin.top)/2,'Mean raw BPB · clipped scale · lower is better','axis-title','middle');yl.setAttribute('transform',`rotate(-90 17 ${margin.top+(s.height-margin.bottom-margin.top)/2})`);legend(s.svg,200,18)}
function lineChart(){const rows=DATA.vocab,s=shell('vocab-chart',1000,430,'Raw BPB as tokenizer vocabulary size increases'),margin={left:73,right:28,top:45,bottom:68},values=rows.flatMap(r=>methods.map(m=>r[m.key])),[rawLo,rawHi]=extent(values,.08),lo=Math.floor(rawLo*100)/100,hi=Math.ceil(rawHi*100)/100,x=i=>margin.left+i*(s.width-margin.left-margin.right)/(rows.length-1),y=scale(lo,hi,s.height-margin.bottom,margin.top);for(const v of ticks(lo,hi)){line(s.svg,margin.left,y(v),s.width-margin.right,y(v),'grid');text(s.svg,margin.left-9,y(v)+4,fmt(v,2),'axis','end')}rows.forEach((r,i)=>text(s.svg,x(i),s.height-margin.bottom+24,r.label,'axis','middle'));for(const m of methods){const d=rows.map((r,i)=>`${i?'L':'M'}${x(i)},${y(r[m.key])}`).join(' ');s.svg.append(node('path',{d,class:'line',stroke:m.color,'stroke-width':m.key==='online'?4:2.2,opacity:m.key==='online'?1:.82}));rows.forEach((r,i)=>{const p=node('circle',{cx:x(i),cy:y(r[m.key]),r:m.key==='online'?5:3.8,fill:m.color,class:m.key==='online'?'online-point':'point'});p.onpointerenter=e=>tip(s,e,r.label,[`${m.name}: ${fmt(r[m.key],4)} BPB`,`${r.count} tokenizers`]);p.onpointermove=e=>tip(s,e,r.label,[`${m.name}: ${fmt(r[m.key],4)} BPB`,`${r.count} tokenizers`]);p.onpointerleave=()=>hideTip(s);s.svg.append(p)})}text(s.svg,(margin.left+s.width-margin.right)/2,s.height-10,'Tokenizer vocabulary size','axis-title','middle');const yl=text(s.svg,17,(margin.top+s.height-margin.bottom)/2,'Mean raw BPB · lower is better','axis-title','middle');yl.setAttribute('transform',`rotate(-90 17 ${(margin.top+s.height-margin.bottom)/2})`);legend(s.svg,200,18)}
function matchedGrid(){const rows=DATA.matched,s=shell('matched-chart',1000,720,'Grid of mini bar charts for twelve matched Unigram tokenizers'),margin={left:62,right:22,top:46,bottom:42},cols=4,gridRows=3,gapX=22,gapY=25,cellW=(s.width-margin.left-margin.right-gapX*(cols-1))/cols,cellH=(s.height-margin.top-margin.bottom-gapY*(gridRows-1))/gridRows,values=rows.flatMap(r=>methods.map(m=>r[m.key])),[rawLo,rawHi]=extent(values,.035),lo=Math.floor((rawLo-.005)*100)/100,hi=Math.ceil(rawHi*100)/100,barStep=Math.min(38,(cellW-26)/(methods.length+.35)),barW=barStep*.76;legend(s.svg,200,18);rows.forEach((r,i)=>{const col=i%cols,row=Math.floor(i/cols),left=margin.left+col*(cellW+gapX),top=margin.top+row*(cellH+gapY),plotTop=top+27,plotBottom=top+cellH-17,y=scale(lo,hi,plotBottom,plotTop),cx=left+cellW/2;text(s.svg,cx,top+11,r.label,'category','middle');for(const value of ticks(lo,hi,3)){line(s.svg,left,y(value),left+cellW,y(value),'mini-grid');if(col===0)text(s.svg,left-8,y(value)+3,fmt(value,2),'axis','end')}line(s.svg,left,plotTop,left,plotBottom,'spine');line(s.svg,left,plotBottom,left+cellW,plotBottom,'spine');methods.forEach((m,j)=>{const x=cx+(j-(methods.length-1)/2)*barStep-barW/2,py=y(r[m.key]),bar=node('rect',{x,y:py,width:barW,height:Math.max(1,plotBottom-py),rx:2,fill:m.color});bar.onpointerenter=e=>tip(s,e,r.label,[`${m.name}: ${fmt(r[m.key],4)} BPB`]);bar.onpointermove=e=>tip(s,e,r.label,[`${m.name}: ${fmt(r[m.key],4)} BPB`]);bar.onpointerleave=()=>hideTip(s);s.svg.append(bar);text(s.svg,x+barW/2,py-5,fmt(r[m.key],3),'bar-value','middle')})});const yl=text(s.svg,15,(margin.top+s.height-margin.bottom)/2,'Raw BPB · shared clipped scale · lower is better','axis-title','middle');yl.setAttribute('transform',`rotate(-90 15 ${(margin.top+s.height-margin.bottom)/2})`)}
function ecdf(){const compare=methods.filter(m=>m.key!=='uniform'),series=compare.map(m=>({m,values:DATA.every.map(r=>r[m.key]-r.uniform).sort((a,b)=>a-b)})),all=series.flatMap(s=>s.values),[lo,hi]=extent([...all,0],.04),s=shell('ecdf-chart',1000,520,'Distribution of per-tokenizer BPB changes relative to Uniform'),margin={left:75,right:30,top:46,bottom:67},x=scale(lo,hi,margin.left,s.width-margin.right),y=scale(0,1,s.height-margin.bottom,margin.top);for(const v of ticks(lo,hi)){line(s.svg,x(v),margin.top,x(v),s.height-margin.bottom,'grid');text(s.svg,x(v),s.height-margin.bottom+22,signed(v,2),'axis','middle')}for(const v of ticks(0,1,6)){line(s.svg,margin.left,y(v),s.width-margin.right,y(v),'grid');text(s.svg,margin.left-9,y(v)+3,`${Math.round(v*100)}%`,'axis','end')}line(s.svg,x(0),margin.top,x(0),s.height-margin.bottom,'zero');text(s.svg,x(0)+5,margin.top+13,'same as Uniform','axis');for(const item of series){const d=item.values.map((v,i)=>`${i?'L':'M'}${x(v)},${y((i+1)/item.values.length)}`).join(' ');s.svg.append(node('path',{d,class:'line',stroke:item.m.color,'stroke-width':item.m.key==='online'?4:2.4,opacity:item.m.key==='online'?1:.85}))}text(s.svg,(margin.left+s.width-margin.right)/2,s.height-10,'Method minus Uniform BPB · negative is better','axis-title','middle');const yl=text(s.svg,17,(margin.top+s.height-margin.bottom)/2,'Fraction of tokenizers at or below this change','axis-title','middle');yl.setAttribute('transform',`rotate(-90 17 ${(margin.top+s.height-margin.bottom)/2})`);legend(s.svg,280,18,compare)}
function heatColor(v,maxAbs){const t=Math.min(1,Math.abs(v)/maxAbs);if(v<=0){const a=[239,247,242],b=[35,122,87];return`rgb(${a.map((x,i)=>Math.round(x+(b[i]-x)*t)).join(',')})`}const a=[250,242,239],b=[180,82,63];return`rgb(${a.map((x,i)=>Math.round(x+(b[i]-x)*t)).join(',')})`}
function heatmap(){const rows=DATA.heatmap,keys=['zett40','regret40','online'],names=['ZeTT sampler','Pool-RL','Online-RL'],s=shell('heatmap-chart',1000,390,'BPB change relative to Uniform across tokenizer regimes'),margin={left:135,right:25,top:85,bottom:52},cellW=(s.width-margin.left-margin.right)/rows.length,cellH=(s.height-margin.top-margin.bottom)/keys.length,maxAbs=Math.max(...rows.flatMap(r=>keys.map(k=>Math.abs(r[k]))));rows.forEach((r,j)=>{const cx=margin.left+(j+.5)*cellW,label=text(s.svg,cx,margin.top-13,r.label,'axis','end');label.setAttribute('transform',`rotate(-32 ${cx} ${margin.top-13})`);if(j&&r.family!==rows[j-1].family)line(s.svg,margin.left+j*cellW,margin.top-44,margin.left+j*cellW,s.height-margin.bottom,'divider')});for(const family of ['Source mix','Splitting']){const indices=rows.map((r,i)=>r.family===family?i:null).filter(i=>i!==null),cx=margin.left+((Math.min(...indices)+Math.max(...indices)+1)/2)*cellW;text(s.svg,cx,23,family,'axis-title','middle')}keys.forEach((key,i)=>{const cy=margin.top+(i+.5)*cellH;text(s.svg,margin.left-13,cy+4,names[i],'category','end');rows.forEach((r,j)=>{const x=margin.left+j*cellW,y=margin.top+i*cellH,value=r[key],fill=heatColor(value,maxAbs),rect=node('rect',{x:x+2,y:y+2,width:cellW-4,height:cellH-4,rx:3,fill});rect.onpointerenter=e=>tip(s,e,`${names[i]} · ${r.label}`,[`${signed(value,4)} BPB versus Uniform`,value<0?'Improvement':'Regression']);rect.onpointermove=e=>tip(s,e,`${names[i]} · ${r.label}`,[`${signed(value,4)} BPB versus Uniform`,value<0?'Improvement':'Regression']);rect.onpointerleave=()=>hideTip(s);s.svg.append(rect);text(s.svg,x+cellW/2,cy+4,signed(value,3),'heat-value','middle').setAttribute('fill',Math.abs(value)/maxAbs>.55?'#fff':'#3f443f')})});text(s.svg,(margin.left+s.width-margin.right)/2,s.height-12,'Change from Uniform · negative (green) is better','axis-title','middle')}
function downloadSvg(chartId,filename){const original=el(chartId).querySelector('svg'),copy=original.cloneNode(true),style=node('style',{},`text{font-family:Manrope,Arial,sans-serif}.axis{fill:#7a7f7a;font-size:10px}.axis-title{fill:#3f443f;font-size:11px;font-weight:600}.grid{stroke:#eff0ed;stroke-width:.7}.mini-grid{stroke:#f3f4f1;stroke-width:.6}.zero{stroke:#747974;stroke-width:1.2}.spine{stroke:#bfc3bd;stroke-width:1.1}.bar-value{fill:#4a504b;font-size:9px;font-weight:650}.category{fill:#464b47;font-size:10px;font-weight:600}.overview-svg .axis{font-size:13px}.overview-svg .axis-title{font-size:14px}.overview-svg .bar-value{font-size:12px}.overview-svg .category{font-size:13px}.narrow-overview-svg .axis{font-size:15px}.narrow-overview-svg .axis-title{font-size:16px}.narrow-overview-svg .bar-value{font-size:14px}.narrow-overview-svg .category{font-size:15px}.training-svg .axis{font-size:12px}.training-svg .axis-title{font-size:13px}.line{fill:none;stroke-linejoin:round;stroke-linecap:round}.point{stroke:#fff;stroke-width:1}.online-point{stroke:#fff;stroke-width:1.8}.heat-value{font-size:9px;font-weight:750}.divider{stroke:#cfd1cb;stroke-width:1.5}`);copy.prepend(style);copy.setAttribute('xmlns',NS);const blob=new Blob([new XMLSerializer().serializeToString(copy)],{type:'image/svg+xml'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
for(const button of document.querySelectorAll('[data-download]'))button.onclick=()=>downloadSvg(button.dataset.download,button.dataset.filename);
groupedBars('concentration-chart',DATA.concentration,'Raw BPB by tokenizer-training source concentration');groupedBars('splitting-chart',DATA.splitting,'Raw BPB by tokenizer splitting rule');lineChart();trainingCharts();matchedGrid();ecdf();heatmap();
function trainingPlot(id,label,series,maxY,format){const rows=DATA.training.bins,s=shell(id,520,500,label),margin={left:68,right:20,top:48,bottom:62},x=scale(0,20000,margin.left,s.width-margin.right),y=scale(0,maxY,s.height-margin.bottom,margin.top),xTicks=[0,5000,10000,15000,20000],yTicks=[0,maxY*.25,maxY*.5,maxY*.75,maxY];for(const value of yTicks){line(s.svg,margin.left,y(value),s.width-margin.right,y(value),'grid');text(s.svg,margin.left-10,y(value)+4,format==='percent'?`${Math.round(value)}%`:fmt(value,value===0?2:3),'axis','end')}line(s.svg,margin.left,margin.top,margin.left,s.height-margin.bottom,'spine');line(s.svg,margin.left,s.height-margin.bottom,s.width-margin.right,s.height-margin.bottom,'spine');for(const value of xTicks)text(s.svg,x(value),s.height-margin.bottom+23,value===0?'0':`${value/1000}k`,'axis','middle');for(const item of series){const d=rows.map((row,i)=>`${i?'L':'M'}${x(row.step)},${y(row[item.key])}`).join(' '),path=node('path',{d,class:'line',stroke:item.color,'stroke-width':item.width||3});if(item.dash)path.setAttribute('stroke-dasharray',item.dash);s.svg.append(path);rows.forEach(row=>{const hit=node('circle',{cx:x(row.step),cy:y(row[item.key]),r:8,fill:'transparent'});hit.onpointerenter=e=>tip(s,e,`Step ${row.step.toLocaleString('en-US')}`,[`${item.name}: ${format==='percent'?`${row[item.key].toFixed(1)}%`:`${fmt(row[item.key],4)} BPB`}`]);hit.onpointermove=e=>tip(s,e,`Step ${row.step.toLocaleString('en-US')}`,[`${item.name}: ${format==='percent'?`${row[item.key].toFixed(1)}%`:`${fmt(row[item.key],4)} BPB`}`]);hit.onpointerleave=()=>hideTip(s);s.svg.append(hit)});const last=rows.at(-1);s.svg.append(node('circle',{cx:x(last.step),cy:y(last[item.key]),r:4.5,fill:item.color,stroke:'#fff','stroke-width':1.5}))}text(s.svg,(margin.left+s.width-margin.right)/2,s.height-13,'Online-training step','axis-title','middle');const yLabel=text(s.svg,17,(margin.top+s.height-margin.bottom)/2,format==='percent'?'Share of generated tokenizers':'Regret reward (BPB)','axis-title','middle');yLabel.setAttribute('transform',`rotate(-90 17 ${(margin.top+s.height-margin.bottom)/2})`);legend(s.svg,format==='percent'?66:104,20,series)}
function trainingCharts(){trainingPlot('training-reward-chart','Online-RL regret reward during training',[{key:'gapMean',name:'Window mean',color:'#237A57',width:3.5},{key:'gapP90',name:'90th percentile',color:'#8EA4B0',width:2.5}],.1,'bpb');trainingPlot('training-concentration-chart','Concentration of tokenizer-training mixtures during Online-RL',[{key:'singleSource',name:'Single-source',color:'#237A57',width:3.5},{key:'largestSource',name:'Largest source share',color:'#8EA4B0',width:2.5}],100,'percent')}
'''


def build() -> str:
    data = load_data()
    summary = data["summary"]
    training_summary = data["training"]["summary"]
    method_chips = "".join(
        f'<span class="method-chip"><i style="background:{method["color"]}"></i>{method["name"]}</span>'
        for method in METHODS
    )
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Presentation figures · AnyTok</title><style>{CSS.replace("__FONT__", base64.b64encode(FONT.read_bytes()).decode())}</style></head><body><main class="page">
<div class="topline"><span>ANYTOK / PRESENTATION FIGURES</span><span>COMPLETE SAVED EVALUATIONS</span></div>
<section class="hero"><span class="kicker">Slide-ready comparison set</span><h1>One visual language for the tokenizer-curriculum results.</h1><p class="lede">These figures use one method order, one color system and presentation names throughout. Baselines are deliberately quieter; Online-RL is saturated and always appears last in grouped comparisons.</p><div class="method-strip">{method_chips}</div><p class="checkpoint-note"><strong>Checkpoint mapping:</strong> ZeTT sampler = ZeTT-sampler 40k; Uniform = Broad Uniform 40k; Pool-RL = Regret-RL 40k; Online-RL = Uniform-20k followed by 20k online-generation updates. Every student therefore has 40k total updates. The main panel contains 640 Unigram tokenizers scored on the same 156 passages and 32-token continuations.</p></section>
<section class="summary"><div><small>MAIN PANEL</small><strong>{summary['count']}</strong><span>Unigram tokenizers</span></div><div><small>ONLINE-RL MEAN</small><strong>{summary['means']['online']:.3f}</strong><span>raw BPB</span></div><div><small>ONLINE-RL BEATS UNIFORM</small><strong>{100*summary['onlineFraction']:.1f}%</strong><span>of tokenizers</span></div><div><small>POOL-RL BEATS UNIFORM</small><strong>{100*summary['poolFraction']:.1f}%</strong><span>of tokenizers</span></div></section>

<section class="section"><div class="section-heading"><span class="kicker">Online-RL training</span><h2>The adversary finds harder tokenizers and narrows its search.</h2><p>Each point summarizes 250 consecutive updates from the completed 20k trajectory. These plots show the policy’s observed reward and the tokenizer-training mixtures it generated while the student was learning.</p></div><div class="training-grid">
<article class="figure"><div class="figure-heading"><div><h3>Regret reward rises during training</h3><p>Transferred BPB minus canonical BPB on the same batch.</p></div><div class="figure-actions"><button data-download="training-reward-chart" data-filename="online-rl-training-reward.svg">Download SVG</button></div></div><div id="training-reward-chart" class="chart training-chart"></div><p class="caption"><strong>Main takeaway.</strong> The mean observed gap rises from {training_summary['first_1000_mean_gap_bpb']:+.3f} BPB in the first 1k updates to {training_summary['last_1000_mean_gap_bpb']:+.3f} BPB in the last 1k. The student changes at the same time, so this is the joint teacher–student trajectory—not a frozen ranking.</p></article>
<article class="figure"><div class="figure-heading"><div><h3>The search converges toward concentrated mixtures</h3><p>How much of each generated tokenizer’s training text came from one source.</p></div><div class="figure-actions"><button data-download="training-concentration-chart" data-filename="online-rl-policy-concentration.svg">Download SVG</button></div></div><div id="training-concentration-chart" class="chart training-chart"></div><p class="caption"><strong>Main takeaway.</strong> In the final 1k updates, {100*training_summary['last_1000_single_domain_fraction']:.1f}% of proposals use a single source. The policy has moved away from broad mixtures and concentrated its search on extreme source distributions.</p></article>
</div></section>

<section class="section"><div class="section-heading"><span class="kicker">Headline comparisons</span><h2>Use grouped bars only where the groups are the result.</h2><p>These are the cleanest deck figures for comparing absolute model quality across interpretable tokenizer regimes. Online-RL is always the rightmost bar.</p></div>
<article class="figure"><div class="figure-heading"><div><h3>Performance as tokenizer training becomes more concentrated</h3><p>Each group bins tokenizers by the largest share assigned to any single training source.</p></div><div class="figure-actions"><button data-download="concentration-chart" data-filename="source-concentration.svg">Download SVG</button></div></div><div id="concentration-chart" class="chart overview-chart"></div><p class="caption"><strong>Main takeaway.</strong> Online-RL is within 0.002 BPB of Uniform on broad mixtures, becomes better on mixed mixtures, and opens a large advantage on skewed and nearly single-source tokenizers—the region found by open-ended generation.</p></article>
<article class="figure narrow"><div class="figure-heading"><div><h3>Performance across splitting rules</h3><p>The same four endpoints on regex, no-regex and line-bounded Unigram tokenizers.</p></div><div class="figure-actions"><button data-download="splitting-chart" data-filename="splitting-rules.svg">Download SVG</button></div></div><div id="splitting-chart" class="chart overview-chart"></div><p class="caption"><strong>Main takeaway.</strong> Online-RL wins clearly on no-regex and line-bounded tokenizers, but Uniform is 0.005 BPB better on regex tokenizers. The gain is broad, but not universal.</p></article></section>

<section class="section"><div class="section-heading"><span class="kicker">Scaling</span><h2>Lines are more natural when the x-axis is ordered.</h2><p>Vocabulary size is continuous and ordered, so connecting adjacent bins makes the scaling behavior easier to read than another wall of bars.</p></div><article class="figure narrow"><div class="figure-heading"><div><h3>Tokenizer vocabulary-size scaling</h3><p>Mean raw BPB in eight vocabulary-size bins from 32k to 128k.</p></div><div class="figure-actions"><button data-download="vocab-chart" data-filename="vocab-scaling.svg">Download SVG</button></div></div><div id="vocab-chart" class="chart overview-chart"></div><p class="caption"><strong>Main takeaway.</strong> The ordering is stable across vocabulary size. Online-RL does not obtain its gain from a single convenient vocabulary range.</p></article></section>

<section class="section"><div class="section-heading"><span class="kicker">Matched challenges</span><h2>Twelve small charts keep each tokenizer legible.</h2><p>Every mini chart uses the same clipped y-scale and method order. The tokenizer setting sits above the bars, and Online-RL remains the green rightmost bar.</p></div><article class="figure"><div class="figure-heading"><div><h3>Four endpoints on the common matched panel</h3><p>A 4×3 grid covering base, language-skewed and domain-skewed tokenizer-training mixtures.</p></div><div class="figure-actions"><button data-download="matched-chart" data-filename="matched-tokenizer-grid.svg">Download SVG</button></div></div><div id="matched-chart" class="chart"></div><p class="caption"><strong>Main takeaway.</strong> The grid preserves every concrete setting without forcing the audience to trace long lines across the figure. Because all twelve panels share a scale, both within-tokenizer and across-tokenizer differences remain comparable.</p></article></section>

<section class="section"><div class="section-heading"><span class="kicker">Breadth, not just the mean</span><h2>Show whether gains are widespread.</h2><p>The cumulative distribution uses all 640 main tokenizers. A curve farther left means the method improves more tokenizers by a larger amount.</p></div><article class="figure"><div class="figure-heading"><div><h3>Distribution of per-tokenizer changes relative to Uniform</h3><p>Negative BPB change is better. The zero line marks no difference from Uniform.</p></div><div class="figure-actions"><button data-download="ecdf-chart" data-filename="improvement-distribution.svg">Download SVG</button></div></div><div id="ecdf-chart" class="chart"></div><p class="caption"><strong>Main takeaway.</strong> This answers the question a mean cannot: whether Online-RL repaired a broad region of tokenizer space or won through a few extreme cases.</p></article></section>

<section class="section"><div class="section-heading"><span class="kicker">Compact robustness summary</span><h2>A heatmap compresses the regime-by-method story.</h2><p>Each cell is method minus Uniform BPB. Green is an improvement; red is a regression. Uniform itself is omitted because every cell would be zero.</p></div><article class="figure"><div class="figure-heading"><div><h3>Change from Uniform across tokenizer regimes</h3><p>Source concentration and splitting-rule summaries in one slide-sized panel.</p></div><div class="figure-actions"><button data-download="heatmap-chart" data-filename="regime-heatmap.svg">Download SVG</button></div></div><div id="heatmap-chart" class="chart"></div><p class="caption"><strong>Main takeaway.</strong> The heatmap is the shortest visual summary of where each curriculum helps. It complements the raw-BPB bars without repeating them.</p></article></section>

<footer class="footer">Presentation aliases are used only on this page; exact checkpoint names are stated above. <a href="/reports/online20-vs-uniform20-regret40/">Open the complete interactive report ↗</a></footer></main><script id="data" type="application/json">{json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')}</script><script>{JS}</script></body></html>'''
    return html


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "index.html"
    path.write_text(build())
    print(json.dumps({"report": str(path), "bytes": path.stat().st_size, "tokenizers": 640}, indent=2))


if __name__ == "__main__":
    main()
