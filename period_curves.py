"""Render all selected runs as a standalone local curve inspector."""

import csv
import json
from pathlib import Path

root = Path("results/period")
runs = {}
with (root / "curves.csv").open() as f:
    for r in csv.DictReader(f):
        key = "-".join(r[k] for k in ("dataset", "seed", "model", "period", "method"))
        runs.setdefault(key, []).append(
            [
                int(r["epoch"]),
                *[
                    float(r[k]) if r[k] else None
                    for k in ("train_ce", "valid_ce", "ndcg10", "recall10")
                ],
            ]
        )
assert set(runs) == {
    f"{ds}-{seed}-{model}-{stage}"
    for ds in ("mind", "beauty")
    for seed in range(2026, 2031)
    for model in ("item", "rq4plus1", "atomic-rec")
    for stage in ("1-base", "2-ft", "2-retrain", "3-ft", "3-retrain")
}

html = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ItemScale · 验证曲线</title>
<style>
*{box-sizing:border-box}body{max-width:1100px;margin:36px auto;padding:0 20px;background:#f6f7f5;color:#183337;font:15px/1.6 system-ui,sans-serif}
h1{margin:4px 0 10px;font-size:27px}header{letter-spacing:2px;color:#126857;font-weight:700}nav{display:flex;flex-wrap:wrap;gap:12px;margin:22px 0}
label{display:grid;gap:4px;font-size:13px}select,section{background:white;border:1px solid #d8e1df;border-radius:9px;padding:8px 12px;font:inherit;color:inherit}
main{display:grid;grid-template-columns:1fr 1fr;gap:14px}section{padding:14px}svg{display:block;width:100%}text{font:12px system-ui;fill:#526a70}output{font-size:16px;font-weight:600}
input{width:100%;accent-color:#0f7565;margin:16px 0}small{color:#526a70}#info{padding:10px 0}strong{float:right;font-variant-numeric:tabular-nums}
@media(max-width:660px){main{grid-template-columns:1fr}body{margin:18px auto}}
</style>
<header>ITEMSCALE / 02</header><h1>每一期，哪一轮的验证表现最好？</h1>
验证集 NDCG@10 决定选点。同分取最早一轮。橙色虚线标出最佳轮，深色圆点随滑块移动。
<nav>
<label>数据集<select id="ds"><option value="mind">MIND</option><option value="beauty">Beauty</option></select></label>
<label>随机种子<select id="seed"><option>2026</option><option>2027</option><option>2028</option><option>2029</option><option>2030</option></select></label>
<label>模型<select id="model"><option value="rq4plus1">4+1 Item CE</option><option value="item">4+4 Item CE</option><option value="atomic-rec">Atomic ID</option></select></label>
<label>验证期与训练方式<select id="stage"><option value="1-base">P1 · History 初训</option><option value="2-ft">P2 · 微调 P1</option><option value="2-retrain">P2 · 累计重训</option><option value="3-ft">P3 · 微调 P2</option><option value="3-retrain">P3 · 累计重训</option></select></label></nav>
<output id="summary"></output>
<input id="slider" type="range" min="0" aria-label="查看轮次"><div id="info"></div><main id="charts"></main>
<p><small>横轴为 epoch，纵轴按各图单独缩放。微调第 0 轮是更新前的模型，尚无训练损失。训练 CE 为各批次损失的平均值，验证 CE 按请求当时可见的商品目录计算。这里不展示逐轮测试指标。</small></p>
<script>
const runs=DATA_HERE, el=id=>document.getElementById(id), slider=el('slider');
let rows,best;
function selectRun(){
 rows=runs[['ds','seed','model','stage'].map(id=>el(id).value).join('-')];
 best=rows.reduce((a,b)=>a[3]>=b[3]?a:b);
 el('summary').textContent='最佳轮 '+best[0]+'　验证 NDCG@10 '+best[3].toFixed(6)+'　停止轮 '+rows.at(-1)[0];
 slider.max=rows.length-1;slider.value=rows.indexOf(best);draw();
}
function draw(){
 const pos=Number(slider.value), row=rows[pos],last=rows.at(-1)[0];
 el('info').textContent='当前查看第 '+row[0]+' 轮';
 el('charts').innerHTML=[[3,'验证 NDCG@10'],[4,'验证 Recall@10'],[1,'训练 CE'],[2,'验证 CE']].map(([k,title])=>{
 const valid=rows.filter(r=>r[k]!==null),v=valid.map(r=>r[k]),lo=Math.min(...v),hi=Math.max(...v),span=hi-lo||1;
 const X=e=>74+390*(e-rows[0][0])/(last-rows[0][0]),Y=y=>183-157*(y-lo)/span,fmt=x=>x===null?'—':x.toFixed(k<3?4:6);
 let svg='<svg viewBox="0 0 486 221" role="img" aria-label="'+title+'">';
 for(let j=0;j<=2;j++){let a=lo+(hi-lo)*j/2;svg+='<path stroke="#dbe7e6" d="M74 '+Y(a)+' H464"/><text text-anchor="end" x="67" y="'+(Y(a)+4)+'">'+fmt(a)+'</text>';}
 for(let j=0;j<=4;j++){let e=Math.round(rows[0][0]+(last-rows[0][0])*j/4);svg+='<text text-anchor="middle" x="'+X(e)+'" y="209">'+e+'</text>';}
 svg+='<path d="M'+X(best[0])+' 15 V188" stroke="#d47718" stroke-dasharray="5 3" stroke-width="2"/>';
 svg+='<polyline fill="none" stroke="#107465" stroke-width="2.5" points="'+valid.map(r=>X(r[0])+','+Y(r[k])).join(' ')+'"/>';
 if(row[k]!==null)svg+='<circle cx="'+X(row[0])+'" cy="'+Y(row[k])+'" r="4" fill="#182f37"/>';
 return '<section>'+title+'<strong>'+fmt(row[k])+'</strong>'+svg+'</svg></section>';
 }).join('');
}
document.querySelectorAll('select').forEach(s=>s.onchange=selectRun);slider.oninput=draw;selectRun();
</script></html>"""
(root / "curves.html").write_text(
    html.replace("DATA_HERE", json.dumps(runs, separators=(",", ":")))
)
