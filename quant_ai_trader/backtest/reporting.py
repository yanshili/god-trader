from __future__ import annotations

from pathlib import Path
import json
from typing import List, Tuple

from ..domain import StrategyEvaluationReport
from ..utils import ensure_directory, max_drawdown, utc_now


class BacktestReportRenderer:
    def __init__(self, output_dir: str | Path):
        self.output_dir = ensure_directory(Path(output_dir))

    def render(self, report: StrategyEvaluationReport) -> Tuple[Path, Path]:
        timestamp = utc_now().strftime("%Y%m%d")
        safe_strategy_id = report.strategy_id.replace("/", "_").replace(":", "_")
        markdown_path = self.output_dir / f"{safe_strategy_id}_{timestamp}.md"
        html_path = self.output_dir / f"{safe_strategy_id}_{timestamp}.html"

        logic = report.metadata.get("logic_summary", "模型驱动策略。")
        feature_list = report.metadata.get("feature_names", [])
        feature_preview = ", ".join(feature_list[:10]) if isinstance(feature_list, list) else ""

        bars_data = report.metadata.get("bars_data", [])
        equity_points = report.metadata.get("equity_points", [])
        drawdown = max_drawdown(report.equity_curve)
        trade_rows = "".join(
            "<tr>"
            f"<td>{trade.get('ts', '')}</td>"
            f"<td>{trade.get('side', '')}</td>"
            f"<td>{trade.get('quantity', 0):.6f}</td>"
            f"<td>{trade.get('price', 0):.6f}</td>"
            f"<td>{trade.get('commission', 0):.6f}</td>"
            "</tr>"
            for trade in report.trades[:30]
        ) or "<tr><td colspan='5'>No trades</td></tr>"

        markdown = (
            f"# 回测报告\n\n"
            f"- strategy_id: {report.strategy_id}\n"
            f"- model_version: {report.model_version}\n\n"
            f"## 策略逻辑\n{logic}\n\n"
            f"## 指标\n"
            + "\n".join(f"- {key}: {value:.6f}" for key, value in sorted(report.metrics.items()))
            + "\n\n"
            f"## 回撤\n- max_drawdown: {drawdown:.4f}\n\n"
            f"## 特征预览\n{feature_preview}\n\n"
            f"## 交易\n- count: {len(report.trades)}\n"
        )
        html = (
            "<!doctype html><html lang='zh-CN'><head>"
            "<meta charset='utf-8'>"
            "<meta http-equiv='Content-Type' content='text/html; charset=utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<style>"
            ":root{--bg:#f6f1e6;--panel:#fffdf8;--ink:#1b1d22;--muted:#5f6368;--line:#e8dccf;--accent:#a8431d;--accent2:#0f5b57;}"
            "body{font-family:'Avenir Next','Helvetica Neue',Arial,sans-serif; margin:0; background:linear-gradient(180deg,#f6f1e6,#fdfbf7); color:var(--ink);}"
            ".shell{max-width:1280px;margin:0 auto;padding:28px 18px 48px;}"
            ".grid{display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:16px;}"
            ".card{border:1px solid var(--line); background:var(--panel); padding:14px; border-radius:16px; box-shadow:0 14px 28px rgba(27,29,34,.06);}"
            ".chart-wrap{position:relative;}.tooltip{position:absolute;display:none;pointer-events:none;background:rgba(27,29,34,.92);color:#fff;padding:8px 10px;border-radius:10px;font-size:12px;line-height:1.45;max-width:260px;z-index:3;}"
            "canvas{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#fffaf2;cursor:crosshair;}.hint{font-size:12px;color:var(--muted);margin-top:8px;}"
            "h1{margin:0 0 6px;} p,li{color:var(--muted);} ul{padding-left:18px;} table{width:100%;border-collapse:collapse;font-size:13px;} th,td{padding:8px;border-bottom:1px solid var(--line);text-align:left;} .full{grid-column:1/-1;} @media(max-width:980px){.grid{grid-template-columns:1fr;}}"
            "</style></head><body>"
            "<div class='shell'>"
            f"<h1>回测报告</h1><p><strong>{report.strategy_id}</strong></p>"
            f"<p>模型版本：{report.model_version}</p>"
            "<div class='grid'>"
            "<div class='card'><h3>权益曲线</h3><div class='chart-wrap'><canvas id='equity-chart' width='620' height='240'></canvas><div id='equity-tooltip' class='tooltip'></div></div><p class='hint'>滚轮缩放，按住拖拽平移，悬停查看具体权益。</p></div>"
            "<div class='card'><h3>核心指标</h3><ul>"
            + "".join(f"<li>{key}: {value:.6f}</li>" for key, value in sorted(report.metrics.items()))
            + "</ul></div>"
            "<div class='card full'><h3>K 线与订单</h3><div class='chart-wrap'><canvas id='candle-chart' width='1180' height='420'></canvas><div id='candle-tooltip' class='tooltip'></div></div><p class='hint'>支持时间轴缩放和平移，鼠标悬停可查看 K 线和订单信息。</p></div>"
            "<div class='card'><h3>策略逻辑</h3>"
            f"<p>{logic}</p>"
            f"<p><strong>特征预览：</strong> {feature_preview}</p>"
            "</div>"
            f"<div class='card'><h3>交易统计</h3><p>交易次数：{len(report.trades)}</p><p>最大回撤：{drawdown:.4f}</p></div>"
            "<div class='card full'><h3>订单明细</h3><table><thead><tr><th>时间</th><th>方向</th><th>数量</th><th>价格</th><th>手续费</th></tr></thead><tbody>"
            f"{trade_rows}</tbody></table></div>"
            "</div>"
            f"<script>const barsData={json.dumps(bars_data, ensure_ascii=False)};const tradeData={json.dumps(report.trades, ensure_ascii=False)};const equityData={json.dumps(equity_points, ensure_ascii=False)};"
            + self._interactive_chart_script()
            + "</script></div></body></html>"
        )
        markdown_path.write_text(markdown, encoding="utf-8")
        html_path.write_text(html, encoding="utf-8")
        return markdown_path, html_path

    def _interactive_chart_script(self) -> str:
        return """
function clamp(v,min,max){return Math.max(min,Math.min(max,v));}
function initViewport(length){return {start:Math.max(0,length-120),end:length};}
function attachPanZoom(canvas, state, redraw){
  let dragging=false,lastX=0;
  canvas.addEventListener('wheel', (event)=>{
    event.preventDefault();
    const size = Math.max(20, state.end - state.start);
    const delta = event.deltaY > 0 ? 1.18 : 0.84;
    const next = clamp(Math.round(size * delta), 20, state.length);
    const ratio = event.offsetX / canvas.width;
    const center = state.start + size * ratio;
    state.start = clamp(Math.round(center - next * ratio), 0, Math.max(0, state.length - next));
    state.end = state.start + next;
    redraw();
  }, {passive:false});
  canvas.addEventListener('mousedown', (event)=>{dragging=true;lastX=event.offsetX;});
  window.addEventListener('mouseup', ()=>{dragging=false;});
  canvas.addEventListener('mousemove', (event)=>{
    if(!dragging) return;
    const visible = state.end - state.start;
    const dx = event.offsetX - lastX;
    const shift = Math.round(-dx / canvas.width * visible);
    state.start = clamp(state.start + shift, 0, Math.max(0, state.length - visible));
    state.end = state.start + visible;
    lastX = event.offsetX;
    redraw();
  });
}
function setTooltip(tooltip, event, html){
  if(!html){tooltip.style.display='none';return;}
  tooltip.style.display='block';
  tooltip.style.left = (event.offsetX + 14) + 'px';
  tooltip.style.top = (event.offsetY + 14) + 'px';
  tooltip.innerHTML = html;
}
function drawCandles(){
  const canvas = document.getElementById('candle-chart');
  const tooltip = document.getElementById('candle-tooltip');
  if(!canvas || !barsData.length){return;}
  const ctx = canvas.getContext('2d');
  const state = initViewport(barsData.length); state.length = barsData.length;
  const render = (hoverX=null, hoverEvent=null)=>{
    const width=canvas.width,height=canvas.height,pad={l:58,r:18,t:16,b:34};
    ctx.clearRect(0,0,width,height);
    const visible = barsData.slice(state.start,state.end);
    const lows = visible.map(x=>x.low), highs = visible.map(x=>x.high);
    const minLow = Math.min(...lows), maxHigh = Math.max(...highs), span = Math.max(maxHigh-minLow,1e-9);
    const step = (width-pad.l-pad.r)/Math.max(visible.length,1);
    ctx.fillStyle='#fffaf2'; ctx.fillRect(0,0,width,height);
    ctx.strokeStyle='#e8dccf'; ctx.lineWidth=1;
    for(let i=0;i<5;i++){const y=pad.t+i*(height-pad.t-pad.b)/4;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(width-pad.r,y);ctx.stroke();}
    let hovered=null;
    visible.forEach((bar,idx)=>{
      const x = pad.l + idx*step + step/2;
      const toY = (price)=> pad.t + (1-(price-minLow)/span)*(height-pad.t-pad.b);
      const yO=toY(bar.open), yH=toY(bar.high), yL=toY(bar.low), yC=toY(bar.close);
      const color = bar.close >= bar.open ? '#0f5b57' : '#a8431d';
      ctx.strokeStyle=color; ctx.beginPath(); ctx.moveTo(x,yH); ctx.lineTo(x,yL); ctx.stroke();
      ctx.fillStyle=color; ctx.fillRect(x-step*0.25, Math.min(yO,yC), Math.max(step*0.5,2), Math.max(Math.abs(yC-yO),1.5));
      const trade = tradeData.find(t => t.ts === bar.ts);
      if(trade){ const yT=toY(trade.price); ctx.fillStyle=trade.side==='buy' ? '#0c8b67' : '#d94841'; ctx.beginPath(); ctx.arc(x,yT,4.5,0,Math.PI*2); ctx.fill(); }
      if(hoverX!==null && Math.abs(hoverX-x) <= step/2){ hovered={bar, trade, x}; }
    });
    ctx.fillStyle='#5f6368'; ctx.font='12px sans-serif';
    const first=visible[0], last=visible[visible.length-1];
    ctx.fillText(first.ts.slice(5,16), pad.l, height-10);
    ctx.fillText(last.ts.slice(5,16), width-pad.r-82, height-10);
    if(hovered && hoverEvent){
      ctx.strokeStyle='rgba(27,29,34,.25)'; ctx.beginPath(); ctx.moveTo(hovered.x,pad.t); ctx.lineTo(hovered.x,height-pad.b); ctx.stroke();
      const b=hovered.bar, t=hovered.trade;
      const orderHtml = t ? `<div><strong>订单</strong> ${t.side} @ ${Number(t.price).toFixed(6)} / qty ${Number(t.quantity).toFixed(6)}</div>` : '';
      setTooltip(tooltip, hoverEvent, `<div><strong>${b.ts}</strong></div><div>O ${Number(b.open).toFixed(6)} H ${Number(b.high).toFixed(6)}</div><div>L ${Number(b.low).toFixed(6)} C ${Number(b.close).toFixed(6)}</div><div>V ${Number(b.volume).toFixed(6)}</div>${orderHtml}`);
    } else if(hoverEvent){ setTooltip(tooltip, hoverEvent, ''); }
  };
  attachPanZoom(canvas, state, ()=>render());
  canvas.addEventListener('mousemove', (event)=>render(event.offsetX, event));
  canvas.addEventListener('mouseleave', ()=>{tooltip.style.display='none'; render();});
  render();
}
function drawEquity(){
  const canvas = document.getElementById('equity-chart');
  const tooltip = document.getElementById('equity-tooltip');
  if(!canvas || !equityData.length){return;}
  const ctx = canvas.getContext('2d');
  const state = initViewport(equityData.length); state.length = equityData.length;
  const render = (hoverX=null, hoverEvent=null)=>{
    const width=canvas.width,height=canvas.height,pad={l:58,r:18,t:16,b:30};
    ctx.clearRect(0,0,width,height);
    const visible = equityData.slice(state.start,state.end);
    const values = visible.map(x=>x.equity);
    const minV=Math.min(...values), maxV=Math.max(...values), span=Math.max(maxV-minV,1e-9);
    ctx.fillStyle='#fffaf2'; ctx.fillRect(0,0,width,height);
    ctx.strokeStyle='#e8dccf'; for(let i=0;i<4;i++){const y=pad.t+i*(height-pad.t-pad.b)/3;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(width-pad.r,y);ctx.stroke();}
    ctx.strokeStyle='#0f5b57'; ctx.lineWidth=2; ctx.beginPath();
    let hovered=null;
    visible.forEach((point,idx)=>{
      const x=pad.l + idx*(width-pad.l-pad.r)/Math.max(visible.length-1,1);
      const y=pad.t + (1-(point.equity-minV)/span)*(height-pad.t-pad.b);
      if(idx===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      if(hoverX!==null && Math.abs(hoverX-x)<=6){ hovered={point,x,y}; }
    });
    ctx.stroke();
    if(hovered && hoverEvent){
      ctx.fillStyle='#c24f2a'; ctx.beginPath(); ctx.arc(hovered.x,hovered.y,4,0,Math.PI*2); ctx.fill();
      setTooltip(tooltip, hoverEvent, `<div><strong>${hovered.point.ts}</strong></div><div>权益 ${Number(hovered.point.equity).toFixed(6)}</div>`);
    } else if(hoverEvent){ setTooltip(tooltip, hoverEvent, ''); }
  };
  attachPanZoom(canvas, state, ()=>render());
  canvas.addEventListener('mousemove', (event)=>render(event.offsetX, event));
  canvas.addEventListener('mouseleave', ()=>{tooltip.style.display='none'; render();});
  render();
}
drawCandles(); drawEquity();
"""
