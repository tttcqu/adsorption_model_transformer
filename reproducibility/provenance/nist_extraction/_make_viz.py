import json
from pathlib import Path
import pandas as pd

out = Path(r'C:\Users\Administrator\.codex\visualizations\2026\09\10\01a089de-47f4-7f03-bd91-0866823e6682\nist-isodb-scatter-overview.html')
points_path = Path(r'E:\raspadata\totalset_all\nist_isodb_results\matched_isotherm_points.csv')
stats_path = Path(r'E:\raspadata\totalset_all\nist_isodb_results\gas_statistics.csv')
summary_path = Path(r'E:\raspadata\totalset_all\nist_isodb_results\matched_isotherm_summary.csv')

df = pd.read_csv(points_path)
summary = pd.read_csv(summary_path)
stats = pd.read_csv(stats_path)

for col in ['pressure_bar','adsorption_mol_kg','temperature_K']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
plot = df[(df.pressure_bar > 0) & (df.adsorption_mol_kg >= 0) & df.temperature_K.notna()].copy()
plot['adsorption_basis'] = plot['adsorption_basis'].fillna('unknown')
plot['match_grade'] = plot['match_grade'].fillna('')
plot['material'] = plot['nist_material_name'].fillna('')
plot['iso'] = plot['nist_isotherm_basename'].fillna('')
# stratified sample for inline size
samples=[]
for gas, g in plot.groupby('gas', sort=False):
    n = min(len(g), 280)
    samples.append(g.sample(n=n, random_state=42) if len(g)>n else g)
sample = pd.concat(samples, ignore_index=True) if samples else plot
sample = sample[['gas','pressure_bar','adsorption_mol_kg','temperature_K','adsorption_basis','material']].round({'pressure_bar':6,'adsorption_mol_kg':6,'temperature_K':2})
records = sample.to_dict('records')

stats_records = stats.to_dict('records')
# extra summaries
basis = df.groupby(['gas','adsorption_basis']).size().reset_index(name='points')
basis_records = basis.to_dict('records')
conv = df.groupby(['pressure_conversion_status','adsorption_conversion_status']).size().reset_index(name='points').sort_values('points', ascending=False).head(10).to_dict('records')
temp_ranges = plot.groupby('gas').temperature_K.agg(['min','median','max']).reset_index().round(2).to_dict('records')
meta = {
  'total_points': int(len(df)),
  'plottable_points': int(len(plot)),
  'sample_points': int(len(sample)),
  'isotherms': int(summary.shape[0]),
  'materials': int(summary['nist_material_hashkey'].nunique()) if 'nist_material_hashkey' in summary else None,
}

data_json = json.dumps({'points':records,'stats':stats_records,'basis':basis_records,'conv':conv,'temps':temp_ranges,'meta':meta}, ensure_ascii=False, separators=(',',':'))
html = f'''<div id="nist-isodb-scatter" class="nist-viz">
  <h2>NIST-ISODB matched isotherm scan</h2>
  <div class="viz-controls" aria-label="Chart controls">
    <label class="form-label">Gas <select id="gas-select" class="form-select"><option value="all">All gases</option></select></label>
    <label class="form-check"><input id="log-y" class="form-check-input" type="checkbox" checked><span class="form-check-label">Log adsorption axis</span></label>
    <label class="form-check"><input id="unknown-basis" class="form-check-input" type="checkbox" checked><span class="form-check-label">Show unknown basis</span></label>
  </div>
  <div class="viz-grid metrics" id="metrics"></div>
  <div class="chart-grid">
    <section>
      <h3>Pressure vs adsorption</h3>
      <div id="scatter-pa"></div>
    </section>
    <section>
      <h3>Temperature vs adsorption</h3>
      <div id="scatter-ta"></div>
    </section>
    <section>
      <h3>Coverage by gas</h3>
      <div id="coverage"></div>
    </section>
    <section>
      <h3>Adsorption basis mix</h3>
      <div id="basis"></div>
    </section>
  </div>
  <div class="tooltip" role="tooltip" hidden></div>
</div>
<style>
#nist-isodb-scatter {{ color: var(--foreground); }}
#nist-isodb-scatter .chart-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; align-items: start; }}
#nist-isodb-scatter section {{ min-width: 0; }}
#nist-isodb-scatter h2 {{ margin: 0 0 12px; }}
#nist-isodb-scatter h3 {{ margin: 10px 0 6px; font-weight: 500; }}
#nist-isodb-scatter .metrics {{ margin: 10px 0 12px; }}
#nist-isodb-scatter .tooltip {{ position: absolute; pointer-events: none; background: var(--popover); color: var(--popover-foreground); border: 1px solid var(--border); padding: 8px 10px; border-radius: 6px; max-width: 320px; font-size: 12px; z-index: 2; }}
#nist-isodb-scatter svg {{ width: 100%; height: auto; display: block; }}
#nist-isodb-scatter .axis-title, #nist-isodb-scatter .tick text, #nist-isodb-scatter .legend text {{ fill: var(--foreground); font-size: 12px; }}
#nist-isodb-scatter .grid line {{ stroke: var(--border); opacity: .7; }}
#nist-isodb-scatter .frame {{ fill: none; stroke: var(--border); }}
@media (max-width: 720px) {{ #nist-isodb-scatter .chart-grid {{ grid-template-columns: 1fr; }} }}
</style>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<script>
(() => {{
const data = {data_json};
const root = document.getElementById('nist-isodb-scatter');
const gasSelect = root.querySelector('#gas-select');
const logY = root.querySelector('#log-y');
const unknownBasis = root.querySelector('#unknown-basis');
const gases = Array.from(new Set(data.points.map(d => d.gas))).sort((a,b)=>a.localeCompare(b));
gases.forEach(g => gasSelect.appendChild(Object.assign(document.createElement('option'), {{value:g, textContent:g}})));
const series = ['var(--viz-series-1)','var(--viz-series-2)','var(--viz-series-3)','var(--viz-series-4)','var(--viz-series-5)','var(--viz-series-6)'];
const gasColor = new Map(gases.map((g,i)=>[g, series[i % series.length]]));
const basisShape = new Map([['absolute','circle'],['excess','triangle'],['unknown','square']]);
const tooltip = root.querySelector('.tooltip');
function filtered() {{
  return data.points.filter(d => (gasSelect.value === 'all' || d.gas === gasSelect.value) && (unknownBasis.checked || d.adsorption_basis !== 'unknown'));
}}
function val(v, digits=3) {{ return Number.isFinite(+v) ? d3.format(digits === 0 ? ',.0f' : ',.'+digits+'g')(+v) : ''; }}
function drawScatter(sel, rows, xField, yField, xLabel, yLabel, logX=false, logYScale=false) {{
  const host = root.querySelector(sel); host.innerHTML = '';
  const width = Math.max(320, host.clientWidth || 480), height = width < 430 ? 330 : 390;
  const margin = {{top: 18, right: 18, bottom: 52, left: 72}};
  const innerW = width - margin.left - margin.right, innerH = height - margin.top - margin.bottom;
  const svg = d3.select(host).append('svg').attr('viewBox', `0 0 ${{width}} ${{height}}`).attr('role','img').attr('aria-label', `${{xLabel}} by ${{yLabel}} scatter`);
  svg.append('title').text(`${{xLabel}} by ${{yLabel}}`);
  const g = svg.append('g').attr('transform', `translate(${{margin.left}},${{margin.top}})`);
  const xs = rows.map(d=>+d[xField]).filter(Number.isFinite); const ys = rows.map(d=>+d[yField]).filter(Number.isFinite);
  if (!xs.length || !ys.length) {{ g.append('text').attr('x', innerW/2).attr('y', innerH/2).attr('text-anchor','middle').attr('fill','var(--muted-foreground)').text('No plottable points'); return; }}
  const xExtent = d3.extent(xs), yExtent = d3.extent(ys);
  const x = logX ? d3.scaleLog().domain([Math.max(1e-6, xExtent[0]), xExtent[1]*1.08]).range([0, innerW]).nice() : d3.scaleLinear().domain(xExtent).nice().range([0, innerW]);
  const y = logYScale ? d3.scaleLog().domain([Math.max(1e-6, yExtent[0] || 1e-6), yExtent[1]*1.15 || 1]).range([innerH,0]).nice() : d3.scaleLinear().domain([Math.min(0,yExtent[0]), yExtent[1]*1.08]).nice().range([innerH,0]);
  const xAxis = d3.axisBottom(x).ticks(width < 430 ? 4 : 6, logX ? '~g' : undefined);
  const yAxis = d3.axisLeft(y).ticks(width < 430 ? 4 : 6, logYScale ? '~g' : undefined);
  g.append('g').attr('class','grid').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x).ticks(5).tickSize(-innerH).tickFormat('')).call(s=>s.select('.domain').remove());
  g.append('g').attr('class','grid').call(d3.axisLeft(y).ticks(5).tickSize(-innerW).tickFormat('')).call(s=>s.select('.domain').remove());
  g.append('rect').attr('class','frame').attr('data-chart-frame','true').attr('width',innerW).attr('height',innerH);
  g.append('g').attr('transform',`translate(0,${{innerH}})`).call(xAxis);
  g.append('g').call(yAxis);
  g.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',innerW/2).attr('y',innerH+42).attr('text-anchor','middle').text(xLabel);
  g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-54).attr('text-anchor','middle').text(yLabel);
  const symbol = d3.symbol().size(30).type(d => d.adsorption_basis === 'absolute' ? d3.symbolCircle : d.adsorption_basis === 'excess' ? d3.symbolTriangle : d3.symbolSquare);
  g.append('g').selectAll('path').data(rows).join('path')
    .attr('transform', d => `translate(${{x(+d[xField])}},${{y(+d[yField])}})`)
    .attr('d', symbol)
    .attr('fill', d => gasColor.get(d.gas) || 'var(--viz-series-1)')
    .attr('opacity', .62)
    .attr('stroke','var(--background)')
    .attr('stroke-width', .5)
    .on('pointerenter pointermove', (event,d) => {{
      tooltip.hidden = false;
      tooltip.style.left = (event.clientX - root.getBoundingClientRect().left + 12) + 'px';
      tooltip.style.top = (event.clientY - root.getBoundingClientRect().top + 12) + 'px';
      tooltip.innerHTML = `<strong>${{d.gas}}</strong> · ${{d.material || 'material n/a'}}<br>Pressure ${{val(d.pressure_bar)}} bar · Loading ${{val(d.adsorption_mol_kg)}} mol/kg<br>Temp ${{val(d.temperature_K)}} K · basis ${{d.adsorption_basis}}<br><span class="text-muted">${{d.iso}}</span>`;
    }})
    .on('pointerleave', () => tooltip.hidden = true);
  const legend = svg.append('g').attr('class','legend').attr('transform',`translate(${{margin.left}},${{height-10}})`);
  const basisItems = [['absolute','circle'],['excess','triangle'],['unknown','square']];
  basisItems.forEach((b,i)=>{{ legend.append('text').attr('x', i*95).attr('y',0).text(b[0]); legend.append('path').attr('transform',`translate(${{i*95-10}},-4)`).attr('d', d3.symbol().size(28).type(b[0]==='absolute'?d3.symbolCircle:b[0]==='excess'?d3.symbolTriangle:d3.symbolSquare)).attr('fill','var(--foreground)').attr('opacity',.7); }});
}}
function drawBars(sel, rows, xField, yField, label) {{
  const host = root.querySelector(sel); host.innerHTML = '';
  const width = Math.max(320, host.clientWidth || 480), height = 340;
  const margin = {{top: 12, right: 16, bottom: 78, left: 70}};
  const innerW = width-margin.left-margin.right, innerH=height-margin.top-margin.bottom;
  const svg=d3.select(host).append('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`).attr('role','img').attr('aria-label',label);
  const g=svg.append('g').attr('transform',`translate(${{margin.left}},${{margin.top}})`);
  const x=d3.scaleBand().domain(rows.map(d=>d[xField])).range([0,innerW]).padding(.18);
  const y=d3.scaleLinear().domain([0,d3.max(rows,d=>+d[yField])||1]).nice().range([innerH,0]);
  g.append('g').attr('class','grid').call(d3.axisLeft(y).ticks(5).tickSize(-innerW).tickFormat('')).call(s=>s.select('.domain').remove());
  g.append('rect').attr('class','frame').attr('width',innerW).attr('height',innerH);
  g.selectAll('rect.bar').data(rows).join('rect').attr('class','bar').attr('x',d=>x(d[xField])).attr('y',d=>y(+d[yField])).attr('width',x.bandwidth()).attr('height',d=>innerH-y(+d[yField])).attr('fill',(d,i)=>gasColor.get(d[xField])||series[i%series.length]).attr('opacity',.75)
    .append('title').text(d=>`${{d[xField]}}: ${{d[yField]}}`);
  g.append('g').attr('transform',`translate(0,${{innerH}})`).call(d3.axisBottom(x)).selectAll('text').attr('transform','rotate(-35)').attr('text-anchor','end');
  g.append('g').call(d3.axisLeft(y).ticks(5));
  g.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-innerH/2).attr('y',-52).attr('text-anchor','middle').text(label);
}}
function drawBasis(rows) {{
  const gas = gasSelect.value;
  let items = data.basis.filter(d => gas === 'all' || d.gas === gas);
  const rolled = Array.from(d3.rollup(items, v=>d3.sum(v,d=>+d.points), d=>d.adsorption_basis), ([basis,points])=>({{basis,points}})).sort((a,b)=>b.points-a.points);
  drawBars('#basis', rolled, 'basis', 'points', 'Data points');
}}
function updateMetrics(rows) {{
  const m = root.querySelector('#metrics'); m.innerHTML = '';
  const mats = new Set(rows.map(d=>d.material)).size;
  const iso = new Set(rows.map(d=>d.iso)).size;
  const maxP = d3.max(rows,d=>+d.pressure_bar), maxQ=d3.max(rows,d=>+d.adsorption_mol_kg);
  const cards = [['Shown points', rows.length.toLocaleString(), `${{data.meta.sample_points.toLocaleString()}} sampled from ${{data.meta.total_points.toLocaleString()}} matched points`], ['Isotherms', iso.toLocaleString(), `${{mats.toLocaleString()}} materials in current view`], ['Max pressure', val(maxP), 'bar'], ['Max loading', val(maxQ), 'mol/kg']];
  for (const c of cards) {{ const div=document.createElement('div'); div.className='card viz-stat'; div.innerHTML=`<div class="text-muted">${{c[0]}}</div><div class="viz-stat-value">${{c[1]}}</div><div class="text-muted">${{c[2]}}</div>`; m.appendChild(div); }}
}}
function update() {{
  const rows = filtered();
  updateMetrics(rows);
  drawScatter('#scatter-pa', rows, 'pressure_bar', 'adsorption_mol_kg', 'Pressure (bar)', 'Adsorption (mol/kg)', true, logY.checked);
  drawScatter('#scatter-ta', rows, 'temperature_K', 'adsorption_mol_kg', 'Temperature (K)', 'Adsorption (mol/kg)', false, logY.checked);
  const cov = data.stats.map(d=>({{gas:d.gas, points:+d.matched_point_count, isotherms:+d.matched_isotherm_count, materials:+d.matched_material_count}}));
  drawBars('#coverage', cov, 'gas', gasSelect.value === 'all' ? 'points' : 'isotherms', gasSelect.value === 'all' ? 'Matched points' : 'Matched isotherms');
  drawBasis(rows);
}}
[gasSelect,logY,unknownBasis].forEach(el=>el.addEventListener('change',update));
new ResizeObserver(update).observe(root);
update();
}})();
</script>'''
out.write_text(html, encoding='utf-8')
print(out)
print(out.stat().st_size)
