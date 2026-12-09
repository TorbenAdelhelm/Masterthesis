// Presentation only. Saved-field readers and statistical definitions stay authoritative.
const designState={stage:'area',risk:false,chart:'histogram',galleryMap:'sd',pending:false,definitionOpen:false};
const designMeasures={
 mean_warming_C:{title:'Average warming',short:'Average',description:'Average temperature change across the selected area.',formula:'mean(T − reference)',group:'average'},
 maximum_warming_C:{title:'Peak warming',short:'Peak',description:'Highest temperature change anywhere in the selected area.',formula:'max(T − reference)',group:'peak'},
 minimum_warming_C:{title:'Lowest warming',short:'Minimum',description:'Lowest temperature change anywhere in the selected area.',formula:'min(T − reference)',group:'other'},
 warming_area_m2:{title:'Affected area',short:'Area',description:'Area warmer than a temperature threshold you choose.',formula:'cell area × number of cells above the threshold',group:'area'},
 warming_fraction:{title:'Affected share',short:'Share',description:'Percentage of the selected area warmer than the threshold.',formula:'100 × affected cells / selected cells',group:'area'},
 spatial_variance_C2:{title:'Spatial variance',short:'Variance',description:'Temperature contrast between cells within each realization.',formula:'Var across selected cells in one field',group:'other'},
 spatial_sd_C:{title:'Spatial standard deviation',short:'Spatial SD',description:'Temperature contrast within each realization, expressed in °C.',formula:'SD across selected cells in one field',group:'other'}
};
function designIcon(name,size=18){
 const paths={area:'M4 4h5M4 4v5M20 4h-5M20 4v5M4 20h5M4 20v-5M20 20h-5M20 20v-5',
  chart:'M4 19V5m0 14h16M8 15v-4m5 4V7m5 8v-6',layers:'m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5',
  compare:'M4 7h16m-4-4 4 4-4 4M20 17H4m4-4-4 4 4 4',book:'M4 4h6l2 2 2-2h6v15h-6l-2 2-2-2H4V4Zm8 2v15',
  arrow:'M5 12h14m-5-5 5 5-5 5',save:'M5 4h12l3 3v13H4V4h1Zm3 0v6h8V4M8 20v-6h8v6',download:'M12 3v12m-4-4 4 4 4-4M4 16v5h16v-5',
  info:'M12 11v6m0-10v1',check:'m5 12 4 4L19 6',edit:'m4 16 12-12 4 4L8 20H4v-4Z',chevron:'m8 5 7 7-7 7'};
 return `<svg class="ui-icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${name==='info'?'<circle cx="12" cy="12" r="9"/>':''}<path d="${paths[name]||paths.area}"/></svg>`;
}
function designReference(settings=explorerSettings()){
 return settings.reference_mode==='background'?`Background · ${fmt(study.background,2)} °C`:settings.reference_mode==='custom'?`Fixed · ${fmt(settings.reference_C,3)} °C`:settings.reference_mode==='region_mean'?'Scenario mean':'Each field’s mean';
}
function designAreaText(selection=explorerState.selection){
 if(!selection)return 'No area selected';
 if(selection.type==='point')return `One cell · row ${Math.floor(selection.vertices[0][1])}, column ${Math.floor(selection.vertices[0][0])}`;
 if(selection.type==='polygon')return `Polygon · ${selection.vertices.length} vertices`;
 const [a,b]=selection.vertices;
 const width=b[0]-a[0],height=b[1]-a[1];
 return `${fmt(width,0)} × ${fmt(height,0)} cells · ${fmt(width*height*study.cell_size_m**2/1e6,4)} km²`;
}
function designSteps(){
 return `<nav class="design-steps" aria-label="Spatial analysis steps">${[['area','Choose an area','Where to evaluate'],['measure','Choose a measure','What to calculate'],['results','Review results','What the fields show']].map(([id,label,hint],i)=>`<button data-design-stage="${id}" ${id==='results'&&!explorerResult()&&designState.stage!=='results'?'disabled':''} aria-current="${designState.stage===id?'step':'false'}"><span class="design-step-number">${i+1}</span><span><b>${label}</b><small>${hint}</small></span>${designState.stage===id?'<span class="step-active-dot"></span>':''}</button>`).join('')}</nav>`;
}
function designMap(editable=true){
 const e=explorerState,input=e.domain==='input',r=explorerResult();
 const mapHelp=input?'Conditional uncertainty of the permeability model at each cell.':e.surface==='probability'?`Each cell’s chance of warming by more than ${e.level_C} °C. This differs from a limit on the regional measure.`:['sd','variance'].includes(e.surface)?'Cellwise variability across realizations. The cards above summarize the regional measure.':'Expected temperature at each cell, using the stated reference for warming.';
 return `<section class="panel design-map-panel"><div class="design-map-heading"><div><span class="design-overline">${input?'PERMEABILITY INPUT':'TEMPERATURE OUTPUT'}</span><h2>${editable?'Select your area':'Spatial view'}</h2></div><span class="design-muted-tag">${!editable&&r?r.n_cells.toLocaleString('en-GB')+' selected cells':explorerShape().join(' × ')+' cells'}</span></div>${!editable?`<p class="design-help design-map-help">${mapHelp}</p>`:''}
 ${editable?`<div class="design-drawing-tools" role="group" aria-label="Drawing tool">${[['point','Point'],['rectangle','Rectangle'],['polygon','Polygon']].map(([id,label])=>`<button data-explorer-tool="${id}" aria-pressed="${e.tool===id}">${label}</button>`).join('')}<button id="explorer-full">Full extent</button>${e.tool==='polygon'?'<button id="explorer-finish">Finish polygon</button>':''}</div>`:''}
 <div class="design-map-frame"><canvas id="explorer-canvas" width="720" height="720" tabindex="${editable?0:-1}" aria-label="${editable?'Draw a point, rectangle or polygon on the ensemble mean field':'Spatial statistic for the selected area'}"></canvas></div><div id="explorer-scale"></div>
 <div class="design-map-caption"><span id="explorer-coordinate">${editable?(e.tool==='point'?'Click a cell to select it.':e.tool==='polygon'?'Click vertices, then finish the polygon.':'Drag on the map to draw a rectangle.'):'Statistics across saved realizations'}</span><span>${study.cell_size_m} m / cell</span></div></section>`;
}
function designAreaPanel(){
 const e=explorerState;
 return `<aside class="panel design-area-panel"><span class="design-overline">ANALYSIS AREA</span><h2>${e.selection?'Your selection':'Choose where to look'}</h2><div class="design-selection-value">${esc(designAreaText())}</div><p class="design-help">${e.domain==='input'?'Inspect the conditional permeability model inside this selection.':'The same cells are evaluated in every saved temperature field.'}</p>
 <p class="design-area-name">${esc(state.region.name)}</p><button class="primary design-next" id="design-next-measure" ${!e.selection?'disabled':''}>${e.domain==='input'?'Analyze input variability':'Continue to measure'} ${designIcon('arrow')}</button>
 <details class="design-details"><summary>Area details & coordinates</summary><label class="design-field">Area name<input id="design-area-name" maxlength="80" value="${esc(state.region.name)}"></label><p id="explorer-selection">${esc(explorerSelectionText())}</p><label class="design-field">Column start, row start, column end, row end<input id="explorer-bounds" value="${(e.selection?.type==='rectangle'?e.selection.vertices.flat():[0,0,explorerShape()[1],explorerShape()[0]]).join(', ')}"></label><button id="explorer-bounds-apply">Apply rectangle</button><p class="design-help">Native cell-edge coordinates. Row zero is at the bottom.</p></details></aside>`;
}
function designMeasurePanel(){
 const e=explorerState,q=explorerQois.find(q=>q.id===e.qoi),m=designMeasures[e.qoi],area=m.group==='area';
 return `<section class="panel design-measure-panel"><div class="design-section-heading"><span class="design-overline">ANALYSIS QUESTION</span><h2>What would you like to understand?</h2><p>Choose one measure. Each realization contributes one value.</p></div>
 <div class="design-measure-cards" role="group" aria-label="Analysis measure">${[['mean_warming_C','average','chart'],['maximum_warming_C','peak','layers'],['warming_area_m2','area','area']].map(([id,group,icon])=>{const d=designMeasures[id];return `<button data-design-measure="${id}" aria-pressed="${m.group===group}"><span class="design-choice-icon">${designIcon(icon,22)}</span><b>${d.title}</b><small>${d.description}</small><span class="design-choice-mark">${m.group===group?designIcon('check',15):''}</span></button>`}).join('')}</div>
 ${m.group==='other'||e.qoi==='warming_fraction'?`<div class="design-measure-description"><b>${esc(m.title)}</b><span>${esc(m.description)}</span><span class="design-unit">${q.unit}</span></div>`:''}
 ${area?`<div class="design-threshold-slot">${designIntensityField('Count cells warmer than [°C]')}<p class="design-help">Temperature change above the selected reference. All affected patches count.</p></div>`:''}
 <div class="design-risk-toggle"><label><input id="design-risk-toggle" type="checkbox" ${designState.risk?'checked':''}><span><b>Assess a limit</b><small>Also estimate how often this measure exceeds a value you choose.</small></span></label></div>
 <div class="design-limit-field" ${designState.risk?'':'hidden'}><label class="design-field">${esc(m.title)} limit [${q.unit}]<input id="explorer-limit" type="number" step="any" value="${e.limit}"></label><p class="design-help">Strictly greater than this limit. The result includes the event count and a Monte Carlo confidence interval.</p></div>
 <details class="design-details design-definition" ${designState.definitionOpen?'open':''}><summary>Reference & additional measures <span>${esc(designReference())}</span></summary><div class="design-definition-grid"><label class="design-field">Temperature reference<select id="explorer-reference"><option value="background">Study background · ${study.background} °C</option><option value="custom">User-defined fixed temperature</option><option value="region_mean">Each scenario’s fixed regional mean</option><option value="draw_mean">Each field’s own regional mean</option></select></label>${e.reference_mode==='custom'?`<label class="design-field">Reference temperature [°C]<input id="explorer-reference-value" type="number" step="any" value="${e.reference_C}"></label>`:''}
 <label class="design-field">Specific measure<select id="explorer-qoi">${explorerQois.map(v=>option(v.id,designMeasures[v.id].title)).join('')}</select></label>${!area?designIntensityField('Cell threshold for spatial maps [°C]'):''}</div><p class="design-help">${e.reference_mode==='draw_mean'?'Each field is centred on its own regional mean. Its average excess is zero by construction.':e.reference_mode==='region_mean'?'Each scenario has its own fixed reference. Absolute temperature shifts are removed from comparisons.':'Warming = temperature − reference. Original temperature predictions remain unchanged.'}</p><p class="design-formula">${esc(m.formula)}</p></details></section>`;
}
function designIntensityField(label){return `<label class="design-field">${label}<input id="explorer-level" type="number" step="any" value="${explorerState.level_C}"></label>`}
function designContextControls(mapVisible){
 const e=explorerState,input=e.domain==='input',r=explorerResult();
 return `<div class="design-context-controls ${designState.stage!=='area'?'is-compact':''}"><label class="design-field">Scenario<select id="explorer-case">${study.cases.map(v=>option(v.id,`${names[v.family]} · ${v.observations} readings`)).join('')}</select></label><label class="design-field" ${designState.stage==='area'?'':'hidden'}>Field<select id="explorer-domain"><option value="output">Temperature output</option><option value="input">Input log-permeability</option></select></label><label class="design-field design-layer-control" ${mapVisible?'':'hidden'}>Map layer<select id="explorer-surface"><option value="context_mean">${input?'Conditional mean':'Mean temperature'}</option><option value="sd">Pointwise standard deviation</option><option value="variance">Pointwise variance</option>${!input&&r?'<option value="mean">Mean warming</option><option value="probability">Cell exceedance probability</option>':''}</select></label></div>`;
}
function designExplorerPage(){
 const e=explorerState,c=explorerCase(),r=explorerResult();e.caseId=c.id;
 if(designState.pending&&!e.busy){designState.pending=false;if(r){designState.stage='results';e.tab=e.domain==='input'?'maps':'distribution';if(e.domain==='input')e.surface='sd';designScrollTop()}}
 const stage=designState.stage,input=e.domain==='input',mapResult=stage==='results'&&!!r&&['maps','spread','clusters','design'].includes(e.tab),mapVisible=stage==='area'||mapResult;
 return `<div class="spatial-explorer design-explorer" data-stage="${stage}"><header class="design-page-heading"><div><span class="design-overline">SPATIAL ANALYSIS</span><h1>${stage==='results'?'Analysis results':stage==='measure'?'Define your analysis':'Spatial uncertainty'}</h1><p>${stage==='area'?'Start with the area you want to understand.':stage==='measure'?'Turn a spatial question into a clear, repeatable measure.':'Review the distribution, explore the map, or compare scenarios.'}</p></div><div class="design-study-label"><b>${esc(study.reference)}</b><span>${c.n} saved realizations</span></div></header>
 ${stage==='results'?`<div class="design-result-config">${designSteps()}${designContextControls(mapVisible)}</div>`:designSteps()+designContextControls(mapVisible)}<div id="design-feedback" class="design-feedback" role="status" ${e.error?'':'hidden'}>${e.error?esc(e.message):''}</div>
 ${stage!=='area'?`<div class="design-result-scope"><div class="design-scope-ribbon"><span>${designIcon('area')}<b>${esc(state.region.name)}</b><small>${esc(designAreaText())}</small></span>${!input?`<span><b>${esc(designMeasures[e.qoi].title)}</b><small>${esc(designReference())}</small></span>`:''}<button data-design-stage="area">${designIcon('edit',14)} Edit area</button></div>${stage==='results'?designResultActions(input,r):''}</div>`:''}
 <div class="design-area-layout" ${stage==='area'?'':'hidden'}>${stage==='area'?designMap(true):''}${designAreaPanel()}</div>
 <div ${stage==='measure'&&!input?'':'hidden'}>${designMeasurePanel()}</div>
 ${stage!=='area'&&!mapResult?`<div hidden>${designMap(false)}</div>`:''}
 <div class="design-compute-actions explorer-definition" ${stage==='measure'||stage==='results'&&!r?'':'hidden'}><div><button id="explorer-analyze" class="primary" ${e.busy||!e.selection?'disabled':''}>${e.busy?'Analyzing saved fields…':r?'Review results':stage==='results'?'Reload analysis':'Run analysis'} ${designIcon('arrow')}</button><p id="explorer-status" class="design-compute-status" role="status">${esc(e.busy?e.message:stage==='results'?'Your setup is restored. Reload results from the saved study.':'Uses saved fields. No new model evaluations.')}</p>${e.busy?`<progress value="${e.progress}" max="1"></progress>`:''}</div></div>
 <div id="explorer-evidence" ${stage==='results'?'':'hidden'}>${stage==='results'&&r?designExplorerResults(r):stage==='results'?'<section class="panel design-empty"><span class="design-empty-icon">'+designIcon('chart',28)+'</span><h2>Ready to reload your analysis</h2><p>Your area, measure and scenario are restored. Numerical results will appear here after reloading.</p></section>':''}</div>
 <div id="workspace-status" class="workspace-job" role="status">${stage==='results'&&e.busy?esc(e.message):''}</div></div>`;
}
function designResultActions(input,r){return `<div class="design-result-actions"><button data-design-stage="measure">${designIcon('edit',15)} Edit measure</button>${!input?'<button id="explorer-compare-region">'+designIcon('compare',16)+' Compare scenarios</button>':''}${r?`<details class="design-export"><summary>${designIcon('download',16)} Export</summary><div><button id="explorer-export">Analysis JSON</button>${!input?`<a href="/api/regions/${explorerState.job}.csv" download>Realizations CSV</a>`:''}</div></details>`:''}</div>`}
function designKpi(label,value,unit,detail,primary=false){return `<article class="design-kpi ${primary?'is-primary':''}"><span>${label}</span><div><strong>${value}</strong>${unit?`<small>${unit}</small>`:''}</div><p>${detail}</p></article>`}
function designResultTabs(input){
 const e=explorerState;
 const choices=input?[['maps','Spatial view'],['spread','Input variability']]:[['distribution','Distribution'],['maps','Spatial view'],['influence','Input relationships'],['experiments','Model experiments']];
 const extra=input?[['clusters','Connected areas'],['design','New-measurement planning']]:[['spread','Variance & SD details'],['clusters','Connected areas']];
 return `<nav class="design-result-tabs" aria-label="Result views">${choices.map(([id,label])=>`<button data-explorer-tab="${id}" aria-pressed="${e.tab===id}">${label}</button>`).join('')}<details class="design-more"><summary>${extra.find(([id])=>id===e.tab)?.[1]||'More analyses'}</summary><div>${extra.map(([id,label])=>`<button data-explorer-tab="${id}" aria-pressed="${e.tab===id}">${label}</button>`).join('')}</div></details></nav>`;
}
function designExplorerResults(r){
 const e=explorerState,input=r.domain==='input',q=explorerQois.find(v=>v.id===e.qoi),s=r.statistics[q.id];
 let cards;
 if(input)cards=designKpi('Average log-permeability',fmt(r.summary.mean_log10_k,4),'log10(k/m²)','Conditional mean in the selected area.',true)+designKpi('Typical input uncertainty',fmt(r.cell_spread.rms_cell_sd,4),'log10(k/m²)','RMS pointwise standard deviation.')+designKpi('Selected area',fmt(r.area_m2/1e6,3),'km²',`${r.n_cells.toLocaleString('en-GB')} native cells.`);
 else {
  cards=designKpi('Expected '+designMeasures[e.qoi].title.toLowerCase(),fmt(s.mean*q.scale,3),q.unit,`Average across ${r.n} realizations.`,true)+designKpi('90% modeled range',`${fmt(s.q05*q.scale,3)} – ${fmt(s.q95*q.scale,3)}`,q.unit,'5th to 95th percentiles of the realizations.')+designKpi('Variability across realizations',fmt(s.sd*q.scale,4),q.unit==='%'?'percentage points':q.unit,'Standard deviation of the selected measure.');
  if(designState.risk){const k=r.samples[q.id].filter(v=>v*q.scale>explorerEffectiveLimit(q,r)).length;cards+=designKpi('Exceeds your limit',percent(k/r.n),'',`${k} of ${r.n} realizations · limit ${fmt(e.limit)} ${q.unit}`)}
 }
 let content;
 if(e.tab==='clusters')content=designMap(false)+`<section class="panel design-results-panel">${explorerClusters(r)}</section>`;
 else if(e.tab==='design'&&input)content=designMap(false)+`<section class="panel design-results-panel">${explorerDesign(r)}</section>`;
 else if(e.tab==='influence'&&!input)content=explorerInfluence(r);
 else if(e.tab==='experiments'&&!input)content=scanExperimentPage(r);
  else if(e.tab==='spread')content=designMap(false)+`<section class="panel design-results-panel">${explorerSpread(r)}</section>`;
 else if(e.tab==='maps')content=designMap(false)+(!input?`<details class="design-details design-joint-events"><summary>Cellwise and whole-area exceedance</summary><p>Cell threshold: ${fmt(e.level_C)} °C above ${esc(designReference())}. These events differ from a limit on the selected regional measure.</p><div class="design-event-pair">${['any_cell','all_cells'].map(id=>{const z=r.events[id];return `<div><span>${id==='any_cell'?'At least one selected cell':'Every selected cell'}</span><strong>${percent(z.probability)}</strong><small>Exact MC 95% · ${z.ci95.map(percent).join(' – ')}</small></div>`}).join('')}</div></details>`:'');
 else content=designDistribution(r,q);
  return `${e.tab==='experiments'?'':`<div class="design-kpis ${designState.risk&&!input?'has-risk':''}">${cards}</div>`}${designResultTabs(input)}<section class="${['maps','spread','clusters','design'].includes(e.tab)?'design-map-result':'panel design-results-panel'}">${content}</section>${!input?designTechnicalDetails(r,q):''}${explorerComparisons()}`;
}
function designHistogram(values,bins=24){
 const [lo,hi]=extent(values),counts=Array(bins).fill(0);
 for(const value of values)counts[Math.min(bins-1,Math.max(0,Math.floor((value-lo)/(hi-lo)*bins)))]++;
 return {lo,hi,counts};
}
function designDistribution(r,q){
 const e=explorerState,x=r.samples[q.id].map(v=>v*q.scale),s=r.statistics[q.id],w=Math.max(280,Math.min(1100,(document.querySelector('#content')?.getBoundingClientRect().width||960)-56)),h=310,left=64,right=25,top=24,bottom=53;
 const histogram=designHistogram(x),domain=designState.risk?extent([...x,e.limit]):[histogram.lo,histogram.hi];
 const max=designState.chart==='cdf'?1:Math.max(...histogram.counts)/x.length*1.18;
 const X=v=>left+(v-domain[0])/(domain[1]-domain[0])*(w-left-right),Y=v=>h-bottom-v/max*(h-top-bottom);
 let body=`<rect x="${X(s.q05*q.scale)}" y="${top}" width="${Math.max(0,X(s.q95*q.scale)-X(s.q05*q.scale))}" height="${h-top-bottom}" fill="#edf3f7"/>`;
 ticks(0,max,5).forEach(v=>body+=line(left,Y(v),w-right,Y(v),'stroke="#e8edf2" stroke-width="1"')+text(left-12,Y(v)+4,percent(v),'text-anchor="end"'));
 ticks(...domain,5).forEach(v=>body+=text(X(v),h-bottom+22,fmt(v,3),'text-anchor="middle"'));
 if(designState.chart==='cdf'){
  const sorted=[...x].sort((a,b)=>a-b);let path=`M${X(sorted[0])} ${Y(0)}`;
  sorted.forEach((v,i)=>path+=`H${X(v)}V${Y((i+1)/sorted.length)}`);
  body+=`<path d="${path}" fill="none" stroke="#167b8b" stroke-width="2.5"/>`;
 }else histogram.counts.forEach((count,i)=>{
  const a=histogram.lo+i*(histogram.hi-histogram.lo)/histogram.counts.length,b=histogram.lo+(i+1)*(histogram.hi-histogram.lo)/histogram.counts.length;
  body+=`<rect x="${X(a)+1.5}" y="${Y(count/x.length)}" width="${Math.max(1,X(b)-X(a)-3)}" height="${Y(0)-Y(count/x.length)}" rx="2" fill="#237b8d" opacity=".88"><title>${count} of ${x.length} realizations · ${fmt(a,4)} to ${fmt(b,4)} ${esc(q.unit)}</title></rect>`;
 });
 body+=line(X(s.mean*q.scale),top,X(s.mean*q.scale),h-bottom,'stroke="#21354d" stroke-width="1.5" stroke-dasharray="4 4"');
 if(designState.risk)body+=line(X(e.limit),top,X(e.limit),h-bottom,'stroke="#b26b36" stroke-width="2" stroke-dasharray="5 4"');
 body+=text((left+w-right)/2,h-9,`${designMeasures[q.id].title} [${q.unit}]`,'text-anchor="middle" class="axis-title"');
 return `<div class="design-chart-heading"><div><span class="design-overline">${r.n} REALIZATIONS · ONE MEASURE</span><h2>${designMeasures[q.id].title} distribution</h2></div><div class="design-segmented" role="group" aria-label="Distribution chart"><button data-design-chart="histogram" aria-pressed="${designState.chart==='histogram'}">Histogram</button><button data-design-chart="cdf" aria-pressed="${designState.chart==='cdf'}">Cumulative</button></div></div><p class="design-chart-explanation">${designState.chart==='cdf'?'The curve shows the share of realizations at or below each value.':'Bar heights show the share of realizations in each value range.'}</p><div class="chart">${svg(w,h,body,designState.chart==='cdf'?'Cumulative distribution of the selected measure':'Histogram of the selected measure')}</div><div class="design-chart-legend"><span><i class="legend-band"></i>Middle 90% of realizations</span><span><i class="legend-mean"></i>Expected value</span>${designState.risk?'<span><i class="legend-limit"></i>Your limit</span>':''}</div>`;
}
function designTechnicalDetails(r,q){
 const s=r.statistics[q.id],scale=v=>fmt(v*q.scale,6),e=explorerState;
 const risk=designState.risk?(()=>{const k=r.samples[q.id].filter(v=>v*q.scale>explorerEffectiveLimit(q,r)).length;return `<tr><td>Limit exceedance</td><td>${k}/${r.n} · ${percent(k/r.n)}</td></tr><tr><td>Wilson 95% Monte Carlo interval</td><td>${explorerWilson(k,r.n).map(percent).join(' – ')}</td></tr>`})():'';
 return `<details class="design-details design-technical"><summary>Statistical detail & interpretation</summary><p>${esc(designMeasures[q.id].description)} ${esc(explorerReference())}.</p><div class="table-wrap"><table><tbody><tr><td>Mean</td><td>${scale(s.mean)} ${q.unit}</td></tr><tr><td>Standard deviation across realizations</td><td>${scale(s.sd)} ${q.unit==='%'?'percentage points':q.unit}</td></tr><tr><td>Variance across realizations</td><td>${fmt(s.variance*q.scale*q.scale,7)} (${q.unit})²</td></tr><tr><td>Monte Carlo standard error of the mean</td><td>${scale(s.sem)} ${q.unit}</td></tr>${s.mean_ci95?`<tr><td>Approximate 95% interval for the mean</td><td>${s.mean_ci95.map(scale).join(' – ')} ${q.unit}</td></tr>`:''}${risk}</tbody></table></div><p>Realization spread describes modeled variability. Monte Carlo error describes estimation precision; the two are different. Probability intervals concern a fixed chosen event and do not correct an interactive search.</p><p>Results condition on the field law and a fixed LGCNN. Each kernel has its own synthetic truth and readings. Independent-truth calibration and simulator discrepancy are outside this study.</p></details>`;
}
function wireDesignExplorer(){
 if(state.view!=='explore')return;
 const e=explorerState;
 document.querySelectorAll('[data-design-stage]').forEach(b=>b.onclick=()=>designGoTo(b.dataset.designStage));
 document.querySelectorAll('[data-design-measure]').forEach(b=>b.onclick=()=>{
  const next=b.dataset.designMeasure;if(next!==e.qoi){e.qoi=next;e.limit=next==='warming_area_m2'?1:.1}render();
 });
 if($('design-next-measure'))$('design-next-measure').onclick=()=>{
  if(!e.selection)return;if(e.domain==='input'){designState.pending=true;explorerRun()}else designGoTo('measure');
 };
 if($('design-area-name'))$('design-area-name').oninput=event=>{state.region.name=event.target.value.trim()||'Selected area';saveAnalysisSession()};
 if($('design-risk-toggle'))$('design-risk-toggle').onchange=event=>{designState.risk=event.target.checked;render()};
 const definition=document.querySelector('.design-definition');if(definition)definition.ontoggle=event=>{designState.definitionOpen=event.target.open;saveAnalysisSession()};
 const domainChange=$('explorer-domain').onchange;if(domainChange)$('explorer-domain').onchange=event=>{designState.stage='area';domainChange(event);designScrollTop()};
 if($('explorer-analyze'))$('explorer-analyze').onclick=()=>{
  if(e.busy||!e.selection)return;
  if(explorerResult()){e.tab=e.domain==='input'?'maps':'distribution';designGoTo('results')}
  else{designState.pending=true;explorerRun()}
 };
 if(designState.stage!=='area')$('explorer-canvas').style.pointerEvents='none';
 wireDesignResults();
}
function designScrollTop(){if(typeof window!=='undefined')window.scrollTo({top:0,behavior:'instant'})}
function designGoTo(stage){designState.stage=stage;render();designScrollTop()}
function wireDesignResults(){
 document.querySelectorAll('[data-design-chart]').forEach(b=>b.onclick=()=>{designState.chart=b.dataset.designChart;render()});
 document.querySelectorAll('.design-result-tabs [data-explorer-tab]').forEach(b=>b.onclick=()=>{
   explorerState.tab=b.dataset.explorerTab;if(['maps','spread'].includes(explorerState.tab)&&explorerState.surface==='context_mean')explorerState.surface='sd';render();
 });
 // Keep expensive prospective validation out of the default relationship view.
 for(const node of document.querySelectorAll('.influence-followup'))if(node.parentElement?.tagName!=='DETAILS'){
  const details=document.createElement('details'),summary=document.createElement('summary');details.className='design-details';summary.textContent='Validate a proposed measurement';node.before(details);details.append(summary,node);
 }
}
function designRefreshEvidence(){
 const host=$('explorer-evidence'),r=explorerResult();if(host)host.innerHTML=designState.stage==='results'&&r?designExplorerResults(r):'';
 wireExplorerResults();wireDesignResults();saveAnalysisSession();
}
function designSessionMarkup(open){
 return `<details class="design-session" ${open?'open':''}><summary>${designIcon('save',16)} Session</summary><div class="design-session-popover"><h3>Analysis session</h3><span class="design-autosave"><i></i> Setup saved automatically</span><p>Keep the area, measures and selected scenarios. Results reload from the saved study.</p><button id="session-export">${designIcon('download',15)} Export session JSON</button><label class="design-field">Restore a session<input id="session-import" type="file" accept=".json,application/json" ${explorerState.busy||state.region.busy?'disabled':''}></label><p id="session-status" role="status">${esc(analysisSession.message)}</p></div></details>`;
}
function designWizardHeader(){
 const l=state.lab;
 return `<header class="design-page-heading"><div><span class="design-overline">SCENARIO COMPARISON</span><h1>Scenario comparison</h1><p>One area and one measure, evaluated under different information states.</p></div><button id="comparison-open-spatial">${designIcon('area',16)} Spatial workspace</button></header><nav class="design-steps" aria-label="Analysis steps">${[[1,'Choose an area','Keep the evaluation fixed'],[2,'Select scenarios','Choose kernels and readings'],[3,'Compare results','Inspect separate distributions']].map(([step,label,hint])=>`<button data-wizard-step="${step}" aria-current="${l.step===step?'step':'false'}" ${step===3&&!l.ready||step===2&&!state.region.selection?'disabled':''}><span class="design-step-number">${step}</span><span><b>${label}</b><small>${hint}</small></span></button>`).join('')}</nav>`;
}
function designWizardContext(){
 const q=labQuantity(),cases=wizardCases(),l=state.lab;
 return `<div class="design-scope-ribbon"><span title="${esc(regionSelectionText())}">${designIcon('area')}<b>${esc(q.scope)}</b></span><span><b>${esc(q.label)}</b><small>${q.unit} · ${l.spatialDefinition?esc(designReference(l.spatialDefinition.settings)):esc('Background · '+study.background+' °C')}</small></span><span class="design-case-count">${cases.length} scenario${cases.length===1?'':'s'}</span></div>`;
}
function designComparisonScope(){
 const q=labQuantity(),r=state.region,l=state.lab,original=legacyWizardScope(),cut=original.lastIndexOf('<footer class="wizard-footer">');
 const editor=original.slice(0,cut)+'</section>',footer=original.slice(cut,original.lastIndexOf('</section>')).replace('Next: configurations →','Select scenarios →');
 return `<section class="panel design-confirm-area"><span class="design-overline">SHARED ANALYSIS SETUP</span><h2>Confirm the area and measure.</h2><p>Use the same area across every scenario. Edit it here only if your comparison needs a different scope.</p><div class="design-confirm-grid"><div><span>Area</span><strong>${esc(r.name)}</strong><small>${esc(designAreaText(r.selection))}</small></div><div><span>Measure</span><strong>${esc(q.label)}</strong><small>${q.unit}</small></div><div><span>Reference</span><strong>${esc(l.spatialDefinition?designReference(l.spatialDefinition.settings):'Background · '+study.background+' °C')}</strong></div></div><button id="design-comparison-edit-area">${designIcon('edit',15)} Edit in spatial workspace</button><details class="design-details"><summary>Presets & detailed area controls</summary>${editor}</details>${footer}</section>`;
}
function designFieldsPage(){
 const c=selected(),source=study.spatial,draws=state.fieldMode==='draws';
 const toolbar=`<div class="design-library-toolbar"><div class="design-segmented" role="group" aria-label="Field library view"><button data-field-mode="draws" aria-pressed="${draws}">Individual fields</button><button data-field-mode="summaries" aria-pressed="${!draws}">Uncertainty maps</button></div>${draws?`<div class="design-draw-nav"><button id="sample-prev" aria-label="Previous draw">←</button><label>Realization <input id="sample-number" type="number" min="1" max="${c.n}" value="${state.sample}"></label><span>of ${c.n}</span><button id="sample-next" aria-label="Next draw">→</button><input id="sample-slider" aria-label="Selected draw" type="range" min="1" max="${c.n}" value="${state.sample}"></div>`:''}</div>`;
 if(draws){
  const field=role=>{const input=role.startsWith('input'),i=source.roles.indexOf(role),shape=input?study.input_shape:source.native_temperature_shape,native=c.native_views[String(state.sample-1)]?.[role];return imageCard(role==='input'?'Permeability input':role==='output'?'Temperature output':source.labels[i],`${shape.map(n=>fmt(n*study.cell_size_m/1000,2)).join(' × ')} km · ${role==='input'||role==='output'?'96 × 96 preview':'diagnostic preview'}`,source.limits[role],paletteGradient(role),`<canvas data-role="${role}" width="${source.tile}" height="${source.tile}" aria-label="${esc(source.labels[i])} for draw ${state.sample}"></canvas>`,native?`<a href="${native}" target="_blank" rel="noreferrer">Open native image ${designIcon('arrow',12)}</a>`:'');};
  return toolbar+`<div class="design-field-pair">${field('input')}${field('output')}</div><details class="design-details design-field-diagnostics"><summary>Reference errors & field deviations</summary><p class="design-help">Errors compare against the hidden reference. Deviations compare against the analytical input mean or empirical output mean.</p><div class="field-grid">${['input_error','output_error','input_deviation','output_deviation'].map(field).join('')}</div></details><p class="design-library-note">Paired input and output from the same realization. Native extents differ; enlarging a preview adds no spatial detail.</p>`;
 }
 if(!study.maps.length)return toolbar+'<section class="panel design-empty"><h2>No statistical maps available</h2><p>Generate the saved map products to inspect spatial uncertainty.</p></section>';
 const m=study.maps.find(m=>m.id===designState.galleryMap)||study.maps[0],item=c.maps[m.id];
 return toolbar+`<div class="design-library-map-select"><label class="design-field">Spatial statistic<select id="design-gallery-statistic">${study.maps.map(v=>option(v.id,v.label)).join('')}</select></label><p>Colour scales are shared across scenarios for each statistic.</p></div><div class="design-library-map">${imageCard(`${m.label} [${m.unit}]`,`${item.shape.join(' × ')} native cells`,m.limits,`linear-gradient(to right,${m.palette.join(',')})`,`<img src="${item.url}" alt="${esc(m.label)}" data-zoom="${item.url}" data-title="${esc(m.label)}" data-description="Statistical-map preview with native array available">`,`<a href="${item.native_url}" download>Download native array ${designIcon('download',13)}</a>`)}</div>`;
}
function designMethodsPage(){
 return `<div class="design-methods-intro"><span class="design-overline">EVIDENCE & DEFINITIONS</span><h2>Read the results in context.</h2><p>These ensembles describe propagated permeability uncertainty under a declared field law and a fixed LGCNN.</p></div><div class="design-kpis">${designKpi('Scenarios',String(study.cases.length),'','Separate kernels and reading counts.',true)}${designKpi('Realizations per scenario',String(study.n_samples),'','Equal-weight complete temperature fields.')}${designKpi('Hidden truths per kernel',String(study.n_truths),'','One truth does not establish calibration.')}</div>
 <section class="panel design-methods-list"><h2>How to interpret the analysis</h2>${[['spread','Modeled variability'],['mean_ci','Precision of the expected value'],['quantile_ci','Precision of percentiles'],['risk','Threshold events'],['pairs','Comparing scenarios'],['decisions','Limits and decision criteria'],['tails','Tail severity'],['limits','Evidence and validation limits']].map(([key,label])=>`<details class="design-details"><summary>${label}</summary><p>${esc(study.methods[key])}</p></details>`).join('')}</section>
 <details class="panel design-details design-provenance"><summary>Data, geometry & provenance</summary><p>Cell size ${study.cell_size_m} m · input ${study.input_shape.join(' × ')} · output ${regionShape().join(' × ')} · background ${study.background} °C.</p><div class="design-data-links"><a href="qoi_summary.csv" download>Scalar summaries CSV</a><a href="qoi_samples.csv" download>Scalar realizations CSV</a><a href="analysis.json" download>Complete analysis JSON</a><a href="viewer_manifest.json" download>Verification record</a><a href="${study.original_browser_url}" target="_blank" rel="noreferrer">Original field viewer</a></div><p class="design-help">CSV preserves native stored units. Receptor values are absolute temperatures; area values are in m². Displayed values may use warming and km².</p><p class="code">Study ${esc(study.study_id)} · model revision ${esc(study.code_commit)}</p></details>`;
}
function wireDesignShell(){
 if($('design-study-reference'))$('design-study-reference').textContent=study.reference;
 if(state.view==='fields'&&$('design-gallery-statistic')){$('design-gallery-statistic').value=(study.maps.find(m=>m.id===designState.galleryMap)||study.maps[0]).id;$('design-gallery-statistic').onchange=event=>{designState.galleryMap=event.target.value;render()}}
 if(state.view==='explore')wireDesignExplorer();
 if($('design-comparison-edit-area'))$('design-comparison-edit-area').onclick=()=>{designState.stage='area';openComparisonInSpatial();designScrollTop()};
}
function designContextError(){
 const e=explorerState;e.error=true;e.contextError=true;e.message='Field data is unavailable. Open this dashboard through the local study server.';
 const node=$('design-feedback');if(node){node.hidden=false;node.textContent=e.message}
}
function designContextReady(){
 if(explorerState.contextError){explorerState.error=false;explorerState.contextError=false;const node=$('design-feedback');if(node)node.hidden=true}
}
function designMapCamera(bbox){
 const [r0,r1,c0,c1]=bbox,side=Math.max(r1-r0,c1-c0,1)*1.12;
 return {x:(c0+c1-side)/2,y:(r0+r1-side)/2,side};
}
function designPaintExplorer(){
 const e=explorerState,r=explorerResult(),canvas=$('explorer-canvas');
 if(designState.stage!=='results'||!r||!canvas||!e.image?.regional)return false;
 const ctx=canvas.getContext('2d'),camera=designMapCamera(r.bbox),X=x=>(x-camera.x)/camera.side*canvas.width,Y=y=>(1-(y-camera.y)/camera.side)*canvas.height;
 ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#edf1f5';ctx.fillRect(0,0,canvas.width,canvas.height);
 const [r0,r1,c0,c1]=r.bbox,place=image=>ctx.drawImage(image,X(c0),Y(r1),X(c1)-X(c0),Y(r0)-Y(r1));
 place(e.image.image);if(e.overlay)place(e.overlay);
 const p=e.selection?.vertices;if(p?.length){ctx.beginPath();ctx.strokeStyle='#fff';ctx.lineWidth=2;
  if(e.selection.type==='point')ctx.rect(X(c0),Y(r1),X(c1)-X(c0),Y(r0)-Y(r1));
  else if(e.selection.type==='rectangle')ctx.rect(X(p[0][0]),Y(p[1][1]),X(p[1][0])-X(p[0][0]),Y(p[0][1])-Y(p[1][1]));
  else{p.forEach((v,i)=>i?ctx.lineTo(X(v[0]),Y(v[1])):ctx.moveTo(X(v[0]),Y(v[1])));ctx.closePath()}ctx.stroke();
 }
 const m=e.image.source,prob=e.surface==='probability',factor=prob?100:1,colors=m.palette.map(v=>`rgb(${v.slice(0,3).map(c=>Math.round(c*255)).join(',')})`);
 const label=e.surface==='sd'?'Pointwise standard deviation':e.surface==='variance'?'Pointwise variance':prob?`Cells above ${e.level_C} °C change`:e.domain==='input'?'Conditional mean log-permeability':'Mean temperature change';
 $('explorer-scale').innerHTML=`<div class="scale" style="background:linear-gradient(to right,${colors.join(',')})"></div><div class="scale-labels"><span>${fmt(m.limits[0]*factor,5)}</span><span>${esc(label)} [${prob?'%':esc(m.unit)}]</span><span>${fmt(m.limits[1]*factor,5)}</span></div>`;
 $('explorer-coordinate').textContent=r.n_cells===1?'One native cell':`${e.image.image.naturalWidth} × ${e.image.image.naturalHeight} display sites · selected area`;
 return true;
}
