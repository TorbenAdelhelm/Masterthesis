// New model experiments are explicitly planned; viewing never launches inference.
const scanState={scope:'output',grid:4,draws:16,backgrounds:1,taper_fraction:.15,expansion:1,seed:271828,bbox:null,plan:null,result:null,files:{},selected:null,surface:'output_mean_change',sort:'field_rms',message:''};
function scanInvalidate(){for(const u of Object.values(scanState.files))URL.revokeObjectURL(u);Object.assign(scanState,{plan:null,result:null,files:{},selected:null,message:''})}
function scanRequest(){const s=scanState;return Object.fromEntries(['scope','grid','draws','backgrounds','taper_fraction','expansion','seed','bbox'].map(k=>[k,s[k]]))}
function scanEvaluationBudget(s=scanState){return s.backgrounds*(1+s.draws*s.grid*s.grid)}
function scanUseInputPatch(p){
 if(!p?.bbox||p.bbox.length!==4)return;
 scanInvalidate();
 const [r0,r1,c0,c1]=p.bbox;
 quantileState.region={type:'rectangle',vertices:[[c0,r0],[c1,r1]]};quantileState.regionSource='custom';
 scanState.scope='custom';scanState.bbox=p.bbox.slice();scanState.grid=4;scanState.plan=null;
 const r=explorerResult();if(r)delete r.localized_scan_plan;
 scanState.message=`Search restricted to ${p.id}. Prepare a plan to validate the input law and model budget.`;
 explorerState.tab='experiments';render();
}
function varianceExperiment(plan, levelsText, patchesText) {
  const split = text => text.trim() ? text.trim().split(/[\s,]+/) : [];
  const levels = split(levelsText).map(Number);
  const ids = split(patchesText);
  const inventory = plan.scan.patches.map(p => p.id);
  const selected = ids.length ? ids : inventory;
  if (levels.some(x => !Number.isFinite(x) || x < 0) || new Set(levels).size !== levels.length)
    throw Error('Enter distinct, finite, nonnegative variance multipliers.');
  const positive = levels.filter(x => x > 0).sort((a,b) => a-b);
  if (positive.length < 2) throw Error('Choose at least two positive multipliers.');
  if (selected.some(id => !inventory.includes(id)) || new Set(selected).size !== selected.length)
    throw Error('Choose distinct patch IDs from the prepared scan.');
  const {backgrounds, draws} = plan.scan;
  return {schema:'patch-variance-plan-v1', source_plan:plan, patch_ids:selected, variance_levels:[0,...positive],
    draws, backgrounds, model_evaluations:backgrounds*(1+draws*selected.length*positive.length)};
}

function varianceSetup(plan) {
  return `<details><summary>Compare input variance levels</summary>
    <label>Variance multipliers<input id="variance-levels" value="0.25, 0.5, 1"></label>
    <label>Patch IDs (leave empty for all)<input id="variance-patches" placeholder="p00-00, p00-01"></label>
    <p>Available patches: ${plan.scan.patches.map(p => esc(p.id)).join(', ')}.</p>
    <p id="variance-budget" role="status"></p><button id="variance-export">Download variance experiment</button>
    <p>Run the exported plan with <code>python -m subsurface_uq.experiments.patch_variance</code> and the same study and model arguments as the localized scan. Choose a fresh output folder. Open <code>report.html</code> there to compare variance, mean changes and reference streamlines.</p></details>`;
}

function wireVariance(plan) {
  const button = $('variance-export');
  if (!button || !plan) return;
  const update = () => {
    try {
      const experiment = varianceExperiment(plan, $('variance-levels').value, $('variance-patches').value);
      $('variance-budget').textContent = experiment.model_evaluations + ' frozen-model evaluations, including the backgrounds.';
      button.disabled = false;
      return experiment;
    } catch (err) {
      $('variance-budget').textContent = err.message;
      button.disabled = true;
    }
  };
  $('variance-levels').oninput = $('variance-patches').oninput = update;
  button.onclick = () => {
    const experiment = update();
    if (experiment) downloadBlob(new Blob([JSON.stringify(experiment,null,2)],{type:'application/json'}),'patch-variance.json');
  };
  update();
}



function scanExperimentPage(r){const s=scanState,plan=s.plan||r.localized_scan_plan,loaded=scanCompatible(s.result,plan)?s.result:null;
 return `<header class="experiment-heading"><div><div class="eyebrow">New predictions · controlled diagnostic</div><h2>Localized input scan</h2><p>Vary one permeability patch while keeping its surroundings fixed. Compare the temperature response inside your selected output region.</p></div><span class="method-badge">Separate from saved-ensemble uncertainty</span></header>
 <div class="scan-setup"><label>Search region<select id="scan-scope"><option value="output">Input area corresponding to the output region</option><option value="expanded">Output projection + covariance-length halo</option><option value="full">Entire input domain</option><option value="custom">Selected input patch or custom rectangle</option>${s.scope==='refine'?'<option value="refine">Refine selected completed-scan patch</option>':''}</select></label><label>Raster<select id="scan-grid">${(s.scope==='refine'?[2,4,8]:[4,8]).map(v=>option(v,`${v} × ${v} patches`)).join('')}</select></label><label>Common draws per patch<select id="scan-draws">${[8,16,32,64,128,256].map(v=>option(v,v)).join('')}</select></label></div>
 <details class="scan-advanced"><summary>Backgrounds, boundary transition and search scale</summary><div class="scan-setup"><label>Fixed backgrounds<select id="scan-backgrounds"><option value="1">Conditional mean only</option><option value="2">Conditional mean + one posterior background</option><option value="3">Conditional mean + two posterior backgrounds</option></select></label><label>Transition inside patch<select id="scan-taper"><option value="0.1">Smooth · 10% of patch width</option><option value="0.15">Smooth · 15% of patch width</option><option value="0.25">Smooth · 25% of patch width</option><option value="0">Hard boundary · diagnostic</option></select></label><label>Halo in characteristic covariance lengths<select id="scan-expansion">${[.5,1,2,4].map(v=>option(v,v)).join('')}</select></label></div><p class="definition">The first background is the conditional mean of log-permeability. Additional backgrounds are fixed posterior draws. The same residual draws are reused for all patches/backgrounds. Covariance length guides search scale; it does not bound downstream thermal influence.</p></details>
 <div class="scan-budget scan-estimate"><b>Planned budget: ${scanEvaluationBudget().toLocaleString('en-GB')} full LGCNN evaluations</b><span>${s.grid*s.grid} patches × ${s.draws} common draws × ${s.backgrounds} fixed background${s.backgrounds>1?'s':''}, plus ${s.backgrounds} background prediction${s.backgrounds>1?'s':''}.</span><small>1. Prepare and download the plan. 2. Run it offline with the trained model. 3. Import the completed result below. Preparing a plan starts no model evaluations.</small></div>
 <div class="scan-actions"><button id="scan-prepare" class="primary" ${explorerState.busy?'disabled':''}>Prepare scan plan</button>${plan?'<button id="scan-export">Download plan JSON</button>':''}<span id="scan-message" role="status">${esc(s.message)}</span></div>
 ${plan?`<div class="scan-budget"><b>Prepared: ${plan.scan.grid} × ${plan.scan.grid} · ${plan.scan.draws} common draws · ${plan.scan.backgrounds} background${plan.scan.backgrounds>1?'s':''}</b><span>${plan.scan.model_evaluations.toLocaleString('en-GB')} full LGCNN evaluations · ${plan.scan.residual_fields_generated} unique residual fields</span><small>Input rows ${plan.scan.bbox[0]}–${plan.scan.bbox[1]}, columns ${plan.scan.bbox[2]}–${plan.scan.bbox[3]}. Preparing/exporting the plan does not run the model.</small></div><details><summary>Run the scan and transfer results</summary><p>Run the localized-scan command on the Linux machine with the matching study and frozen LGCNN assets. Use <code>--execute</code> to start and <code>--resume</code> for a matching partial run. Native numerical ensembles are not saved.</p><pre class="scan-command">python -m subsurface_uq.experiments.localized_scan \
  --study-dir /path/to/${esc(study.reference)} \
  --plan localized-scan-${esc(r.case_id)}.json \
  --output-dir /path/to/new-scan-output \
  --model-config /path/to/linux-model.yaml \
  --model-asset-root /path/to/repository \
  --execute</pre><p>Transfer the small output folder, then select <code>scan_result.json</code> and its PNGs below. JSON alone provides the ranking and numerical values; PNGs enable spatial views. Monte Carlo pilot rankings require follow-up if close or unstable.</p></details>`:''}
 ${plan ? varianceSetup(plan) : ''}
 <section class="scan-import"><h3>Completed scan</h3><label>Load result JSON and optional PNG maps<input id="scan-files" type="file" multiple accept=".json,.png,application/json,image/png"></label>${loaded?scanEvidence(loaded):'<p class="definition">Prepare a matching plan, then load a completed scan. Existing input associations and quantile groups do not substitute for this new model experiment.</p>'}</section>
 <details><summary>What this experiment measures</summary><p>For each patch B: Y = background + W_B δ, δ ∼ N(0,C_D), K = 10^Y. Outside the patch W_B = 0. The taper changes covariance to W_B C_D W_B; this is a well-defined localized Gaussian diagnostic law. Exact existing readings are preserved.</p><p>The primary score is the RMS temperature change over every native selected output cell. It includes systematic change and stochastic spread. Scores depend on the reference background, patch size and transition, and cannot be added as variance shares. The scan does not identify historical measurement locations or establish physical causal attribution.</p></details>
 <details><summary>Conditional information experiments</summary><p>To estimate how hypothetical readings reduce uncertainty under the original correlated law, use the conditional pilot in Paired quantile comparison. This answers a different question from perturbing one patch with fixed surroundings.</p><button id="scan-open-conditional">Open conditional-pilot setup</button></details>`;
}
function scanCompatible(v,plan){if(!plan||v?.schema!=='localized-field-scan-result-v1'||v.status!=='complete'||v.model_source_verification?.status!=='matched'||!v.plan||v.plan.source_manifest_sha256!==plan.source_manifest_sha256||v.plan.input_summary_sha256!==plan.input_summary_sha256||v.plan.case?.directory!==plan.case.directory||v.plan.fixed_reference_C!==plan.fixed_reference_C||JSON.stringify(v.plan.selection)!==JSON.stringify(plan.selection)||JSON.stringify(v.plan.settings)!==JSON.stringify(plan.settings))return false;
 const n=v.plan.scan?.grid**2,b=v.n_backgrounds,m=v.n_draws;
 return Number.isInteger(n)&&n>0&&n<=64&&Number.isInteger(b)&&b>=1&&b<=3&&Number.isInteger(m)&&m>=8&&m<=256&&v.patches?.length===n&&new Set(v.patches.map(p=>p.id)).size===n&&v.patches.every(p=>v.plan.scan.patches.some(b=>b.id===p.id&&JSON.stringify(b.bbox)===JSON.stringify(p.bbox))&&Number.isFinite(p.field_rms_C)&&p.field_rms_C>=0&&p.bbox?.length===4&&p.field_rms_ci95?.length===2&&p.field_rms_ci95.every(Number.isFinite)&&explorerQois.every(q=>p.qoi_samples[q.id]?.length===b&&p.qoi_samples[q.id].every(a=>a.length===m&&a.every(Number.isFinite))))&&explorerQois.every(q=>v.reference_qois[q.id]?.length===b&&v.reference_qois[q.id].every(Number.isFinite));
}
function scanRows(v){const s=scanState,q=explorerQois.find(q=>q.id===explorerState.qoi),limit=explorerEffectiveLimit(q,{native_dtype:v.native_dtype});return v.patches.map(p=>{const a=p.qoi_samples[q.id].map(r=>r.map(x=>x*q.scale)),ref=v.reference_qois[q.id].map(x=>x*q.scale),mean=a.flat().reduce((x,y)=>x+y,0)/(v.n_backgrounds*v.n_draws),variance=a.reduce((total,row)=>{const m=row.reduce((x,y)=>x+y,0)/row.length;return total+row.reduce((sum,x)=>sum+(x-m)**2,0)/(row.length-1)},0)/a.length,rms=Math.sqrt(a.reduce((sum,row,b)=>sum+row.reduce((sum,x)=>sum+(x-ref[b])**2,0),0)/(v.n_backgrounds*v.n_draws)),count=a.flat().filter(x=>x>limit).length;return {...p,qmean:mean,qsd:Math.sqrt(variance),qrms:rms,event_count:count,probability:count/(v.n_backgrounds*v.n_draws),value:s.sort==='qoi_rms'?rms:s.sort==='qoi_sd'?Math.sqrt(variance):s.sort==='risk'?count/(v.n_backgrounds*v.n_draws):p.field_rms_C}}).sort((a,b)=>b.value-a.value||a.id.localeCompare(b.id))}
function scanTop5Label(p,v){return v.patches.length<=5?'—':percent(p.top5_frequency)}
function scanImage(m){return m&&scanState.files[m.file]?{...m,url:scanState.files[m.file]}:null}
function scanEvidence(v){const s=scanState,rows=scanRows(v),p=rows.find(p=>p.id===s.selected)||rows[0],q=explorerQois.find(q=>q.id===explorerState.qoi);s.selected=p.id;const map=scanImage(p.maps?.[s.surface]),input=scanImage(p.maps?.input_example),rect={type:'rectangle',vertices:[[p.bbox[2],p.bbox[0]],[p.bbox[3],p.bbox[1]]]};
 return `<div class="scan-result-header"><b>Completed ${v.plan.scan.grid} × ${v.plan.scan.grid} scan</b><span>${v.n_draws} common draws × ${v.n_backgrounds} fixed background${v.n_backgrounds>1?'s':''} · ${v.model_evaluations} result evaluations</span><button id="scan-export-results">Export loaded result JSON</button><button id="scan-export-csv">Ranking CSV</button></div>
 <div class="scan-result-layout"><div><canvas id="scan-canvas" width="520" height="520" tabindex="0" aria-label="Input-domain localized temperature response map; use the patch selector for keyboard access"></canvas><p class="footnote">Input-domain heatmap: RMS temperature response [°C] inside the output region. White outline: output projection; cyan: selected input patch. Select a tile or table row.</p><div id="scan-scale"></div></div><div><label>Rank patches by<select id="scan-sort"><option value="field_rms">Temperature RMS change [°C]</option><option value="qoi_rms">Selected QoI RMS change</option><option value="qoi_sd">Selected QoI SD</option><option value="risk">Selected QoI exceedance probability</option></select></label><label>Selected patch<select id="scan-patch">${rows.map(p=>option(p.id,`${p.id} · input rows ${p.bbox[0]}–${p.bbox[1]}, columns ${p.bbox[2]}–${p.bbox[3]}`)).join('')}</select></label><div class="table-wrap scan-table"><table><thead><tr><th>Patch</th><th>${s.sort==='field_rms'?'Temperature RMS [°C]':s.sort==='qoi_rms'?'QoI RMS change ['+esc(q.unit)+']':s.sort==='qoi_sd'?'QoI SD ['+esc(q.unit)+']':'P(Q > limit)'}</th>${s.sort==='field_rms'?'<th>95% RMS interval</th><th>Top-5 frequency</th>':'<th>Temperature RMS [°C]</th>'}</tr></thead><tbody>${rows.map(p=>`<tr ${p.id===s.selected?'class="selected"':''}><td><button data-scan-patch="${esc(p.id)}">${esc(p.id)}</button></td><td>${s.sort==='risk'?percent(p.value):fmt(p.value,5)}</td>${s.sort==='field_rms'?`<td>${p.field_rms_ci95.map(x=>fmt(x,5)).join('–')}</td><td>${scanTop5Label(p,v)}</td>`:`<td>${fmt(p.field_rms_C,5)}</td>`}</tr>`).join('')}</tbody></table></div>${v.patches.length<=5?'<p class="definition">Top-five frequency does not distinguish a scan with five or fewer patches; it is omitted here.</p>':''}<button id="scan-refine">Prepare 2 × 2 refinement of selected patch</button></div></div>
 <div class="scan-selected"><h3>${esc(p.id)} · ${fmt(p.area_m2/1e6,4)} km² · ${esc(q.label)}</h3><div class="scan-numbers">${metric('RMS temperature change',fmt(p.field_rms_C,5),'°C · native selected output region')}${metric('SD of selected QoI',fmt(p.qsd,6),(q.unit==='%'?'percentage points':q.unit)+' · within each fixed background, then averaged variance')}${metric('P(Q > limit)',percent(p.probability),`${p.event_count}/${v.n_draws*v.n_backgrounds} predictions · ${v.n_draws} common residual indices`)}</div><label>Output map<select id="scan-surface"><option value="output_mean_change">Mean temperature change from fixed backgrounds</option><option value="output_sd">Temperature SD from patch variation</option><option value="output_probability">Cell excess exceedance probability</option><option value="output_example">First paired temperature prediction</option></select></label>
 ${input&&map?`<div class="quantile-pair">${quantileMap(input,'First localized input draw · preview','input',null,rect)}${quantileMap(map,{output_mean_change:'Mean temperature change',output_sd:'Pointwise temperature SD',output_probability:`P(excess > ${explorerState.level_C} °C)`,output_example:'First paired temperature prediction'}[s.surface],'output')}</div>`:'<p class="definition">Select the generated PNGs along with scan_result.json to display field maps. The numerical ranking remains available from JSON alone.</p>'}
 <details><summary>Background dependence and statistical meaning</summary><p>Temperature RMS 95% pilot interval: ${p.field_rms_ci95.map(x=>fmt(x,6)).join('–')} °C. RMS response in each evaluated fixed background [°C]: ${p.field_rms_by_background_C.map(x=>fmt(x,6)).join(', ')}. ${esc(v.definitions.uncertainty)} ${esc(v.definitions.bootstrap)} The field heatmap ranks absolute temperature response; the quantity and risk controls rank the currently selected regional QoI. A pilot with few draws is not a precise rare-event estimate.</p></details></div>`;
}
function wireScan(){if(!$('scan-prepare'))return;const s=scanState,r=explorerResult();
 wireVariance(s.plan || r.localized_scan_plan);
 for(const [id,key] of [['scan-scope','scope'],['scan-grid','grid'],['scan-draws','draws'],['scan-backgrounds','backgrounds'],['scan-taper','taper_fraction'],['scan-expansion','expansion']]){$(id).value=s[key];$(id).onchange=ev=>{s[key]=key==='scope'?ev.target.value:Number(ev.target.value);if(key==='scope'&&s.scope==='custom'){const p=quantileInputSelection().vertices;s.bbox=[Math.floor(p[0][1]),Math.ceil(p[1][1]),Math.floor(p[0][0]),Math.ceil(p[1][0])]}if(s.scope!=='refine'&&s.grid===2)s.grid=4;s.plan=null;delete r.localized_scan_plan;s.message='Search definition changed. Prepare a new plan.';explorerRefreshEvidence()}}
 $('scan-prepare').onclick=()=>explorerRun('scan_plan');if($('scan-export'))$('scan-export').onclick=()=>downloadBlob(new Blob([JSON.stringify(s.plan||r.localized_scan_plan,null,2)],{type:'application/json'}),'localized-scan-'+r.case_id+'.json');
 $('scan-open-conditional').onclick=()=>{explorerState.tab='influence';explorerState.influenceView='quantiles';quantileState.pilotOpen=true;render()};
 $('scan-files').onchange=async ev=>{try{const files=Array.from(ev.target.files),json=files.find(f=>f.name==='scan_result.json')||files.find(f=>f.name.endsWith('.json'));if(!json||json.size>20e6||files.length>600||files.reduce((a,f)=>a+f.size,0)>128e6)throw Error('Select scan_result.json and optional PNGs, together smaller than 128 MB.');const v=JSON.parse(await json.text());if(!scanCompatible(v,s.plan||r.localized_scan_plan))throw Error('Prepare a matching plan first. Results must match this source case, output region, temperature reference and intensity.');for(const url of Object.values(s.files))URL.revokeObjectURL(url);s.files={};s.result=v;s.selected=null;for(const f of files)if(f.name.endsWith('.png'))s.files[f.name]=URL.createObjectURL(f);s.message='Completed scan loaded.';explorerRefreshEvidence()}catch(error){$('scan-message').textContent=error.message}};
 const v=s.result;if(!scanCompatible(v,s.plan||r.localized_scan_plan))return;
 $('scan-sort').value=s.sort;$('scan-sort').onchange=ev=>{s.sort=ev.target.value;explorerRefreshEvidence()};$('scan-patch').value=s.selected;$('scan-patch').onchange=ev=>{s.selected=ev.target.value;explorerRefreshEvidence()};$('scan-surface').value=s.surface;$('scan-surface').onchange=ev=>{s.surface=ev.target.value;explorerRefreshEvidence()};document.querySelectorAll('[data-scan-patch]').forEach(b=>b.onclick=()=>{s.selected=b.dataset.scanPatch;explorerRefreshEvidence()});
 $('scan-refine').onclick=()=>{s.scope='refine';s.grid=2;s.bbox=v.patches.find(p=>p.id===s.selected).bbox;s.plan=null;delete r.localized_scan_plan;s.message='Refinement selected. Prepare the new plan.';explorerRefreshEvidence()};
 $('scan-export-results').onclick=()=>downloadBlob(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}),'scan_result.json');$('scan-export-csv').onclick=()=>{const rows=scanRows(v),q=explorerQois.find(q=>q.id===explorerState.qoi);const header=['patch','r0','r1','c0','c1','field_rms_C','ci95_low','ci95_high','top5_frequency','qoi_id','qoi_unit','qoi_mean','qoi_sd','qoi_rms_change','exceedance_probability'];const text=[header.join(','),...rows.map(p=>[p.id,...p.bbox,p.field_rms_C,...p.field_rms_ci95,p.top5_frequency,q.id,q.unit,p.qmean,p.qsd,p.qrms,p.probability].join(','))].join('\n');downloadBlob(new Blob([text],{type:'text/csv'}),'localized-scan-ranking.csv')};paintScan(v);
}
function paintScan(v){const canvas=$('scan-canvas');if(!canvas)return;const ctx=canvas.getContext('2d'),[h,w]=study.input_shape,X=x=>x/w*canvas.width,Y=y=>(1-y/h)*canvas.height,s=scanState,reference=scanImage(v.reference_maps?.reference_input),heat=scanImage(v.score_map),patch=v.patches.find(p=>p.id===s.selected);ctx.fillStyle='#eef1f2';ctx.fillRect(0,0,canvas.width,canvas.height);
 const draw=()=>{if($('scan-canvas')!==canvas)return;const [r0,r1,c0,c1]=v.plan.scan.bbox;if(ref.complete&&reference)ctx.drawImage(ref,0,0,canvas.width,canvas.height);if(score.complete&&heat){ctx.imageSmoothingEnabled=false;ctx.drawImage(score,X(c0),Y(r1),X(c1)-X(c0),Y(r0)-Y(r1));ctx.imageSmoothingEnabled=true}if(patch){const [a,b,c,d]=patch.bbox;ctx.strokeStyle='#40dcd5';ctx.lineWidth=3;ctx.strokeRect(X(c),Y(b),X(d)-X(c),Y(a)-Y(b))}const offset=study.spatial.native_temperature_shape.map((n,i)=>(study.input_shape[i]-n)/2),sel=explorerState.selection;ctx.strokeStyle='white';ctx.lineWidth=2;ctx.beginPath();const pts=sel.vertices.map(p=>[X(p[0]+offset[1]),Y(p[1]+offset[0])]);if(sel.type==='rectangle')ctx.rect(pts[0][0],pts[1][1],pts[1][0]-pts[0][0],pts[0][1]-pts[1][1]);else if(sel.type==='point')ctx.arc(...pts[0],5,0,2*Math.PI);else{pts.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath()}ctx.stroke()};const ref=new Image(),score=new Image();ref.onload=draw;score.onload=draw;if(reference)ref.src=reference.url;if(heat)score.src=heat.url;
 const spec=v.score_map;if(spec)$('scan-scale').innerHTML=`<div class="scale" style="background:linear-gradient(to right,${spec.palette.map(c=>`rgb(${c.slice(0,3).map(x=>Math.round(x*255)).join(',')})`).join(',')})"></div><div class="scale-labels"><span>${fmt(spec.limits[0],5)}</span><span>${esc(spec.unit)}</span><span>${fmt(spec.limits[1],5)}</span></div>`;
 canvas.onclick=ev=>{const b=canvas.getBoundingClientRect(),col=(ev.clientX-b.left)/b.width*w,row=(1-(ev.clientY-b.top)/b.height)*h,p=v.patches.find(p=>row>=p.bbox[0]&&row<p.bbox[1]&&col>=p.bbox[2]&&col<p.bbox[3]);if(p){s.selected=p.id;explorerRefreshEvidence()}};
}
