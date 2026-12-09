// Setup metadata only. Numerical results, jobs and imported pilot files are never sessions.
const analysisSession = {schema:'lgcnn-analysis-session-v1', message:'', outputSelection:null};
const sessionClone = value => JSON.parse(JSON.stringify(value));
const sessionFinite = value => typeof value === 'number' && Number.isFinite(value);
function sessionIdentity(value) {
 const ordered=v=>Array.isArray(v)?v.map(ordered):v&&typeof v==='object'?
  Object.fromEntries(Object.keys(v).sort().map(k=>[k,ordered(v[k])])):v;
 return JSON.stringify(ordered(value));
}
function sessionStudy() {
 return {id:study.study_id, reference:study.reference, code:study.code_commit||null,manifest:study.session_source_manifest_sha256||null,
  input:study.input_shape, output:regionShape(), background:study.background, cell_size_m:study.cell_size_m,
  cases:study.cases.map(c=>[c.id,c.profile,c.trial,c.design,c.observations,c.n,c.directory||null])};
}
function sessionSelection(value, shape=regionShape()) {
 if(value===null)return null;
 if(!shape||!value||!['point','rectangle','polygon'].includes(value.type)||
    value.frame&&value.frame!=='output')throw Error('Invalid coordinate frame or region type.');
 const p=value.vertices, kind=value.type, expected=kind==='point'?1:kind==='rectangle'?2:null;
 if(!Array.isArray(p)||p.length>128||(expected?p.length!==expected:p.length<3)||
    p.some(v=>!Array.isArray(v)||v.length!==2||v.some(x=>!sessionFinite(x))||v[0]<0||v[1]<0||
     v[0]>shape[1]||v[1]>shape[0]))throw Error('Region coordinates lie outside the selected native domain.');
 const points=p.map(v=>v.map(x=>Math.round(x*1e6)/1e6));
 if(kind==='point') {
  if(points[0][0]>=shape[1]||points[0][1]>=shape[0])throw Error('Point lies outside the native domain.');
  points[0]=points[0].map(x=>Math.floor(x)+.5);
 } else if(kind==='rectangle') {
  if(points[0].some((x,i)=>x>=points[1][i])||points[0].some((x,i)=>Math.ceil(x-.5)+.5>=points[1][i]))
   throw Error('Rectangle must contain native cell centers.');
 } else {
  if(points.length>3&&JSON.stringify(points[0])===JSON.stringify(points.at(-1)))points.pop();
  const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  if(new Set(points.map(v=>JSON.stringify(v))).size!==points.length||
     Math.abs(points.reduce((sum,a,i)=>{const b=points[(i+1)%points.length];return sum+a[0]*b[1]-a[1]*b[0]},0))<1e-9)
   throw Error('Polygon needs distinct vertices and positive area.');
  for(let i=0;i<points.length;i++)for(let j=i+1;j<points.length;j++) {
   if(j===i+1||i===0&&j===points.length-1)continue;
   const a=points[i],b=points[(i+1)%points.length],c=points[j],d=points[(j+1)%points.length];
   if(Math.max(a[0],b[0])>=Math.min(c[0],d[0])&&Math.max(c[0],d[0])>=Math.min(a[0],b[0])&&
      Math.max(a[1],b[1])>=Math.min(c[1],d[1])&&Math.max(c[1],d[1])>=Math.min(a[1],b[1])&&
      cross(a,b,c)*cross(a,b,d)<=0&&cross(c,d,a)*cross(c,d,b)<=0)throw Error('Polygon edges cross or touch themselves.');
  }
 }
 return {type:kind,frame:'output',vertices:points};
}
function analysisSetOutputRegion(selection, name) {
 const value=sessionSelection(selection), changed=JSON.stringify(value)!==JSON.stringify(analysisSession.outputSelection);
 analysisSession.outputSelection=sessionClone(value);
 state.region.selection=sessionClone(value);
 explorerState.outputSelection=sessionClone(value);
 if(explorerState.domain==='output')explorerState.selection=sessionClone(value);
 if(name)state.region.name=name;
 if(changed) {
  regionInvalidate();explorerInvalidate();state.lab.spatialCache=null;
  state.lab.ready=false;state.lab.pending=false;state.lab.scopeSynced=true;state.lab.target='region';
  state.region.zoom=null;state.region.vertices=[];state.region.draft=null;
 }
 return changed;
}
function sessionSettings(value) {
 if(!value||!['background','custom','region_mean','draw_mean'].includes(value.reference_mode)||
    !sessionFinite(value.reference_C)||!sessionFinite(value.level_C))throw Error('Invalid temperature reference or intensity.');
 return {reference_mode:value.reference_mode,reference_C:value.reference_C,level_C:value.level_C};
}
function sessionSpatialDefinition(value) {
 if(value===null||value===undefined)return null;
 if(!explorerQois.some(q=>q.id===value.qoi)||!sessionFinite(value.limit))throw Error('Invalid regional quantity or limit.');
 return {settings:sessionSettings(value.settings),qoi:value.qoi,limit:value.limit};
}
function sessionCriteria(value) {
 if(!value||!['mean_warming_C','maximum_warming_C','minimum_warming_C'].includes(value.temperature_qoi)||
    !['upper','lower'].includes(value.direction)||!['temperature','area','either','both'].includes(value.event)||
    !['temperature_limit_C','area_threshold_C','fraction_limit','probability_budget'].every(k=>sessionFinite(value[k]))||
    value.fraction_limit<0||value.fraction_limit>1||value.probability_budget<=0||value.probability_budget>=1)
  throw Error('Invalid comparison decision criteria.');
 return Object.fromEntries(['temperature_qoi','direction','event','temperature_limit_C','area_threshold_C','fraction_limit','probability_budget'].map(k=>[k,value[k]]));
}
function sessionEnum(value, options, label) {
 if(!options.includes(value))throw Error('Invalid session '+label+'.');return value;
}
function sessionQuantiles(v) {
 if(!v)return null;
 const probabilities=(xs,open)=>Array.isArray(xs)&&xs.length>=1&&xs.length<=5&&new Set(xs).size===xs.length&&xs.every(x=>sessionFinite(x)&&(open?x>0&&x<1:x>=0&&x<=1));
 if(!probabilities(v.ps,false)||!probabilities(v.fractions,true)||!sessionFinite(v.band_width)||v.band_width<.02||v.band_width>.5)throw Error('Invalid paired-quantile settings.');
 return {metric:sessionEnum(v.metric,['rms_deviation','spatial_sd','spatial_variance'],'input statistic'),ps:[...v.ps],
  band_width:v.band_width,display_size:sessionEnum(v.display_size,[96,192,384],'quantile map size'),
  region:sessionSelection(v.region,study.input_shape),regionSource:'custom',fractions:[...v.fractions],
  view:sessionEnum(v.view,['draws','groups'],'paired display'),surface:sessionEnum(v.surface,['temperature','excess','difference'],'paired output map'),
  groupSurface:sessionEnum(v.groupSurface,['sd','mean','difference','probability'],'group output map')};
}
function sessionScan(v) {
 if(!v)return null;
 let bbox=null;
 if(v.bbox!==null){if(!Array.isArray(v.bbox)||v.bbox.length!==4)throw Error('Invalid experiment input region.');const [r0,r1,c0,c1]=v.bbox;
  const s=sessionSelection({type:'rectangle',vertices:[[c0,r0],[c1,r1]]},study.input_shape);bbox=[s.vertices[0][1],s.vertices[1][1],s.vertices[0][0],s.vertices[1][0]]}
 if(!Number.isInteger(v.seed)||v.seed<0||v.seed>=2**32)throw Error('Invalid experiment seed.');
 return {scope:sessionEnum(v.scope,['output','expanded','full','custom','refine'],'experiment scope'),
  grid:sessionEnum(v.grid,[2,4,8],'experiment grid'),draws:sessionEnum(v.draws,[8,16,32,64,128,256],'experiment draws'),
  backgrounds:sessionEnum(v.backgrounds,[1,2,3],'experiment backgrounds'),
  taper_fraction:sessionEnum(v.taper_fraction,[0,.1,.15,.25],'boundary transition'),
  expansion:sessionEnum(v.expansion,[.5,1,2,4],'search expansion'),seed:v.seed,bbox};
}
function analysisSnapshot() {
 const e=explorerState,r=state.region,l=state.lab;
 return {schema:analysisSession.schema,study:sessionStudy(),view:state.view,case_id:selected().id,
  display:{mode:state.mode,q:state.q,anomaly:state.anomaly,sample:state.sample,fieldMode:state.fieldMode},
  output_region:sessionClone(analysisSession.outputSelection),name:r.name,
  explorer:{case_id:e.caseId||selected().id,domain:e.domain,
   input_region:sessionClone(e.domain==='input'?e.selection:e.inputSelection||null),
   settings:explorerSettings(),qoi:e.qoi,limit:e.limit,tool:e.tool,tab:e.tab,surface:e.restoreSurface||e.surface,
   cluster:sessionClone(e.cluster),influence:sessionClone(e.influence),influenceView:e.influenceView,steps:e.steps},
  comparison:{target:l.target,quantity:r.quantity,criteria:sessionClone(r.criteria),caseIds:l.caseIds,
   step:l.step,chart:l.chart,tab:l.tab,baseline:l.baseline,spatialDefinition:sessionClone(l.spatialDefinition||null),
   rules:sessionClone(l.rules)},
  paired_quantiles:typeof quantileState==='undefined'?null:{metric:quantileState.metric,ps:quantileState.ps,
   band_width:quantileState.band_width,display_size:quantileState.display_size,region:quantileInputSelection(),
   fractions:quantileState.fractions,view:quantileState.view,surface:quantileState.surface,groupSurface:quantileState.groupSurface},
  model_experiment:typeof scanState==='undefined'?null:scanRequest(),presentation:typeof designState==='undefined'?null:{stage:designState.stage,risk:designState.risk,chart:designState.chart,galleryMap:designState.galleryMap,definitionOpen:designState.definitionOpen}};
}
function validateAnalysisSession(value) {
 if(!value||value.schema!==analysisSession.schema||sessionIdentity(value.study)!==sessionIdentity(sessionStudy()))
  throw Error('This session belongs to a different study, dataset or geometry.');
 const e=value.explorer,l=value.comparison,d=value.display;
 if(!e||!l||!d||typeof value.name!=='string'||value.name.length>80)throw Error('Incomplete analysis session.');
 const caseId=id=>{if(!study.cases.some(c=>c.id===id))throw Error('Session configuration is unavailable.');return id};
 const output=sessionSelection(value.output_region),input=sessionSelection(e.input_region,study.input_shape);
 const ruleKeys=new Set([...regionQois,...explorerQois].map(q=>'region:'+q.id).concat(study.qois.map(q=>'preset:'+q.id)));
 const rules={};
 if(!l.rules||typeof l.rules!=='object'||Array.isArray(l.rules))throw Error('Invalid decision settings.');
 for(const [key,v] of Object.entries(l.rules)) {
  if(!ruleKeys.has(key)||!v||!['upper','lower'].includes(v.direction)||!sessionFinite(v.limit)||
     !sessionFinite(v.budget)||v.budget<=0||v.budget>=100)throw Error('Invalid decision rule.');
  rules[key]={direction:v.direction,limit:v.limit,budget:v.budget};
 }
 if(l.caseIds!==null&&(!Array.isArray(l.caseIds)||l.caseIds.length>study.cases.length))throw Error('Invalid case selection.');
 if(!Number.isInteger(d.sample)||d.sample<1||d.sample>study.cases.find(c=>c.id===caseId(value.case_id)).n||typeof d.anomaly!=='boolean')throw Error('Invalid field display.');
 const target=l.target===null?null:sessionEnum(l.target,['region',...study.qois.map(q=>'preset:'+q.id)],'comparison target');
 const cluster=e.cluster,influence=e.influence;
 if(!cluster||!sessionFinite(cluster.cutoff)||!Number.isInteger(cluster.min_cells)||cluster.min_cells<1||
    !Number.isInteger(cluster.max_clusters)||cluster.max_clusters<1||cluster.max_clusters>30||typeof cluster.joint!=='boolean')throw Error('Invalid cluster settings.');
 if(!influence||!Number.isInteger(influence.bootstrap)||influence.bootstrap<20||influence.bootstrap>200||
    !Number.isInteger(influence.seed)||influence.seed<0||influence.seed>=2**32||!Number.isInteger(e.steps)||e.steps<1||e.steps>10)throw Error('Invalid screening settings.');
 return {view:sessionEnum(value.view,Object.keys(titles),'view'),case_id:caseId(value.case_id),name:value.name,
  paired_quantiles:sessionQuantiles(value.paired_quantiles),model_experiment:sessionScan(value.model_experiment),presentation:value.presentation?{stage:sessionEnum(value.presentation.stage,['area','measure','results'],'analysis step'),risk:sessionEnum(value.presentation.risk,[true,false],'limit assessment'),chart:sessionEnum(value.presentation.chart,['histogram','cdf'],'distribution chart'),galleryMap:sessionEnum(value.presentation.galleryMap,['sd',...study.maps.map(m=>m.id)],'gallery statistic'),definitionOpen:sessionEnum(value.presentation.definitionOpen??false,[true,false],'definition details')}:null,
  output_region:output,display:{mode:sessionEnum(d.mode,['counts','kernels','single'],'comparison mode'),
   q:sessionEnum(d.q,study.qois.map(q=>q.id),'preset quantity'),anomaly:d.anomaly,sample:d.sample,
   fieldMode:sessionEnum(d.fieldMode,['draws','summaries'],'gallery display')},
  explorer:{caseId:caseId(e.case_id),domain:sessionEnum(e.domain,['output','input'],'domain'),inputSelection:input,
   ...sessionSettings(e.settings),qoi:sessionEnum(e.qoi,explorerQois.map(q=>q.id),'quantity'),
   limit:sessionFinite(e.limit)?e.limit:(()=>{throw Error('Invalid event limit.')})(),
   tool:sessionEnum(e.tool,['point','rectangle','polygon'],'drawing tool'),tab:sessionEnum(e.tab,['maps','spread','distribution','clusters','design','influence','experiments'],'analysis tab'),
   surface:sessionEnum(e.surface,['context_mean','mean','sd','variance','probability'],'map'),
   cluster:{rule:sessionEnum(cluster.rule,['mean','variance','probability'],'cluster statistic'),direction:sessionEnum(cluster.direction,['above','below'],'cluster direction'),cutoff:cluster.cutoff,min_cells:cluster.min_cells,max_clusters:cluster.max_clusters,connectivity:sessionEnum(cluster.connectivity,[4,8],'connectivity'),joint:cluster.joint},
   influence:{target:sessionEnum(influence.target,['qoi','field_spread'],'screening target'),grid:sessionEnum(influence.grid,[4,8,12,16],'patch grid'),bootstrap:influence.bootstrap,seed:influence.seed},
   influenceView:sessionEnum(e.influenceView,['ranking','quantiles'],'input relationship view'),steps:e.steps},
  comparison:{target,quantity:sessionEnum(l.quantity,regionQois.map(q=>q.id),'comparison quantity'),criteria:sessionCriteria(l.criteria),
   caseIds:l.caseIds===null?null:[...new Set(l.caseIds.map(caseId))],step:sessionEnum(l.step,[1,2,3],'comparison step'),
   chart:sessionEnum(l.chart,['cloud','cdf','matrix'],'chart'),tab:sessionEnum(l.tab,['distribution','transfer','differences','decision'],'comparison tab'),
   baseline:l.baseline===null?null:caseId(l.baseline),spatialDefinition:sessionSpatialDefinition(l.spatialDefinition),rules}};
}
function applyAnalysisSession(raw) {
 if(explorerState.busy||state.region.busy)throw Error('Wait for the current analysis to finish before restoring a session.');
 const value=validateAnalysisSession(raw); // Validate everything before changing any state.
 analysisSetOutputRegion(value.output_region,value.name);
 Object.assign(state,value.display,{view:value.view});workspaceCase(value.case_id);
 const e=explorerState;explorerInvalidate();
 Object.assign(e,value.explorer,{context:null,image:null,comparison:{key:null,cases:{}},scopeOpen:false});
 e.restoreSurface=['mean','probability'].includes(e.surface)?e.surface:null;
 if(e.restoreSurface)e.surface='context_mean';
 e.selection=e.domain==='output'?sessionClone(value.output_region):sessionClone(value.explorer.inputSelection)||explorerFull();
 regionInvalidate();
 const l=value.comparison;
 Object.assign(state.region,{name:value.name,quantity:l.quantity,criteria:l.criteria,criteriaDirty:false});
 Object.assign(state.lab,{target:l.target,regionQuantity:l.quantity,caseIds:l.caseIds,step:l.step,chart:l.chart,
  tab:l.tab,baseline:l.baseline,spatialDefinition:l.spatialDefinition,rules:l.rules,scopeSynced:true,
  ready:l.step===3&&!!value.output_region,pending:false,spatialCache:null,restoreNotice:null});
 if(value.paired_quantiles&&typeof quantileState!=='undefined')Object.assign(quantileState,value.paired_quantiles);
 if(value.model_experiment&&typeof scanState!=='undefined')Object.assign(scanState,value.model_experiment);if(typeof designState!=='undefined')Object.assign(designState,value.presentation||{stage:'area',risk:false,chart:'histogram',galleryMap:'sd',definitionOpen:false},{pending:false});
 if(!value.output_region)state.lab.step=1;
 e.message='Session restored. Analyze to reload numerical results from saved fields.';
 analysisSession.message='Session restored. Settings are ready; numerical results reload on request.';
}
function initializeAnalysisSessions(params) {
 let saved=null;
 try {
  const text=params.get('session')||localStorage.getItem('lgcnn-session-'+study.study_id);
  if(text){if(text.length>131072)throw Error('Session is too large.');saved=JSON.parse(text);applyAnalysisSession(saved)}
 } catch(error) {analysisSession.message='Session could not be restored: '+error.message}
 if(!saved||analysisSession.outputSelection===null)analysisSetOutputRegion(state.region.selection,state.region.name);
}
function persistAnalysisSession(url) {
 const text=JSON.stringify(analysisSnapshot());
 url.searchParams.set('session',text);
 try{localStorage.setItem('lgcnn-session-'+study.study_id,text)}
 catch(_){analysisSession.message='Browser storage is unavailable. This URL retains the setup; export JSON for a separate copy.'}
}
function saveAnalysisSession() {
 try {
  const url=new URL(location.href);persistAnalysisSession(url);history.replaceState(null,'',url);
 } catch(error) {analysisSession.message='Session could not be saved: '+error.message}
 const status=$('session-status');if(status)status.textContent=analysisSession.message;
}
function wireAnalysisSession() {
 const host=$('analysis-session');if(!host)return;
 const open=host.querySelector('details')?.open||false;
 host.innerHTML=typeof designSessionMarkup==='function'?designSessionMarkup(open):`<details class="analysis-session-controls" ${open?'open':''}><summary>Analysis session · saved automatically</summary><div class="session-actions"><button id="session-export">Export session JSON</button><label>Restore session JSON<input id="session-import" type="file" accept=".json,application/json" ${explorerState.busy||state.region.busy?'disabled':''}></label></div><p>Restores regions, references, criteria, cases and views. Numerical results reload from the saved study when requested. Output selections are shared between spatial analysis and configuration comparisons; input selections remain separate.</p><p id="session-status" role="status">${esc(analysisSession.message)}</p></details>`;
 $('session-export').onclick=()=>downloadBlob(new Blob([JSON.stringify(analysisSnapshot(),null,2)],{type:'application/json'}),study.reference+'-analysis-session.json');
 $('session-import').onchange=async event=>{
  const file=event.target.files?.[0];if(!file)return;
  try{if(file.size>131072)throw Error('Session file is too large.');applyAnalysisSession(JSON.parse(await file.text()));render()}
  catch(error){analysisSession.message='Session could not be restored: '+error.message;$('session-status').textContent=analysisSession.message}
 };
}

// Comparisons use the spatial reader for transferred definitions, including non-background references.
function labUsesSpatialDefinition(){return state.lab.target==='region'&&!!state.lab.spatialDefinition}
function spatialComparisonSignature(){return JSON.stringify([state.region.selection,state.lab.spatialDefinition?.settings])}
function spatialComparisonResults(){return state.lab.spatialCache?.key===spatialComparisonSignature()?state.lab.spatialCache.cases:{}}
function spatialDefinitionText(def=state.lab.spatialDefinition) {
 const s=def.settings;
 const ref=s.reference_mode==='background'?`study background ${study.background} °C`:s.reference_mode==='custom'?`fixed ${s.reference_C} °C`:s.reference_mode==='region_mean'?'each case’s fixed ensemble/region mean':'each field’s own regional mean';
 return `Excess = T − ${ref}. Cell intensity ${s.level_C} °C. Same native output region in every configuration.`;
}
function openSpatialComparison() {
 const e=explorerState;if(e.domain!=='output'||!e.selection)return;
 analysisSetOutputRegion(e.selection);
 state.lab.spatialDefinition={settings:sessionClone(explorerSettings()),qoi:e.qoi,limit:e.limit};
 state.lab.target='region';state.lab.scopeSynced=true;state.lab.step=2;state.lab.ready=false;state.lab.pending=false;
 state.lab.caseIds=[e.caseId||selected().id];state.lab.restoreNotice=null;
 if(regionQois.some(q=>q.id===e.qoi))state.region.quantity=state.lab.regionQuantity=e.qoi;
 state.lab.rules['region:'+e.qoi]={direction:'upper',limit:e.limit,budget:5};
 workspaceCase(e.caseId||selected().id);state.view='lab';render();
}
function openComparisonInSpatial() {
 const e=explorerState,l=state.lab,r=state.region,rule=labRule();
 const def=labUsesSpatialDefinition()?l.spatialDefinition:null;
 e.domain='output';e.context=null;e.image=null;
 if(def)Object.assign(e,def.settings,{qoi:def.qoi,limit:rule.limit});
 else {
  const q=labQuantity();
  Object.assign(e,{reference_mode:'background',reference_C:study.background,level_C:q.threshold??r.criteria.area_threshold_C,
   qoi:explorerQois.some(v=>v.id===q.id)?q.id:q.kind==='receptor'?'mean_warming_C':r.quantity,limit:rule.limit});
 }
 if(!explorerQois.some(q=>q.id===e.qoi)) {
  e.qoi='mean_warming_C';
  analysisSession.message='Opened the same region. Integrated excess is available in comparisons; spatial analysis shows regional mean excess.';
 }
 e.caseId=selected().id;e.selection=sessionClone(analysisSession.outputSelection)||explorerFull();
 explorerInvalidate();state.view='explore';render();
}
async function runSpatialComparison(ids) {
 const r=state.region,l=state.lab;if(r.busy||!labUsesSpatialDefinition())return;
 const key=spatialComparisonSignature(),selection=sessionClone(r.selection),options=sessionClone(l.spatialDefinition.settings);
 r.busy=true;r.progress=0;r.message='Reading the shared spatial definition…';render();
 const cases={...spatialComparisonResults()};
 try {
  for(const [index,id] of ids.entries()) {
   if(cases[id])continue;
   const response=await fetch('/api/explore',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({operation:'analyze',case_id:id,domain:'output',selection,options})});
   const job=await response.json();if(!response.ok)throw Error(job.error||'Could not start spatial comparison.');
   let result;
   while(!result) {
    const poll=await fetch('/api/regions/'+job.id),status=await poll.json();
    if(!poll.ok||status.status==='error')throw Error(status.message||status.error||'Could not read comparison.');
    if(key!==spatialComparisonSignature())throw Error('Region or definition changed. Request the comparison again.');
    r.progress=(index+(status.progress||0))/ids.length;r.message=status.message;
    if(status.status==='complete')result=status.result.cases[0];
    else {if($('region-status'))$('region-status').textContent=r.message;await new Promise(resolve=>setTimeout(resolve,400))}
   }
   if(result.case_id!==id||JSON.stringify(result.settings)!==JSON.stringify(options)||
      JSON.stringify(sessionSelection(result.selection))!==JSON.stringify(selection))throw Error('Comparison response differs from the requested definition.');
   cases[id]=result;l.spatialCache={key,cases:{...cases}};
  }
  r.progress=1;r.message='Shared-region comparison ready.';
 } catch(error) {r.message=error.message}
 finally {r.busy=false;render()}
}
