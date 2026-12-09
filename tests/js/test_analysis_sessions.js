// Round-trip sessions through fresh runtimes and exercise real cross-workflow adapters.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const base=path.resolve(__dirname,'../../src/subsurface_uq/visualization');
const study={study_id:'session-study',reference:'RUN_TEST',code_commit:'fixed-model',background:10.6,cell_size_m:5,
 input_shape:[8,8],n_samples:4,n_truths:1,spatial:{native_temperature_shape:[4,4],tile:4,columns:2},
 geometry:{},maps:[],thresholds:[.1],decision_views:{enabled:false},contrasts:[],mean_ci_critical:3.182,
 qois:[{id:'receptor_001',label:'R1',kind:'receptor',unit:'°C',scale:1,location:[1,1]}],
 cases:[0,2].map(n=>({id:'c'+n,profile:'gaussian',family:'gaussian',observations:n,trial:0,design:n?'balanced':'prior',
  n:4,directory:'case-'+n,samples:{receptor_001:[10.7,10.8,10.9,11]},images:{},native_views:{}}))};
let source=fs.readFileSync(path.join(base,'study_dashboard.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
source=source.replace('__STUDY_DATA__',JSON.stringify(study));
for(const [marker,file] of [['__JOINT_SCRIPT__','study_joint.js'],['__REGION_SCRIPT__','study_region.js'],['__LAB_SCRIPT__','study_distribution.js'],['__WIZARD_SCRIPT__','study_wizard.js']])source=source.replace(marker,fs.readFileSync(path.join(base,file),'utf8'));
source=source.replace('__EXPLORER_SCRIPT__',['study_explorer.js','study_quantiles.js','study_scan.js','study_workspace.js','study_sessions.js'].map(f=>fs.readFileSync(path.join(base,f),'utf8')).join('\n'));
source=source.slice(0,source.indexOf('let resizePending;'));
function runtime(saved=new Map()) {
 const nodes=new Map(),node=id=>{if(!nodes.has(id))nodes.set(id,{value:'',style:{},innerHTML:'',textContent:'',disabled:false,checkValidity:()=>true});return nodes.get(id)};
 const context=vm.createContext({require,console,URL,URLSearchParams,Blob,setTimeout,clearTimeout,
  document:{getElementById:node,querySelectorAll:()=>[],querySelector:()=>null},
  localStorage:{getItem:k=>saved.get(k)||null,setItem:(k,v)=>saved.set(k,v)},location:{href:'http://localhost/?view=explore'},history:{replaceState(){}},
  fetch:()=>{throw Error('Unexpected native read during session restoration.')}});
 vm.runInContext(source+"\nrender=()=>{};paintExplorer=()=>{};plotWidth=()=>700;regionConnect=()=>{};initializeAnalysisSessions(new URLSearchParams());",context);
 return {context,saved,run:code=>vm.runInContext(code,context),read:code=>JSON.parse(vm.runInContext('JSON.stringify('+code+')',context))};
}
(async()=>{
 let checks=0;const first=runtime();
 first.run(`
  explorerState.caseId='c2';explorerSetSelection('rectangle',[[1,1],[3,3]]);
  require('node:assert/strict').deepEqual(state.region.selection,explorerState.selection);
  explorerState.result={cases:[{case_id:'c2'}]};state.lab.ready=true;
  setRegion({type:'polygon',frame:'output',vertices:[[0,0],[4,0],[0,4]]},'Shared triangle');
  require('node:assert/strict').equal(explorerState.result,null);
  require('node:assert/strict').equal(state.lab.ready,false);
  require('node:assert/strict').deepEqual(explorerState.selection,state.region.selection);
 `);checks++;
 first.run(`
  Object.assign(explorerState,{reference_mode:'custom',reference_C:11.2,level_C:.7,qoi:'spatial_variance_C2',limit:.03,tab:'influence'});
  openSpatialComparison();wizardConfigure(['c0','c2']);wizardAnalyse();
  require('node:assert/strict').equal(labQuantity().id,'spatial_variance_C2');
  require('node:assert/strict').match(wizardContext(),/fixed 11.2/);
  require('node:assert/strict').equal(labRule().limit,.03);
  quantileState.regionSource='custom';quantileState.region={type:'rectangle',vertices:[[4,2],[8,6]]};quantileState.ps=[.2,.8];
  scanState.grid=8;scanState.draws=32;
 `);checks++;
 const snapshot=first.read('analysisSnapshot()'),restored=runtime();
 restored.context.payload=snapshot;
 restored.run(`applyAnalysisSession(payload)`);
 assert.deepEqual(restored.read('analysisSession.outputSelection'),snapshot.output_region);
 assert.deepEqual(restored.read('state.lab.caseIds'),['c0','c2']);
 assert.equal(restored.read('state.lab.step'),3);
 assert.equal(restored.read('explorerState.reference_C'),11.2);
 assert.equal(restored.read('labQuantity().id'),'spatial_variance_C2');
 assert.deepEqual(restored.read('quantileInputSelection().vertices'),[[4,2],[8,6]]);
 assert.deepEqual(restored.read('quantileState.ps'),[.2,.8]);
 assert.equal(restored.read('scanState.grid'),8);
 assert.equal(restored.read('explorerState.result'),null);
 assert.equal(restored.read('state.lab.spatialCache'),null);
 assert.equal(restored.read('labObjects().length'),0);checks++;
 const reordered=JSON.parse(JSON.stringify(snapshot));reordered.study=Object.fromEntries(Object.entries(reordered.study).reverse());
 restored.context.reordered=reordered;restored.run('applyAnalysisSession(reordered)');
 assert.deepEqual(restored.read('state.region.selection'),snapshot.output_region);checks++;
 // A second fresh runtime restores solely from the URL, without browser storage.
 const url=first.run("const testUrl=new URL('http://localhost/');persistAnalysisSession(testUrl);testUrl.href");
 const linked=runtime();linked.context.savedUrl=url;
 linked.run('initializeAnalysisSessions(new URL(savedUrl).searchParams)');
 assert.deepEqual(linked.read('state.region.selection'),snapshot.output_region);
 assert.equal(linked.read('explorerState.reference_C'),11.2);checks++;
 const local=runtime(first.saved);
 assert.deepEqual(local.read('state.region.selection'),snapshot.output_region);checks++;
 for(const corrupt of [
  s=>s.schema='unrecognized',s=>s.study.code='other-model',s=>s.study.manifest='other-source',s=>s.study.output=[6,6],
  s=>s.explorer.case_id='missing',s=>s.explorer.settings.reference_C='11.2',s=>s.explorer.qoi='missing',
  s=>s.output_region={type:'point',frame:'input',vertices:[[1,1]]},
  s=>s.output_region={type:'rectangle',vertices:[[0,0],[9,9]]},
  s=>s.output_region={type:'polygon',vertices:[[0,0],[4,4],[0,4],[4,0]]},
  s=>s.comparison.criteria.probability_budget=5,s=>s.comparison.caseIds=['missing'],
  s=>s.paired_quantiles.ps=[.2,.2],s=>s.model_experiment.draws=1000000
 ]) {
  const invalid=JSON.parse(JSON.stringify(snapshot));corrupt(invalid);restored.context.invalid=invalid;
  const before=restored.read('analysisSnapshot()');assert.throws(()=>restored.run('applyAnalysisSession(invalid)'));
  assert.deepEqual(restored.read('analysisSnapshot()'),before);
 }checks++;
 // Input-domain selection is independent of the common output region, and survives reload.
 first.run(`explorerState.domain='input';explorerSetSelection('rectangle',[[4,4],[8,8]])`);
 const inputSession=first.read('analysisSnapshot()');restored.context.inputSession=inputSession;restored.run('applyAnalysisSession(inputSession)');
 assert.deepEqual(restored.read('explorerState.selection.vertices'),[[4,4],[8,8]]);
 assert.deepEqual(restored.read('state.region.selection'),snapshot.output_region);checks++;
 restored.run(`analysisSetOutputRegion(null);const empty=analysisSnapshot();applyAnalysisSession(empty)`);
 assert.equal(restored.read('state.region.selection'),null);
 assert.equal(restored.read('state.lab.step'),1);checks++;
 // Never label an absolute-temperature context image as a restored probability map.
 restored.context.payload=snapshot;restored.run("payload.explorer.surface='probability';applyAnalysisSession(payload)");
 assert.equal(restored.read('explorerState.surface'),'context_mean');
 assert.equal(restored.read('analysisSnapshot().explorer.surface'),'probability');checks++;
 // Run the actual comparison adapter against the server contract, then inspect its distributions.
 const requestLog=[];let active;
 restored.context.fetch=async(url,options)=>{
  if(options){active=JSON.parse(options.body);requestLog.push(active);return {ok:true,json:async()=>({id:'job-'+active.case_id})}}
  return {ok:true,json:async()=>({status:'complete',progress:1,result:{cases:[{
   case_id:active.case_id,selection:active.selection,settings:active.options,native_dtype:'float32',
   reference:{mode:'custom',mean_C:11.2,values_C:[11.2,11.2,11.2,11.2]},
   samples:Object.fromEntries(['mean_warming_C','maximum_warming_C','minimum_warming_C','warming_area_m2','warming_fraction','spatial_variance_C2','spatial_sd_C'].map(k=>[k,[.2,.3,.4,.5]]))
  }]}})};
 };
 await restored.run("runSpatialComparison(['c0','c2'])");
 assert.equal(requestLog.length,2);
 assert.deepEqual(requestLog[0].selection,snapshot.output_region);
 assert.deepEqual(requestLog[0].options,{reference_mode:'custom',reference_C:11.2,level_C:.7});
 assert.deepEqual(restored.read('labActive().map(o=>o.case.id)'),['c0','c2']);
 assert.ok(Math.abs(restored.read('labActive()[0].mean')-.35)<1e-12);
 assert.equal(restored.read('labActive()[0].quantity.unit'),'°C²');
 restored.run('openComparisonInSpatial()');
 assert.equal(restored.read('explorerState.qoi'),'spatial_variance_C2');
 assert.equal(restored.read('explorerState.reference_C'),11.2);checks++;
 const text=JSON.stringify(restored.read('analysisSnapshot()'));
 assert.ok(text.length<12000);
 for(const key of ['samples','spatialCache','result','job','pilotFiles','maps'])assert.ok(!new RegExp('"'+key+'"\\s*:').test(text));checks++;
 // Results from an obsolete geometry cannot enter the current comparison.
 restored.run('state.lab.spatialCache=null');
 restored.context.fetch=async(url,options)=>{
  if(options)return {ok:true,json:async()=>({id:'stale'})};
  restored.run("analysisSetOutputRegion({type:'point',vertices:[[1.5,1.5]]},'Changed during query')");
  return {ok:true,json:async()=>({status:'complete',result:{cases:[]}})};
 };
 await restored.run("runSpatialComparison(['c0'])");
 assert.equal(restored.read('state.lab.spatialCache'),null);
 assert.match(restored.read('state.region.message'),/changed/);checks++;
 // Draw/ensemble centering yields float64 peak values even when the saved fields are float32.
 const ties=runtime();ties.run(`
  Object.assign(explorerState,{caseId:'c2',qoi:'maximum_warming_C',reference_mode:'draw_mean',limit:.1});
  openSpatialComparison();
  state.lab.spatialCache={key:spatialComparisonSignature(),cases:{c2:{native_dtype:'float32',samples:{maximum_warming_C:Array(4).fill(.1000000005)}}}};
  const o=labObjects().find(o=>o.case.id==='c2');
  require('node:assert/strict').equal(o.nativeFloat32,false);
  require('node:assert/strict').equal(labRisk(o).k,4);
 `);checks++;
 console.log(`Analysis session checks passed: ${checks} (fresh-runtime/URL/local restore, atomic rejection, shared geometry, independent input selection, exact definition handoff and stale-result rejection).`);
})().catch(error=>{console.error(error);process.exitCode=1});
