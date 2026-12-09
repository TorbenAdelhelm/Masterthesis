// UX contracts and numerical presentation invariants for the guided workspace.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const base=path.resolve(__dirname,'../../src/subsurface_uq/visualization');
const roles=['input','output','input_error','output_error','input_deviation','output_deviation'];
const maps=['mean','sd'].map(id=>({id,label:id==='sd'?'Output SD':'Mean warming',unit:'°C',limits:[0,1],palette:['#000','#fff']}));
const study={study_id:'design-test',reference:'TEST',code_commit:'frozen',input_shape:[8,8],cell_size_m:5,background:10.6,
 n_samples:4,n_truths:1,spatial:{native_temperature_shape:[4,4],tile:4,columns:2,roles,labels:roles,limits:Object.fromEntries(roles.map(r=>[r,[-1,1]]))},
 geometry:{},thresholds:[.1],maps,methods:{spread:'Across-field variability.',limits:'One synthetic truth.'},original_browser_url:'../TEST/index.html',
 qois:[{id:'receptor_001',label:'R1',kind:'receptor',scale:1,unit:'°C',location:[1,1]}],contrasts:[],decision_views:{enabled:false},mean_ci_critical:3.182,
 cases:[{id:'c2',profile:'p',family:'gaussian',observations:2,trial:0,design:'balanced',n:4,directory:'case',samples:{receptor_001:[10.6,10.7,10.8,10.9]},images:Object.fromEntries(roles.map(r=>[r,r+'.png'])),native_views:{},maps:Object.fromEntries(maps.map(m=>[m.id,{url:m.id+'.png',native_url:m.id+'.npy',shape:[4,4]}]))}]};
let script=fs.readFileSync(path.join(base,'study_dashboard.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1].replace('__STUDY_DATA__',JSON.stringify(study));
for(const [marker,file] of [['__JOINT_SCRIPT__','study_joint.js'],['__REGION_SCRIPT__','study_region.js'],['__LAB_SCRIPT__','study_distribution.js'],['__WIZARD_SCRIPT__','study_wizard.js']])script=script.replace(marker,fs.readFileSync(path.join(base,file),'utf8'));
script=script.replace('__EXPLORER_SCRIPT__',['study_explorer.js','study_quantiles.js','study_scan.js','study_workspace.js','study_sessions.js','study_design.js'].map(f=>fs.readFileSync(path.join(base,f),'utf8')).join('\n'));
script=script.slice(0,script.indexOf('let resizePending;'));
script+=String.raw`
 const assert=require('node:assert/strict');let checks=0;render=()=>{};paintExplorer=()=>{};
 initializeAnalysisSessions(new URLSearchParams());explorerState.caseId='c2';
 const e=explorerState;
 const samples={mean_warming_C:[0,.1,.2,.3],maximum_warming_C:[0,.2,.4,.6],minimum_warming_C:[-.1,0,.1,.2],
  warming_area_m2:[0,25,50,75],warming_fraction:[0,.25,.5,.75],spatial_variance_C2:[.01,.04,.09,.16],spatial_sd_C:[.1,.2,.3,.4]};
 const statistics=Object.fromEntries(Object.entries(samples).map(([k,x])=>{const s=empiricalEnsemble(x);return [k,{...s,variance:s.sd*s.sd,mean_ci95:[s.mean-3.182*s.sem,s.mean+3.182*s.sem]}]}));
 const r={case_id:'c2',family:'gaussian',domain:'output',n:4,n_cells:16,area_m2:400,bbox:[0,4,0,4],native_dtype:'float32',samples,statistics,
  events:{any_cell:{probability:.75,ci95:[.2,.99]},all_cells:{probability:.25,ci95:[.01,.8]}},
  cell_spread:{rms_cell_sd:.2,mean_cell_sd:.1,mean_cell_variance:.04,maximum_cell_sd:.3,maximum_cell_variance:.09},
  maps:{mean:{},sd:{},probability:{}},settings:explorerSettings(),reference:{mean_C:10.6}};
 function uniqueIds(html){const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);assert.equal(new Set(ids).size,ids.length,'Duplicate control IDs');assert.equal(ids.filter(id=>id==='explorer-canvas').length,1)}
 let html=designExplorerPage();uniqueIds(html);assert.match(html,/data-stage="area"/);assert.match(html,/Continue to measure/);
 assert.match(html,/<div hidden><section class="panel design-measure-panel">/);assert.doesNotMatch(html,/P\(Q > limit\)/);checks++;
 for(const q of explorerQois){e.qoi=q.id;const panel=designMeasurePanel();assert.equal((panel.match(/id="explorer-level"/g)||[]).length,1);assert.equal((panel.match(/id="explorer-limit"/g)||[]).length,1);assert.match(panel,/Reference & additional measures/)}checks++;
 e.qoi='mean_warming_C';designState.stage='measure';html=designExplorerPage();uniqueIds(html);
 assert.equal((html.match(/data-design-measure=/g)||[]).length,3);assert.match(html,/Assess a limit/);assert.match(html,/class="design-limit-field" hidden/);checks++;
 e.result={cases:[r]};e.tab='distribution';designState.stage='results';
 assert.match(designResultTabs(false),/Model experiments/);assert.match(designResultTabs(false),/Variance & SD details/);
 assert.match(designAreaText({type:'rectangle',vertices:[[0,0],[200,200]]}),/1 km²/);checks++;
 html=designExplorerPage();uniqueIds(html);assert.equal((html.match(/class="design-kpi /g)||[]).length,3);assert.doesNotMatch(html,/Exceeds your limit/);assert.match(html,/Middle 90% of realizations/);checks++;
 const initial=samples.mean_warming_C.slice(),hist=designHistogram(initial);assert.equal(hist.counts.reduce((a,b)=>a+b,0),4);assert.deepEqual(initial,samples.mean_warming_C);
 assert.equal(designHistogram([.1,.1,.1,.1]).counts.reduce((a,b)=>a+b,0),4);checks++;
 const camera=designMapCamera([10,30,50,60]);assert.ok(Math.abs(camera.side-22.4)<1e-12);
 assert.ok(Math.abs((10/camera.side)/(20/camera.side)-.5)<1e-12);
 const canvas=$('explorer-canvas'),draws=[];canvas.width=canvas.height=720;canvas.getContext=()=>({clearRect(){},fillRect(){},drawImage(...args){draws.push(args)},beginPath(){},rect(){},moveTo(){},lineTo(){},closePath(){},stroke(){}});
 e.image={regional:true,image:{naturalWidth:4,naturalHeight:4},source:{palette:[[0,0,0,1],[1,1,1,1]],limits:[0,1],unit:'°C'}};
 const selectionBefore=JSON.stringify(e.selection);assert.equal(designPaintExplorer(),true);assert.ok(draws[0][3]>600);assert.equal(JSON.stringify(e.selection),selectionBefore);e.image=null;checks++;
 designState.risk=true;e.limit=.2;html=designExplorerResults(r);assert.match(html,/1 of 4 realizations/);assert.match(html,/Wilson 95%/);assert.equal((html.match(/class="design-kpi /g)||[]).length,4);checks++;
 e.qoi='warming_fraction';e.limit=25;html=designExplorerResults(r);assert.match(html,/<strong>37\.5<\/strong>/);assert.match(html,/2 of 4 realizations/);checks++;
 for(const chart of ['histogram','cdf']){designState.chart=chart;html=designDistribution(r,explorerQois[0]);assert.equal((html.match(/<svg /g)||[]).length,1);assert.match(html,/Expected value/);assert.match(html,/Your limit/)}checks++;
 setContentWidth(350);html=designDistribution(r,explorerQois[0]);assert.match(html,/viewBox="0 0 294 310"/);setContentWidth(null);checks++;
 e.qoi='mean_warming_C';
 explorerContext=()=>{};loadExplorerImages=()=>{};
 for(const stage of ['area','measure','results'])for(const tab of ['distribution','maps','spread','clusters']){
  designState.stage=stage;e.tab=tab;const page=designExplorerPage();uniqueIds(page);
  setDomIds([...page.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]));
  wireExplorer();wireDesignExplorer();setDomIds(null);
 }checks++;
 designState.stage='measure';wireDesignExplorer();$('design-risk-toggle').onchange({target:{checked:false}});assert.equal(designState.risk,false);
 $('explorer-analyze').onclick();assert.equal(designState.stage,'results');assert.equal(e.tab,'distribution');checks++;
 e.result=null;designState.stage='results';html=designExplorerPage();uniqueIds(html);assert.match(html,/Reload analysis/);assert.doesNotMatch(html,/class="design-kpi/);checks++;
 Object.assign(designState,{stage:'measure',risk:true,chart:'cdf',galleryMap:'mean'});const saved=analysisSnapshot();Object.assign(designState,{stage:'area',risk:false,chart:'histogram',galleryMap:'sd'});applyAnalysisSession(saved);
 assert.equal(designState.stage,'measure');assert.equal(designState.risk,true);assert.equal(designState.chart,'cdf');assert.equal(designState.galleryMap,'mean');checks++;
 const before=JSON.stringify(analysisSnapshot());const invalid=JSON.parse(before);invalid.presentation.stage='unknown';assert.throws(()=>applyAnalysisSession(invalid));assert.equal(JSON.stringify(analysisSnapshot()),before);checks++;
 state.fieldMode='draws';html=designFieldsPage();assert.match(html,/Reference errors & field deviations/);assert.equal((html.match(/data-role=/g)||[]).length,6);assert.match(html,/96 × 96 preview/);checks++;
 state.fieldMode='summaries';html=designFieldsPage();assert.equal((html.match(/<img /g)||[]).length,1);assert.match(html,/Spatial statistic/);checks++;
 e.domain='output';e.result={cases:[r]};r.cluster_result={clusters:[{id:7,bbox:[1,3,0,2]}]};
 explorerUseClusterBounds(7);assert.equal(designState.stage,'area');assert.deepEqual(e.selection.vertices,[[0,1],[2,3]]);
 assert.deepEqual(state.region.selection.vertices,[[0,1],[2,3]]);assert.equal(state.region.name,'Cluster 7 bounding rectangle');assert.equal(e.result,null);checks++;
 const input={...r,domain:'input',n:0,samples:{},statistics:{},summary:{mean_log10_k:-9,mean_pointwise_variance:.04}};
 e.domain='input';e.result={cases:[input]};e.selection=explorerFull();e.tab='maps';designState.stage='results';html=designExplorerPage();uniqueIds(html);assert.match(html,/Conditional mean in the selected area/);assert.doesNotMatch(html,/Exceeds your limit/);checks++;
 state.view='lab';state.lab.step=1;state.lab.spatialDefinition=null;loadRegionBackground=()=>{};regionConnect=()=>{};
 analysisSetOutputRegion({type:'rectangle',vertices:[[0,0],[4,4]]},'Shared area');
 html=designComparisonScope();assert.match(html,/Confirm the area and measure/);assert.match(html,/Presets & detailed area controls/);assert.equal((html.match(/id="wizard-next"/g)||[]).length,1);
 setDomIds([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]));wireRegion();wireDistributionWizard();setDomIds(null);checks++;
 console.log('Dashboard design checks passed: '+checks+' (progressive disclosure, unique controls in all views, optional risk, histogram mass, native unit scaling, saved presentation and input-domain semantics).');
`;
let strictIds=null,contentWidth=null;
const nodes=new Map(),node=id=>{if(strictIds&&!strictIds.has(id))return null;if(!nodes.has(id))nodes.set(id,{value:'',innerHTML:'',textContent:'',style:{},hidden:false,checkValidity:()=>true});return nodes.get(id)};
vm.runInNewContext(script,{require,console,URL,URLSearchParams,Blob,setTimeout,clearTimeout,setDomIds:ids=>strictIds=ids?new Set(ids):null,setContentWidth:value=>contentWidth=value,
 document:{getElementById:node,querySelectorAll:()=>[],querySelector:selector=>selector==='#content'&&contentWidth?{getBoundingClientRect:()=>({width:contentWidth})}:null},
 localStorage:{getItem:()=>null,setItem(){}},location:{href:'http://localhost'},history:{replaceState(){}}});
