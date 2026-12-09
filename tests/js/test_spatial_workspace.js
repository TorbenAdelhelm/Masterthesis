// Event-level regression checks, independent of a browser and study downloads.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=path.resolve(__dirname,'../..'),base=path.join(root,'src/subsurface_uq/visualization');
const study={study_id:'drawing-test',input_shape:[2560,2560],background:10.6,n_samples:500,cell_size_m:5,reference:'RUN_TEST',
 spatial:{native_temperature_shape:[1028,1028],tile:96,columns:10},geometry:{mean_anomaly_roi:[296,596,456,636]},
 qois:[{id:'receptor_001',label:'R1',kind:'receptor',location:[312,532],scale:1,unit:'°C'}],thresholds:[.1],maps:[],
 cases:[{id:'c00',profile:'p',family:'gaussian',observations:128,trial:0,design:'balanced-000',n:500}],decision_views:{enabled:false}};
let script=fs.readFileSync(path.join(base,'study_dashboard.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
script=script.replace('__STUDY_DATA__',JSON.stringify(study)).replace('__JOINT_SCRIPT__',fs.readFileSync(path.join(base,'study_joint.js'),'utf8')).replace('__REGION_SCRIPT__',fs.readFileSync(path.join(base,'study_region.js'),'utf8')).replace('__LAB_SCRIPT__',fs.readFileSync(path.join(base,'study_distribution.js'),'utf8')).replace('__WIZARD_SCRIPT__',fs.readFileSync(path.join(base,'study_wizard.js'),'utf8')).replace('__EXPLORER_SCRIPT__',fs.readFileSync(path.join(base,'study_explorer.js'),'utf8'));
script=script.slice(0,script.indexOf('let resizePending;'));
const nodes=new Map(),bounds={left:30,top:80,width:540,height:540};
function node(id){if(!nodes.has(id))nodes.set(id,{value:'',dataset:{},style:{},width:768,height:768,setPointerCapture(){},releasePointerCapture(){},getBoundingClientRect:()=>bounds});return nodes.get(id)}
const document={getElementById:node,querySelectorAll:()=>[],querySelector:()=>null};
script+=String.raw`
const assert=require('node:assert/strict');
render=()=>{};loadRegionBackground=()=>{};regionConnect=()=>{};paintRegion=()=>{};
state.view='regions';state.region.service=true;let checks=0;
function mouse(vertex,surface,focus){
 const input=surface==='input',offset=input?766:0,origin=input&&focus?766:0,size=input&&!focus?2560:1028;
 return {clientX:30+(vertex[0]+offset-origin)/size*540,clientY:80+(1-(vertex[1]+offset-origin)/size)*540,pointerId:1};
}
for(const [surface,focus] of [['mean',false],['input',false],['input',true]]){
 const r=state.region;r.surface=surface;r.focus=focus;r.tool='rectangle';wireRegion();
 const canvas=$('region-canvas');canvas.onpointerdown(mouse([520,300],surface,focus));canvas.onpointerup(mouse([540,320],surface,focus));
 assert.deepEqual(r.selection,{type:'rectangle',frame:'output',vertices:[[520,300],[540,320]]});checks++;
 r.tool='point';wireRegion();canvas.onclick(mouse([532.5,312.5],surface,focus));
 assert.deepEqual(r.selection,{type:'point',frame:'output',vertices:[[532.5,312.5]]});checks++;
}
const r=state.region;r.tool='polygon';r.surface='mean';r.focus=false;r.vertices=[];wireRegion();
for(const p of [[500,300],[550,300],[500,350]])$('region-canvas').onclick(mouse(p,'mean',false));
assert.equal(r.vertices.length,3);finishRegionPolygon();assert.equal(r.selection.type,'polygon');
assert.equal(r.selection.vertices.length,3);assert.equal(r.vertices.length,0);checks++;
r.surface='input';r.focus=false;r.tool='point';wireRegion();const before=JSON.stringify(r.selection);
$('region-canvas').onclick({clientX:31,clientY:81});assert.equal(JSON.stringify(r.selection),before);assert.match(r.message,/inside/);checks++;

wireRegion();$('region-full-output').onclick();
assert.deepEqual(r.selection,{type:'rectangle',frame:'output',vertices:[[0,0],[1028,1028]]});
assert.match(regionSelectionText(),/Entire output/);checks++;
const maskBefore=JSON.stringify(r.selection);$('region-full-input').onclick();
assert.equal(r.surface,'input');assert.equal(r.focus,false);assert.equal(JSON.stringify(r.selection),maskBefore);
assert.deepEqual(regionCamera().shape,[2560,2560]);checks++;
wireRegion();$('region-focus').onclick();assert.equal(r.focus,true);assert.equal(JSON.stringify(r.selection),maskBefore);checks++;
r.tool='polygon';r.vertices=[[10,10],[20,10],[20,20]];wireRegion();$('region-undo').onclick();assert.equal(r.vertices.length,2);checks++;
wireRegion();let prevented=false;$('region-canvas').onkeydown({key:'Escape',preventDefault(){prevented=true}});
assert.equal(r.vertices.length,0);assert.ok(prevented);checks++;
const stat={n:500,mean:.3,sd:.2,sem:.01,q05:.05,median:.25,q95:.7,mean_ci95:[.28,.32],
 upper_tail_mean95:.8,truth:.2,bias_to_truth:.1,crps:.1,quantile_ci95:{'.05':[0,.1],'.5':[.2,.3],'.95':[.6,.8]},prefixes:[]};
stat.quantile_ci95={'0.05':[0,.1],'0.5':[.2,.3],'0.95':[.6,.8]};
const risk={probability:.6,count:3,n:5,indices:[0,1,2],screen:'Above tolerance',adjusted_ci95:[.3,.8],ci95:[.4,.7],
 expected_excess_C:.1,excess_mcse_C:.01,conditional_excess_C:.2};
const result={case_id:'c00',family:'gaussian',profile:'p',observations:128,n:5,n_cells:4,area_m2:100,
 statistics:Object.fromEntries(regionQois.map(q=>[q.id,stat])),samples:Object.fromEntries(regionQois.map(q=>[q.id,[0,.1,.2,.3,.4]])),
 risks:Object.fromEntries(['temperature','area','either','both'].map(k=>[k,risk])),
 map_descriptors:{sd:{label:'Temperature SD',unit:'°C',palette:['#000','#fff'],limits:[0,.2]}},maps:{sd:'sd.png'},numeric_url:'maps.npz',preview_shape:[2,2]};
r.criteriaDirty=false;r.result={cases:[result],comparisons:4};r.resultKey=regionSignature();r.job='test';plotWidth=()=>800;
assert.match(regionSummary(),/region-risk above/);checks++;
for(const view of ['distribution','risk','maps','precision']){
 r.resultView=view;const html=regionResults();assert.match(html,/data-region-view="precision"/);
 assert.match(html,/Draws CSV/);assert.match(html,view==='distribution'?/Empirical probability/:view==='risk'?/Likelihood under/:view==='maps'?/Selected-region colour scale/:/precision of expectation/);checks++;
}
setRegion({type:'rectangle',frame:'output',vertices:[[520,300],[540,320]]},'Zoom test');
r.surface='mean';toggleRegionZoom();assert.ok(r.zoom&&r.zoom.w<1028);checks++;
for(const surface of ['mean','input']){r.surface=surface;const canvas=$('region-canvas'),screen=regionScreenPoint([532.5,312.5],canvas),p=regionPointer({clientX:30+screen[0]/768*540,clientY:80+screen[1]/768*540},canvas);assert.ok(Math.abs(p[0]-532.5)<1e-9&&Math.abs(p[1]-312.5)<1e-9);checks++}
wireRegion();$('region-full-output').onclick();assert.equal(r.zoom,null);checks++;
r.criteriaDirty=true;assert.equal(regionCurrent(),null);assert.equal(regionResults(),'');checks++;
console.log('Spatial workspace checks passed: '+checks+' (drawing, full domains, keyboard tools, scoped views, risk status and stale-result rejection).');

`;
vm.runInNewContext(script,{require,console,document,localStorage:{getItem:()=>null},Blob});
