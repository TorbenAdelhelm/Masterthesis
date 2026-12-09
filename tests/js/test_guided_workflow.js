const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const base=path.resolve(__dirname,'../../src/subsurface_uq/visualization');
const cases=[];
for(const [j,family] of ['gaussian','matern32_radial'].entries())for(const observations of [0,2]){
 const id='c'+j+observations,warming=[.1,.2,.3,.4].map(v=>v+j*.05+observations*.01);
 cases.push({id,profile:'p'+j,family,observations,trial:0,design:observations?'balanced-000':'prior',n:4,
   samples:{receptor_001:warming.map(v=>v+10.6)},decision_receptors:{receptor_001:{warming,dtype:'float64'}},images:{},native_views:{}});
}
const study={study_id:'guided-test',reference:'RUN_TEST',cases,input_shape:[8,8],cell_size_m:5,background:10.6,
 n_samples:4,n_truths:1,spatial:{native_temperature_shape:[4,4],tile:4,columns:2},geometry:{},maps:[],thresholds:[.1],
 qois:[{id:'receptor_001',label:'R1',kind:'receptor',unit:'°C',scale:1,location:[1,1],definition:'Fixed cell.'}],
 contrasts:[],decision_views:{enabled:false},probability_intervals:{},mean_ci_critical:3.182};
let script=fs.readFileSync(path.join(base,'study_dashboard.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
script=script.replace('__STUDY_DATA__',JSON.stringify(study));
for(const [marker,file] of [['__JOINT_SCRIPT__','study_joint.js'],['__REGION_SCRIPT__','study_region.js'],['__LAB_SCRIPT__','study_distribution.js'],['__WIZARD_SCRIPT__','study_wizard.js'],['__EXPLORER_SCRIPT__','study_explorer.js']])script=script.replace(marker,fs.readFileSync(path.join(base,file),'utf8'));
script=script.slice(0,script.indexOf('let resizePending;'));
script+=String.raw`
const assert=require('node:assert/strict');let checks=0;render=()=>{};plotWidth=()=>700;
state.view='lab';wizardPreset('receptor_001');
assert.equal(state.lab.step,1);assert.equal(state.lab.target,'preset:receptor_001');assert.deepEqual(state.region.selection.vertices,[[1.5,1.5]]);checks++;
assert.ok(wizardNext());assert.equal(state.lab.step,2);assert.equal(wizardCases().length,4);checks++;
wizardConfigure([]);assert.equal(wizardAnalyse(),false);assert.equal(state.lab.step,2);checks++;
wizardConfigure(['c02']);assert.ok(wizardAnalyse());assert.equal(state.lab.step,3);assert.equal(labActive().length,1);assert.equal(labActive()[0].case.id,'c02');checks++;
wizardConfigure(['c00','c12']);wizardAnalyse();assert.equal(state.lab.question,'matrix');assert.equal(state.lab.chart,'cloud');assert.deepEqual(labActive().map(o=>o.case.id),['c00','c12']);checks++;
state.lab.step=1;state.lab.ready=true;setRegion({type:'rectangle',frame:'output',vertices:[[0,0],[2,2]]},'New region');
assert.equal(state.lab.target,'region');assert.equal(state.lab.ready,false);assert.equal(labObjects().length,0);checks++;
state.lab.regionQuantity=state.region.quantity='mean_warming_C';state.lab.step=3;
const url=new URL('http://localhost/?view=lab');persistDistributionWizard(url);
const stored=JSON.parse(localStorage.getItem('lgcnn-guided-'+study.study_id));
assert.equal(stored.target,'region');assert.ok(!('distributionCache' in stored));assert.ok(!('samples' in stored));checks++;
state.lab.scopeSynced=false;state.region.selection=null;initializeDistributionWizard(url.searchParams);
assert.equal(state.lab.target,'region');assert.equal(state.lab.step,3);assert.deepEqual(state.region.selection.vertices,[[0,0],[2,2]]);assert.equal(labObjects().length,0);checks++;
wizardPreset('receptor_001');wizardConfigure(['c00','c02']);wizardAnalyse();
state.lab.tab='distribution';state.lab.chart='cloud';let html=wizardScientificView(labActive());
assert.equal((html.match(/<svg /g)||[]).length,1);assert.match(html,/Output distributions under different input information states/);checks++;
state.lab.chart='cdf';html=wizardScientificView(labActive());assert.equal((html.match(/<svg /g)||[]).length,1);assert.match(html,/Separate empirical cumulative output distributions/);checks++;
state.region.selection=null;state.lab.step=1;assert.equal(wizardNext(),false);checks++;
state.region.selection={type:'rectangle',frame:'output',vertices:[[0,0],[2,2]]};state.lab.scopeSynced=false;state.view='regions';openGuidedRegion();assert.equal(state.lab.step,2);assert.equal(state.lab.scopeSynced,true);assert.equal(state.lab.target,'region');assert.deepEqual(state.region.selection.vertices,[[0,0],[2,2]]);checks++;
state.lab.step=3;state.lab.ready=true;state.lab.scopeSynced=false;state.lab.target=null;wizardConfigure(['c00','c02']);state.lab.ready=true;const page=distributionWizardPage();assert.equal(state.lab.ready,true);assert.match(page,/Analysis/);checks++;
console.log('Guided workflow checks passed: '+checks+' (step order, empty selection, exact case subset, changed-region invalidation, reload scope and one chart at a time).');
`;
const saved=new Map();
vm.runInNewContext(script,{require,console,URL,Blob,Float32Array,document:{getElementById:()=>null,querySelectorAll:()=>[],querySelector:()=>null},localStorage:{getItem:k=>saved.get(k)||null,setItem:(k,v)=>saved.set(k,v)}});
