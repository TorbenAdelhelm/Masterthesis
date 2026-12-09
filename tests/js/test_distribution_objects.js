const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const base=path.resolve(__dirname,'../../src/subsurface_uq/visualization');
function fixture(){
 const families=['gaussian','matern32_radial','exponential_radial'],counts=[0,64,128,256],cases=[],laws={},inputs={};
 for(const [j,family] of families.entries())for(const observations of counts){const profile='p'+j,id='c'+String(cases.length).padStart(2,'0'),warming=Array.from({length:8},(_,i)=>i*.1+j*.05+observations*.001);
 cases.push({id,profile,family,observations,trial:0,design:observations?'balanced-000':'prior',n:8,
 samples:{receptor_001:warming.map(v=>v+10.6)},decision_receptors:{receptor_001:{warming,dtype:'float64'}},images:{},native_views:{}});
 inputs[id]={rms_pointwise_sd_log10:.2/Math.sqrt(1+observations/64),remaining_prior_variance_fraction:1/(1+observations/64),observation_cells:[]};laws[profile]={mean_log10_k:-9,covariance:{sigma_R:.2,ell_row_m:100,ell_col_m:100,angle_deg:0}};}
 const contrasts=[];for(const a of cases)for(const b of cases)if(a.id<b.id&&(a.profile===b.profile||a.observations===b.observations))contrasts.push({a:a.id,b:b.id,kind:a.profile===b.profile?'counts':'kernels'});
 return {study_id:'unit',reference:'RUN_TEST',input_shape:[2560,2560],background:10.6,n_samples:8,cell_size_m:5,mean_ci_critical:2.3646,
 spatial:{native_temperature_shape:[1028,1028],tile:96,columns:10},geometry:{},thresholds:[.1],maps:[],cases,contrasts,input_context:{laws,cases:inputs},
 qois:[{id:'receptor_001',label:'R1',kind:'receptor',unit:'°C',scale:1,location:[312,532],definition:'Fixed receptor'}],decision_views:{enabled:false},probability_intervals:{}};
}
const data=process.argv[2]?JSON.parse(fs.readFileSync(process.argv[2],'utf8')):fixture();
let script=fs.readFileSync(path.join(base,'study_dashboard.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
script=script.replace('__STUDY_DATA__',JSON.stringify(data));for(const [marker,file] of [['__JOINT_SCRIPT__','study_joint.js'],['__REGION_SCRIPT__','study_region.js'],['__LAB_SCRIPT__','study_distribution.js'],['__WIZARD_SCRIPT__','study_wizard.js'],['__EXPLORER_SCRIPT__','study_explorer.js']])script=script.replace(marker,fs.readFileSync(path.join(base,file),'utf8'));
script=script.slice(0,script.indexOf('let resizePending;'));
script+=String.raw`
const assert=require('node:assert/strict');let checks=0;plotWidth=()=>700;downloadBlob=()=>{};
assert.throws(()=>empiricalEnsemble([NaN,2]));assert.throws(()=>empiricalEnsemble([1]));checks++;
const fixed=empiricalEnsemble([0,1,2,3]);assert.equal(fixed.mean,1.5);assert.equal(fixed.median,1.5);assert.equal(fixed.cdf(1),.5);assert.ok(Math.abs(fixed.tailMean95-3)<1e-12);assert.ok(Math.abs(fixed.sd-Math.sqrt(5/3))<1e-12);checks++;
assert.equal(empiricalWasserstein([0,2],[1]),1);assert.equal(empiricalWasserstein([0,0,2,2],[0,2]),0);assert.equal(empiricalWasserstein([0,1],[3,4]),3);checks++;
const tied={quantity:{scale:1},raw:Array.from(new Float32Array([0,.1,.2])),samples:[0,.1,.2],nativeFloat32:true,n:3};
assert.equal(labRisk(tied,{limit:.1,direction:'upper'}).k,1);assert.equal(labRisk(tied,{limit:.1,direction:'lower'}).k,1);checks++;
state.lab.target='preset:'+study.qois.find(q=>q.kind==='receptor').id;
for(const [question,n] of [['counts',4],['kernels',3],['matrix',12]]){state.lab.question=question;assert.equal(labActive().length,n);checks++;
 for(const tab of ['distribution','transfer','differences','decision']){state.lab.tab=tab;assert.ok(wizardScientificView(labActive()).length>100);checks++;}}
state.lab.question='counts';const objects=labActive(),prior=objects.find(o=>o.case.observations===0),current=objects.find(o=>o.case.observations===128),d=labDifference(current,prior);
assert.ok(labPaired(current,prior));assert.ok(d.ci&&d.ci[0]<=d.mean&&d.ci[1]>=d.mean);assert.ok(d.w1>=Math.abs(d.mean)-1e-12);checks++;
const singleton={...current,case:{...current.case,id:'unrecorded'}};assert.equal(labDifference(singleton,prior).ci,null);checks++;
state.lab.question='matrix';auditOut.preset=labActive().map(o=>{const b=labActive().find(b=>b.case.profile===o.case.profile&&b.case.observations===0),d=labDifference(o,b),risk=labRisk(o);if(o.case.risk){const r=o.case.risk.thresholds.find(r=>r.threshold_C===.1);if(r)assert.equal(risk.k,r.checkpoints.at(-1).receptors[study.qois.find(q=>q.kind==='receptor').id].exceedance_count)}return {id:o.case.id,n:o.n,mean:o.mean,sd:o.sd,q05:o.q05,q95:o.q95,w1:d.w1,paired_mcse:d.sem,count_above_0_1:risk.k}});checks++;const exported=exportDistributionObjects();assert.equal(exported.cases.length,12);assert.equal(exported.kernel_probability_weights,null);
assert.ok(exported.cases.every(c=>c.n*c.weight_per_sample===1&&c.values.length===c.n));assert.ok(exported.cases.every(c=>!c.field_ensemble||c.field_ensemble.shape[0]===c.n));checks++;
if(regionalData){const r=state.region;r.selection=regionalData[0].selection;r.criteria=regionalData[0].criteria;r.criteriaDirty=false;r.distributionCache={key:regionSignature(),cases:Object.fromEntries(regionalData.map(c=>[c.case_id,c]))};state.lab.target='region';state.lab.regionQuantity='mean_warming_C';const objects=labActive();assert.equal(objects.length,12);auditOut.region=objects.map(o=>{const b=objects.find(b=>b.case.profile===o.case.profile&&b.case.observations===0),d=labDifference(o,b);return {id:o.case.id,n:o.n,mean:o.mean,sd:o.sd,q05:o.q05,q95:o.q95,w1:d.w1,paired_mcse:d.sem}});checks++;}
const r=state.region,c=study.cases[0];r.criteriaDirty=false;r.distributionCache={key:regionSignature(),cases:{[c.id]:{samples:Object.fromEntries(regionQois.map(q=>[q.id,[1,2,3,4]])),native_dtype:'float32'}}};
state.lab.target='region';state.lab.regionQuantity='mean_warming_C';assert.equal(labObjects().length,1);assert.equal(labObjects()[0].mean,2.5);checks++;
r.criteriaDirty=true;assert.equal(labObjects().length,0);checks++;
console.log('Distribution object checks passed: '+checks+' (empirical law, distance, native ties, comparison scopes, pairing, exports and custom-region lineage).');
`;
const auditOut={},regionalData=process.argv[4]?JSON.parse(fs.readFileSync(process.argv[4],'utf8')):null;
vm.runInNewContext(script,{require,console,auditOut,regionalData,document:{getElementById:()=>null,querySelectorAll:()=>[]},localStorage:{getItem:()=>null},Blob,Float32Array});

if(process.argv[3])fs.writeFileSync(process.argv[3],JSON.stringify(auditOut,null,2));
