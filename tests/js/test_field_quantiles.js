const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const base=path.join(__dirname,'../../src/subsurface_uq/visualization');
const code=fs.readFileSync(path.join(base,'study_explorer.js'),'utf8')+'\n'+fs.readFileSync(path.join(base,'study_quantiles.js'),'utf8');
const actual=process.argv[2]?JSON.parse(fs.readFileSync(process.argv[2],'utf8')):null;
const test=String.raw`
const assert=require('node:assert/strict');let checks=0;
const e=explorerState,q=quantileState;
const map={url:'map.png',limits:[0,1],unit:'°C',palette:[[0,0,0],[1,1,1]]};
const patch={id:'p0',bbox:[0,2,0,2],cells:[[0,0],[1,1]]};
const empty={case_id:'c00',selection:{type:'rectangle',vertices:[[1,1],[3,3]]},samples:{warming_area_m2:[1e6,2e6,3e6,4e6]},statistics:{warming_area_m2:{variance:1e12}},native_dtype:'float32',
 input_influence:{candidates:[patch],plan:{candidates:[patch],budget:{baseline_samples:64,inner_samples:16,outer_samples:8}}},
 quantile_result:{n:4,options:{metric:'rms_deviation',quantiles:[.5,.75,.99],band_width:.1,display_size:192,input_selection:{type:'rectangle',frame:'output',vertices:[[0,0],[2,2]]}},input_region:{sites:[[0,0],[0,1],[1,0],[1,1]],n_sites:4,area_m2:100,bbox:[0,2,0,2]},
 scores:[1,2,3,4],metric:{id:'rms_deviation',label:'RMS deviation',unit:'log10(k/m²)'},baseline_maps:{sd:map,probability:{...map,unit:'probability'}},definitions:{},numeric_url:'data.npz',groups:[{quantile:.5,representative_index:1,representative_value:2,value:2.5,band_probability:[.45,.55],indices:[1,2],n:2,tail_count:2,small_group:true,maps:{input:map,sd:map,mean:map,difference:map,probability:map},representative_maps:{input:map,temperature:map,excess:map,difference:map},native_temperature:{url:'native.png'}}]}};
const r=actual||empty;e.result={cases:[r]};e.caseId=r.case_id;e.selection=r.selection;e.qoi='warming_area_m2';e.limit=2.2;e.influenceView='quantiles';e.influenceSelected=r.input_influence.candidates[0].id;
const z=r.quantile_result;q.regionSource='custom';q.region=z.options.input_selection;q.metric=z.options.metric;q.ps=z.options.quantiles;
assert.equal(quantileResult(),z);checks++;
const html=quantilePanel(r);assert.ok(html.includes('Paired input and output quantiles'));assert.ok(html.includes('Native')||html.includes('native'));assert.ok(html.includes('Nearest individual paired draws'));checks++;
q.view='groups';const groups=quantileEvidence(z,r);assert.ok(groups.includes('Pointwise output SD'));assert.ok(groups.includes('95% Wilson'));checks++;
const summary=quantileQSummary(r,z.groups[0].indices);assert.equal(summary.n,z.groups[0].indices.length);assert.equal(summary.k,z.groups[0].indices.filter(i=>r.samples.warming_area_m2[i]/1e6>2.2).length);checks++;
const oldMetric=q.metric;q.metric='spatial_variance';assert.equal(quantileResult(),null);q.metric=oldMetric;checks++;
q.regionSource='full';assert.equal(quantileResult(),null);assert.equal(quantileInputSelection().vertices[1][0],study.input_shape[1]);q.regionSource='custom';checks++;
const overlay=quantileOverlay({type:'rectangle',vertices:[[1,2],[3,4]]},[8,8]);assert.ok(overlay.includes('y="4"'));assert.ok(overlay.includes('width="2"'));checks++;
const plan=quantilePilotPlan();assert.ok(plan);assert.equal(plan.candidates[0].id,'selected-region');assert.equal(plan.retained_sd_fractions.join(','),'0.5,0.75,0.99');assert.ok(plan.candidates[0].cells.length<=256);assert.equal(plan.target.qoi,e.qoi);checks++;
const pilot={schema:'goal-oriented-conditioning-result-v1',status:'complete',plan,model_source_verification:{status:'matched'},baseline_variance:1e12,model_evaluations:448,results:plan.retained_sd_fractions.map(f=>({candidate_id:'selected-region',retained_sd_fraction:f,expected_conditional_variance:5e11,relative_reduction:.5,relative_reduction_ci95:[.3,.7]}))};
assert.ok(quantilePilotMatches(pilot,plan));const different=JSON.parse(JSON.stringify(plan));different.retained_sd_fractions=[.3];assert.ok(!quantilePilotMatches(pilot,different));checks++;
q.pilot=pilot;assert.ok(quantilePilotEvidence(plan).includes('50%'));assert.ok(quantilePilotEvidence(plan).includes('500000000000')||quantilePilotEvidence(plan).includes('0.5'));checks++;
q.pilotFiles={test:'blob:testing'};quantileClear();assert.equal(q.regionSource,'patch');assert.equal(q.pilot,null);assert.equal(revoked[0],'blob:testing');checks++;
console.log('Paired-quantile UI checks passed: '+checks+(actual?' using actual 500-draw comparison.':'.'));
`;
const revoked=[];
vm.runInNewContext(code+test,{require,console,actual,revoked,study:{background:10.6,input_shape:actual?[2560,2560]:[8,8],spatial:{native_temperature_shape:actual?[1028,1028]:[4,4]}},URL:{revokeObjectURL:v=>revoked.push(v)},$:()=>null,
 fmt:v=>String(v),percent:v=>Math.round(v*100)+'%',esc:String,option:(v,label)=>`<option value="${v}">${label}</option>`,extent:a=>[Math.min(...a),Math.max(...a)],axes:()=>({x:v=>v,y:v=>v,top:0,bottom:0,body:''}),line:()=>'',svg:()=>'<svg></svg>'});
