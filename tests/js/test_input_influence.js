// Input/output framing, target invalidation, plan exports and completed-result lineage.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const code=fs.readFileSync(path.join(__dirname,'../../src/subsurface_uq/visualization/study_explorer.js'),'utf8');
const nodes=new Map(),rects=[];
const context={clearRect(){},drawImage(){},beginPath(){},rect(...v){rects.push(v)},arc(){},lineTo(){},moveTo(){},closePath(){},stroke(){},strokeRect(...v){rects.push(v)}};
const canvas={width:560,height:560,getContext:()=>context,getBoundingClientRect:()=>({left:0,top:0,width:560,height:560})};
for(const id of ['influence-target','influence-grid','influence-run','influence-plan','influence-csv','influence-confirmation','influence-confirmed','influence-detail'])nodes.set(id,{});
nodes.set('influence-canvas',canvas);
class FakeImage{set src(v){this.onload()}}
const fixture=process.argv[2]?JSON.parse(fs.readFileSync(process.argv[2],'utf8')):null;
const checks=String.raw`
const assert=require('node:assert/strict');let count=0;
const p={id:'p00-00',rank:1,grid_row:0,grid_column:0,bbox:[0,320,0,320],cells:[[0,0]],n_sites:1,feature:'mean_log10_at_preview_cells',score:.05,score_ci95:[.02,.1],rank_interval80:[1,4],cv_r2:.03,correlation:-.22,top5_frequency:.8,usable:true};
const s={n:500,options:{target:'qoi',qoi:'warming_area_m2',grid:8},target:{kind:'qoi',qoi:'warming_area_m2',variance:1e12},candidates:[p],map:{url:'preview.png',limits:[0,.05],palette:[[0,0,0],[1,1,1]]},definitions:{score:'association',cv_r2:'held out',stability:'bootstrap',limits:'not causal'}};
s.plan={case:{directory:'profile/case'},selection:{type:'rectangle',vertices:[[240,200],[760,800]]},settings:{reference_mode:'background'},source_manifest_sha256:'a'.repeat(64),input_summary_sha256:'b'.repeat(64),target:s.target,candidates:[p],budget:{baseline_samples:64,inner_samples:16,outer_samples:8}};
const e=explorerState;e.tab='influence';e.qoi='warming_area_m2';e.selection=s.plan.selection;e.result={cases:[{input_influence:s}]};
assert.equal(explorerCurrentInfluence(),s);count++;
e.qoi='mean_warming_C';assert.equal(explorerCurrentInfluence(),null);count++;
e.qoi='warming_area_m2';e.influence.grid=12;assert.equal(explorerCurrentInfluence(),null);count++;
e.influence.grid=8;const html=explorerInfluence({input_influence:s});
assert.ok(html.includes('baseline target variance 1 km⁴'));assert.ok(html.includes('not the probability'));count++;
const v={schema:'goal-oriented-conditioning-result-v1',status:'complete',plan:s.plan,model_source_verification:{status:'matched'},budget:s.plan.budget,baseline_variance:1e12,results:[{candidate_id:p.id,expected_conditional_variance:9e11,relative_reduction:.1,relative_reduction_ci95:[-.1,.2]}]};
assert.ok(explorerConfirmationMatches(v,s));count++;
const bad=JSON.parse(JSON.stringify(v));bad.plan.source_manifest_sha256='different';assert.ok(!explorerConfirmationMatches(bad,s));count++;
bad.plan.source_manifest_sha256=s.plan.source_manifest_sha256;bad.model_source_verification.status='different';assert.ok(!explorerConfirmationMatches(bad,s));count++;
e.confirmation=v;assert.ok(explorerConfirmationHtml(s).includes('-10%'));count++;
wireExplorerInfluence();assert.equal(rects.length,2);assert.ok(Math.abs(rects[0][0]-1006/2560*560)<1e-9);count++;
$('influence-plan').onclick();assert.ok(downloaded.name.includes('conditioning-plan'));assert.equal(downloaded.blob.type,'application/json');count++;
e.influenceSelected=p.id;explorerInvalidate();assert.equal(e.confirmation,null);assert.equal(e.influenceSelected,null);count++;
if(fixture){const f=fixture.input_influence;e.qoi=f.target.qoi;e.influence=f.options;e.result={cases:[fixture]};assert.equal(explorerCurrentInfluence(),f);assert.ok(explorerInfluence(fixture).includes('Screen input regions'));count++}
console.log('Input-influence UI checks passed: '+count);
`;
let downloaded;
vm.runInNewContext(code+checks,{require,console,fixture,study:{background:10.6,input_shape:[2560,2560],spatial:{native_temperature_shape:[1028,1028]}},$:id=>nodes.get(id)||null,rects,document:{querySelectorAll:()=>[]},Image:FakeImage,Blob,downloadBlob:(blob,name)=>{downloaded={blob,name}},get downloaded(){return downloaded},esc:String,fmt:(v)=>String(v),percent:v=>`${Math.round(v*100)}%`,option:(v,label)=>`<option value="${v}">${label}</option>`});
