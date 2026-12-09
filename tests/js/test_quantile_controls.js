const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');const base=path.join(__dirname,'../../src/subsurface_uq/visualization');
const code=fs.readFileSync(path.join(base,'study_explorer.js'),'utf8')+'\n'+fs.readFileSync(path.join(base,'study_quantiles.js'),'utf8');
const nodes=new Map();for(const id of ['quantile-run','quantile-metric','quantile-ps','quantile-band','quantile-use-patch','quantile-use-full','quantile-bounds','quantile-bounds-apply','quantile-region-editor','explorer-status'])nodes.set(id,{value:'',message:'',checkValidity:()=>true,setCustomValidity(v){this.message=v},reportValidity(){}});
vm.runInNewContext(code+String.raw`
const assert=require('node:assert/strict');let checks=0,refreshes=0,operation=null;
explorerRefreshEvidence=()=>refreshes++;explorerRun=op=>operation=op;wireQuantiles();
const ps=$('quantile-ps');ps.value='.99, .5, .75';ps.onchange({target:ps});assert.equal(quantileState.ps.join(','),'0.5,0.75,0.99');checks++;
const before=refreshes;ps.value='.5, , .9';ps.onchange({target:ps});assert.ok(ps.message);assert.equal(refreshes,before);checks++;
ps.value='.5,.5';ps.onchange({target:ps});assert.ok(ps.message);checks++;
$('quantile-use-full').onclick();assert.equal(quantileState.regionSource,'full');assert.equal(quantileInputSelection().vertices[1].join(','),'2560,2560');checks++;
$('quantile-bounds').value='100.123456789, 200, 800, 900';$('quantile-bounds-apply').onclick();assert.equal(quantileState.regionSource,'custom');assert.equal(quantileInputSelection().vertices[0][0],100.123457);checks++;
$('quantile-bounds').value=', 200,800,900';$('quantile-bounds-apply').onclick();assert.match(explorerState.message,/valid input rectangle/);checks++;
$('quantile-run').onclick();assert.equal(operation,'quantiles');checks++;
$('quantile-use-patch').onclick();assert.equal(quantileState.regionSource,'patch');checks++;
console.log('Quantile control checks passed: '+checks);
`,{require,console,study:{background:10.6,input_shape:[2560,2560],spatial:{native_temperature_shape:[1028,1028]}},document:{querySelectorAll:()=>[]},$:id=>nodes.get(id)||null});
