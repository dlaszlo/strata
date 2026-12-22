import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import {nativeGateway} from '../server/native-gateway.mjs';
import {looksLikeStrataModelId, sameModelName} from '../server/model-ids.mjs';
const listen=server=>new Promise(r=>server.listen(0,'127.0.0.1',()=>r(server.address().port)));
const close=server=>new Promise(r=>{server.closeAllConnections();server.close(r);});

test('which names are Strata catalog ids (#6778)',()=>{
  for(const n of ['iq3_s','IQ2_XS','q2_0','ud-q4_k_xl','UD-IQ4_XS-v31','sq-15','gyro-s','inkling-2-mini-sq-10','hy4-flash-sq-64','qwen3.8-flash-next-iq3_s'])assert.equal(looksLikeStrataModelId(n),true,n);
  for(const n of ['gpt-4o','claude-5-5-sonnet','x','local-model','llama-3.1-8b','', undefined, null, 5])assert.equal(looksLikeStrataModelId(n),false,String(n));
  assert.equal(sameModelName('Qwen3.8-Flash-Next-IQ3_S','iq3_s'),true);
  assert.equal(sameModelName('ud-iq3_xxs','iq3_xxs'),false);
  assert.equal(sameModelName('iq3_s','iq2_xs'),false);
});

test('explicit families stay distinct even with the same build name', () => {
  const names = ['mistral-5-nano', 'comet-60b-a12b', 'nemochonk-ultra', 'qwen4-35b-a3b-ultra'];
  for (const asked of names) {
    assert.equal(looksLikeStrataModelId(asked.toUpperCase()), true, asked);
    for (const loaded of names) {
      assert.equal(sameModelName(asked.toUpperCase(), loaded), asked === loaded, asked + ' vs ' + loaded);
    }
  }
  for (const alias of ['nemochonk', 'nemochonk-nano-95b-a7b', 'nemochonk-nano-95b-a7b-ultra']) {
    assert.equal(sameModelName(alias, 'nemochonk-ultra'), true, alias);
  }
  assert.equal(sameModelName('nemochonk-compact', 'nemochonk-ultra'), false);
});

test('the Muse names of one build match each other, another build or family does not', () => {
  const same = ['glimmer-gsq-rco-iq3_s', 'muse-glimmer-gsq-rco-iq3_s', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S', 'gsq-rco-iq3_s'];
  for (const asked of same) for (const loaded of same) assert.equal(sameModelName(asked, loaded), true, asked + ' vs ' + loaded);
  const others = ['glimmer-gsq-rco-iq2_xs', 'muse-glimmer-1.5-30b-gsq-rco-iq3_xxs', 'qwen4-35b-a3b-gsq-rco-iq3_s', 'nemochonk-gsq-rco-iq3_s', 'mistral-5-nano'];
  for (const loaded of same.slice(0, 3)) {
    for (const family of ['muse-glimmer', 'Muse-Glimmer-1.5-30B']) assert.equal(sameModelName(family, loaded), true, family + ' vs ' + loaded);
    for (const other of others) {
      assert.equal(looksLikeStrataModelId(other), true, other);
      assert.equal(sameModelName(other, loaded), false, other + ' vs ' + loaded);
      assert.equal(sameModelName(loaded, other), false, loaded + ' vs ' + other);
    }
  }
});

test('a request for another Strata size is a 404 naming the loaded model, on all three routes; placeholders and the loaded name still work (#6778)',{timeout:10000},async()=>{
  const received=[];const engine=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;received.push(JSON.parse(text));res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify({type:'message',content:[{type:'text',text:'Hi'}],usage:{input_tokens:1,output_tokens:1}}));});
  const port=await listen(engine);const records=[];
  const serving={open:value=>{const r={...value,id:String(records.length)};records.push(r);return r;},mark:(id,value)=>Object.assign(records[Number(id)],value),finish:(id,value)=>Object.assign(records[Number(id)],value)};
  const loaded={id:'only',apiModelId:'iq2_xs',aliases:['iq2_xs'],status:'ready',port,key:'k',gpus:[0]};
  const control={readyInstances:()=>[loaded],resolveInstance:id=>{const found=id===loaded.id||id===loaded.apiModelId||loaded.aliases.includes(id)||(!id)?loaded:undefined;if(!found)throw new Error('Choose a loaded model ID.');return found;}};
  const gateway=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;await nativeGateway({req,res,path:req.url,body:JSON.parse(text),control,serving});});
  const p=await listen(gateway);
  const call=(path,body)=>fetch(`http://127.0.0.1:${p}${path}`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  try{
    for(const [path,extra] of [['/v1/chat/completions',{messages:[]}],['/v1/messages',{messages:[],max_tokens:5}],['/v1/responses',{input:'Hi'}]]){
      const before=received.length;
      for (const model of ['iq3_s', 'mistral-5-nano', 'comet-60b-a12b', 'nemochonk', 'NemoChonk-Nano-95B-A7B', 'qwen4-35b-a3b']) {
        const r = await call(path, {model, ...extra});
        assert.equal(r.status, 404, path + ' ' + model);
        const e = (await r.json()).error;
        assert.equal(e.code, 'model_not_found');
        assert.equal(e.param, 'model');
        assert.ok(e.message.includes('"' + model + '" is not loaded'));
        assert.match(e.message, /"iq2_xs"/);
      }
      assert.equal(received.length,before,'nothing reached the engine');
    }
    let r=await call('/v1/chat/completions',{model:'gpt-4o',messages:[]});assert.equal(r.status,200);await r.text();assert.equal(received.at(-1).model,'iq2_xs');
    r=await call('/v1/chat/completions',{model:'Qwen3.8-Flash-Next-IQ2_XS',messages:[]});assert.equal(r.status,200);await r.text();assert.equal(received.at(-1).model,'iq2_xs');
    r=await call('/v1/chat/completions',{model:'iq2_xs',messages:[]});assert.equal(r.status,200);await r.text();
  }finally{await close(gateway);await close(engine);}
});
