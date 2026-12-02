import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const RAW = path.join(ROOT, 'data', 'raw', 'UCI_Credit_Card.csv');
const SAMPLE = path.join(ROOT, 'data', 'processed', 'credit_default_5000.csv');
const SEED = 20261206;
const CATS = ['SEX', 'EDUCATION', 'MARRIAGE'];
const TARGET = 'default.payment.next.month';
const ID = 'ID';

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; };
}
function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0].split(',').map(x => x.replace(/^"|"$/g, ''));
  return lines.slice(1).map(line => {
    const vals = line.split(',');
    const row = {};
    headers.forEach((h, i) => row[h] = Number(vals[i]));
    return row;
  });
}
function writeCsv(file, headers, rows) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, [headers.join(','), ...rows.map(r => headers.map(h => r[h]).join(','))].join('\n') + '\n', 'utf8');
}
function sampleStratified(rows, n, seed) {
  const random = rng(seed), groups = new Map();
  for (const row of rows) { const k = row[TARGET]; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(row); }
  const keys = [...groups.keys()].sort();
  const counts = keys.map(k => Math.floor(n * groups.get(k).length / rows.length));
  let rem = n - counts.reduce((a, b) => a + b, 0);
  const fractions = keys.map((k, i) => ({ i, f: n * groups.get(k).length / rows.length - counts[i] })).sort((a, b) => b.f - a.f);
  for (let i = 0; i < rem; i++) counts[fractions[i].i]++;
  const result = [];
  keys.forEach((k, i) => {
    const g = groups.get(k).slice();
    for (let j = g.length - 1; j > 0; j--) { const x = Math.floor(random() * (j + 1)); [g[j], g[x]] = [g[x], g[j]]; }
    result.push(...g.slice(0, counts[i]));
  });
  for (let i = result.length - 1; i > 0; i--) { const x = Math.floor(random() * (i + 1)); [result[i], result[x]] = [result[x], result[i]]; }
  return result;
}
function stratifiedSplit(rows, testFraction, seed) {
  const random = rng(seed), train = [], test = [];
  for (const y of [0, 1]) {
    const group = rows.filter(r => r[TARGET] === y);
    for (let i = group.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [group[i], group[j]] = [group[j], group[i]]; }
    const nTest = Math.round(group.length * testFraction);
    test.push(...group.slice(0, nTest)); train.push(...group.slice(nTest));
  }
  return { train, test };
}
function describe(rows, cols) {
  return Object.fromEntries(cols.map(c => {
    const xs = rows.map(r => r[c]).sort((a, b) => a - b), mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    const q = p => xs[Math.floor((xs.length - 1) * p)];
    return [c, {mean, sd: Math.sqrt(xs.reduce((s, x) => s + (x - mean) ** 2, 0) / xs.length), min: xs[0], q1: q(.25), median: q(.5), q3: q(.75), max: xs.at(-1)}];
  }));
}
function pearson(rows,a,b) {const ma=rows.reduce((s,r)=>s+r[a],0)/rows.length,mb=rows.reduce((s,r)=>s+r[b],0)/rows.length;let n=0,da=0,db=0;for(const r of rows){const x=r[a]-ma,y=r[b]-mb;n+=x*y;da+=x*x;db+=y*y;}return n/Math.sqrt(da*db);}
function getTargetRates(rows) { const n = rows.length, d = rows.reduce((s, r) => s + r[TARGET], 0); return {n, defaults:d, nonDefaults:n-d, rate:d/n}; }
function encode(rows, categories, levels=null) {
  const cats = levels ?? Object.fromEntries(categories.map(c => [c, [...new Set(rows.map(r => r[c]))].sort((a,b)=>a-b)]));
  const features = Object.keys(rows[0]).filter(c => c !== ID && c !== TARGET && !categories.includes(c));
  const names = [...features, ...categories.flatMap(c => cats[c].slice(1).map(v => `${c}_${v}`))];
  const X = rows.map(r => [...features.map(c => r[c]), ...categories.flatMap(c => cats[c].slice(1).map(v => r[c] === v ? 1 : 0))]);
  return {X, names};
}
function entropy(p, n) { const t=p+n; if (!t) return 0; let h=0; for(const c of [p,n]) if(c) { const x=c/t; h-=x*Math.log2(x); } return h; }
function impurity(pos, neg, criterion) { return criterion==='gini' ? 1-(pos/(pos+neg))**2-(neg/(pos+neg))**2 : entropy(pos, neg); }
function bestSplit(X, y, indices, criterion, minLeaf) {
  const basePos = indices.reduce((s,i)=>s+y[i],0), baseNeg=indices.length-basePos;
  const base=impurity(basePos,baseNeg,criterion); let best=null;
  for(let f=0;f<X[0].length;f++) {
    const vals=indices.map(i=>[X[i][f],y[i]]).sort((a,b)=>a[0]-b[0]);
    let lp=0, ln=0;
    for(let k=0;k<vals.length-1;k++) {
      if(vals[k][1])lp++;else ln++;
      if(k+1<minLeaf || vals.length-k-1<minLeaf || vals[k][0]===vals[k+1][0] || vals[k][1]===vals[k+1][1]) continue;
      const rp=basePos-lp,rn=baseNeg-ln;
      const gain=base-(k+1)/vals.length*impurity(lp,ln,criterion)-(vals.length-k-1)/vals.length*impurity(rp,rn,criterion);
      if(!best||gain>best.gain)best={feature:f,threshold:(vals[k][0]+vals[k+1][0])/2,gain};
    }
  }
  return best;
}
function fitTree(X,y,depth,criterion='gini',minLeaf=25) {
  function node(indices,level) {
    const pos=indices.reduce((s,i)=>s+y[i],0), neg=indices.length-pos, prob=pos/indices.length;
    if(level>=depth||pos===0||neg===0||indices.length<2*minLeaf) return {prob,leaf:true,n:indices.length};
    const s=bestSplit(X,y,indices,criterion,minLeaf);
    if(!s||s.gain<1e-8)return {prob,leaf:true,n:indices.length};
    const left=[],right=[];for(const i of indices)(X[i][s.feature]<=s.threshold?left:right).push(i);
    if(!left.length||!right.length)return {prob,leaf:true,n:indices.length};
    return {prob,leaf:false,n:indices.length,...s,left:node(left,level+1),right:node(right,level+1)};
  }
  return node(X.map((_,i)=>i),0);
}
function predictTree(tree,x) { let n=tree; while(!n.leaf)n=x[n.feature]<=n.threshold?n.left:n.right; return n.prob; }
function auc(y,s) { const order=y.map((v,i)=>[v,s[i]]).sort((a,b)=>a[1]-b[1]); let rank=1, rankSum=0, i=0; while(i<order.length){let j=i+1;while(j<order.length&&order[j][1]===order[i][1])j++;const avg=(rank+rank+j-i-1)/2; for(let k=i;k<j;k++)if(order[k][0])rankSum+=avg;rank+=j-i;i=j;}const p=y.reduce((a,b)=>a+b,0),n=y.length-p;return (rankSum-p*(p+1)/2)/(p*n); }
function metrics(y,probs) { const pred=probs.map(x=>x>=.5?1:0);let tp=0,fp=0,fn=0,tn=0;for(let i=0;i<y.length;i++){if(y[i]&&pred[i])tp++;else if(!y[i]&&pred[i])fp++;else if(y[i])fn++;else tn++;}const precision=tp/(tp+fp)||0,recall=tp/(tp+fn)||0;return {tp,fp,fn,tn,accuracy:(tp+tn)/y.length,precision,recall,f1:2*precision*recall/(precision+recall)||0,roc_auc:auc(y,probs)}; }
function standardize(A) { const d=A[0].length, mu=[], sd=[]; for(let j=0;j<d;j++){mu[j]=A.reduce((s,r)=>s+r[j],0)/A.length;sd[j]=Math.sqrt(A.reduce((s,r)=>s+(r[j]-mu[j])**2,0)/A.length)||1;} return {Z:A.map(r=>r.map((x,j)=>(x-mu[j])/sd[j])),mu,sd}; }
function logNormalDiag(x,mu,varr) { let v=0;for(let j=0;j<x.length;j++)v+=Math.log(2*Math.PI*varr[j])+(x[j]-mu[j])**2/varr[j];return -.5*v; }
function logsumexp(a) { const m=Math.max(...a);return m+Math.log(a.reduce((s,x)=>s+Math.exp(x-m),0)); }
function fitGmm(X,k,seed,maxIter=80) {
  const random=rng(seed), n=X.length,d=X[0].length, globalVar=Array.from({length:d},(_,j)=>X.reduce((s,r)=>s+r[j]**2,0)/n||.1);
  const means=Array.from({length:k},()=>X[Math.floor(random()*n)].slice()), vars=Array.from({length:k},()=>globalVar.map(v=>Math.max(v,.05))), weights=Array(k).fill(1/k);
  let resp=Array.from({length:n},()=>Array(k).fill(1/k)), ll=-Infinity, iter=0;
  for(;iter<maxIter;iter++) {
    let total=0;
    for(let i=0;i<n;i++){const ls=Array.from({length:k},(_,c)=>Math.log(weights[c]+1e-12)+logNormalDiag(X[i],means[c],vars[c]));const norm=logsumexp(ls);total+=norm;resp[i]=ls.map(z=>Math.exp(z-norm));}
    if(Math.abs(total-ll)<1e-5) {ll=total;break;} ll=total;
  for(let c=0;c<k;c++) {
      const nk=resp.reduce((s,r)=>s+r[c],0)+1e-8;weights[c]=nk/n;
      for(let j=0;j<d;j++){means[c][j]=resp.reduce((s,r,i)=>s+r[c]*X[i][j],0)/nk;vars[c][j]=Math.max(.08,resp.reduce((s,r,i)=>s+r[c]*(X[i][j]-means[c][j])**2,0)/nk);}
    }
  }
  const bic=-2*ll+(2*k*d+k-1)*Math.log(n);
  return {k,weights,means,vars,resp,ll,bic,iterations:iter+1};
}
function dot(a,b) {let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
class MLP {
  constructor(d,h,o,random) { this.W1=Array.from({length:d},()=>Array.from({length:h},()=>((random()-.5)*.08)));this.b1=Array(h).fill(0);this.W2=Array.from({length:h},()=>Array.from({length:o},()=>((random()-.5)*.08)));this.b2=Array(o).fill(0); }
  forward(x) {const z=this.b1.map((b,j)=>b+dot(x,this.W1.map(r=>r[j]))),h=z.map(v=>Math.max(0,v)),q=this.b2.map((b,j)=>b+dot(h,this.W2.map(r=>r[j])));return {h,z,q};}
  train(x,a,target,lr) {const {h,z,q}=this.forward(x),delta2=q.map((v,j)=>j===a?v-target:0),delta1=this.b1.map((_,i)=>z[i]>0?dot(this.W2[i],delta2):0);for(let i=0;i<this.W2.length;i++)for(let j=0;j<this.W2[i].length;j++)this.W2[i][j]-=lr*h[i]*delta2[j];for(let j=0;j<this.b2.length;j++)this.b2[j]-=lr*delta2[j];for(let i=0;i<this.W1.length;i++)for(let j=0;j<this.W1[i].length;j++)this.W1[i][j]-=lr*x[i]*delta1[j];for(let j=0;j<this.b1.length;j++)this.b1[j]-=lr*delta1[j];}
  copy(){const n=Object.create(MLP.prototype);for(const k of ['W1','b1','W2','b2'])n[k]=this[k].map?.(x=>Array.isArray(x)?x.slice():x)??this[k].slice();return n;}
}
function rlState(row, portfolio) {
  const limit=row.LIMIT_BAL||1,bills=[1,2,3,4,5,6].map(i=>row[`BILL_AMT${i}`]),pays=[1,2,3,4,5,6].map(i=>row[`PAY_${i===1?'0':i}`]),payment=[1,2,3,4,5,6].map(i=>row[`PAY_AMT${i}`]);
  return [Math.log1p(limit)/14,Math.max(...bills)/limit,Math.max(...pays)/9,pays.filter(x=>x>0).length/6,payment.reduce((a,b)=>a+b,0)/(bills.reduce((s,x)=>s+Math.abs(x),0)+1),payment.reduce((a,b)=>a+b,0)/6/limit,portfolio.approvalRate,portfolio.defaultRate];
}
function reward(y, action) { // action: 0 approve, 1 reject, 2 review
  if(action===0)return y? -10:3;
  if(action===1)return y? 2:-2;
  return y? -1.5:1;
}
function trainDqn(rows, episodes=1200, horizon=32, seed=SEED) {
  const random=rng(seed+55), net=new MLP(8,16,3,random);let target=net.copy(),buf=[],eps=1,episodeRewards=[],step=0;
  for(let ep=0;ep<episodes;ep++) {
    const order=Array.from({length:horizon},()=>rows[Math.floor(random()*rows.length)]),hist=[];let total=0,approved=0,defaults=0;
    for(let t=0;t<horizon;t++) {
      const r=order[t],s=rlState(r,{approvalRate:approved/Math.max(1,t),defaultRate:defaults/Math.max(1,approved)}),q=net.forward(s).q;
      const a=random()<eps?Math.floor(random()*3):q.indexOf(Math.max(...q));
      const rew=reward(r[TARGET],a);total+=rew;
      if(a===0){approved++;if(r[TARGET])defaults++;}
      const done=t===horizon-1, next=done?Array(8).fill(0):rlState(order[t+1],{approvalRate:approved/(t+1),defaultRate:defaults/Math.max(1,approved)});
      buf.push({s,a,rew,next,done});if(buf.length>1024)buf.shift();
      if(buf.length>=64) {
        for(let b=0;b<16;b++){const e=buf[Math.floor(random()*buf.length)],mx=e.done?0:Math.max(...target.forward(e.next).q);net.train(e.s,e.a,e.rew+.9*mx,.0015);}
      }
      step++;
    }
    eps=Math.max(.05,eps*.995);episodeRewards.push(total);
    if((ep+1)%25===0)target=net.copy();
  }
  const recent=episodeRewards.slice(-50).reduce((a,b)=>a+b,0)/50;
  return {net,episodeRewards,recent,epsilon:eps,horizon,episodes};
}
function windowStats(xs,w) {const out=[];for(let i=0;i<xs.length;i+=w){const a=xs.slice(i,i+w);out.push({episode:i+1,mean:a.reduce((s,x)=>s+x,0)/a.length});}return out;}
function evaluatePolicy(net, rows, seed, randomPolicy=false) {
  const random=rng(seed),shuffled=rows.slice();
  for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];}
  const actions=[0,0,0],defaults=[0,0,0];let total=0;
  for(let start=0;start<shuffled.length;start+=32){let approved=0,defaulted=0;const block=shuffled.slice(start,start+32);
    for(let t=0;t<block.length;t++){const r=block[t],s=rlState(r,{approvalRate:approved/Math.max(1,t),defaultRate:defaulted/Math.max(1,approved)}),q=net.forward(s).q,a=randomPolicy?Math.floor(random()*3):q.indexOf(Math.max(...q));actions[a]++;defaults[a]+=r[TARGET];total+=reward(r[TARGET],a);if(a===0){approved++;if(r[TARGET])defaulted++;}}
  }
  return {actions,defaultRateByAction:actions.map((n,i)=>n?defaults[i]/n:null),meanRewardPerRequest:total/shuffled.length,totalReward:total};
}
function main() {
  const raw=parseCsv(fs.readFileSync(RAW,'utf8'));
  if(raw.length<5000)throw new Error(`Expected at least 5000 rows, found ${raw.length}`);
  const sample=sampleStratified(raw,5000,SEED);
  writeCsv(SAMPLE,Object.keys(sample[0]),sample);
  const split=stratifiedSplit(sample,.2,SEED+1),encTrain=encode(split.train,CATS),encTest=encode(split.test,CATS,encTrain.cats),yTrain=split.train.map(r=>r[TARGET]),yTest=split.test.map(r=>r[TARGET]);
  const treeGrid=[];
  for(const criterion of ['gini','entropy'])for(const depth of [2,3,4,5,6]){const tree=fitTree(encTrain.X,yTrain,depth,criterion,25);treeGrid.push({criterion,depth,metrics:metrics(yTest,encTest.X.map(x=>predictTree(tree,x))),leaves:(function count(n){return n.leaf?1:count(n.left)+count(n.right)})(tree)});}
  const best=treeGrid.slice().sort((a,b)=>b.metrics.f1-a.metrics.f1||b.metrics.roc_auc-a.metrics.roc_auc)[0];
  const tree=fitTree(encTrain.X,yTrain,best.depth,best.criterion,25);
  function featureUse(n,out){if(n.leaf)return;out[n.feature]=(out[n.feature]||0)+1;featureUse(n.left,out);featureUse(n.right,out);}const used={};featureUse(tree,used);
  const usedFeatures=Object.entries(used).map(([i,v])=>({feature:encTrain.names[+i],splits:v})).sort((a,b)=>b.splits-a.splits).slice(0,12);
  const selected=['log_LIMIT_BAL','log_mean_abs_bill','log_mean_payment','mean_payment_delay','months_delayed','bill_volatility','credit_utilization','payment_to_bill'];
  const rawG=sample.map(r=>{const bills=[1,2,3,4,5,6].map(i=>r[`BILL_AMT${i}`]),pays=[1,2,3,4,5,6].map(i=>r[`PAY_${i===1?'0':i}`]),amts=[1,2,3,4,5,6].map(i=>r[`PAY_AMT${i}`]);const billAbs=bills.map(Math.abs),meanBill=billAbs.reduce((a,b)=>a+b,0)/6,meanAmt=amts.reduce((a,b)=>a+b,0)/6;return [Math.log1p(r.LIMIT_BAL),Math.log1p(meanBill),Math.log1p(meanAmt),pays.reduce((a,b)=>a+b,0)/6,pays.filter(x=>x>0).length,Math.sqrt(bills.reduce((s,x)=>s+(bills.reduce((a,b)=>a+b,0)/6-x)**2,0)/6),meanBill/(r.LIMIT_BAL||1),amts.reduce((a,b)=>a+b,0)/(billAbs.reduce((a,b)=>a+b,0)+1)];});
  const std=standardize(rawG),gmmRows=std.Z;const gmm=[];for(const k of [2,3,4,5,6])gmm.push(fitGmm(gmmRows,k,SEED+k));const chosen=gmm.slice().sort((a,b)=>a.bic-b.bic)[0];
  const memberships=chosen.resp.map(r=>r.indexOf(Math.max(...r))),clusterProfiles=Array.from({length:chosen.k},(_,c)=>{const ix=memberships.map((x,i)=>x===c?i:-1).filter(i=>i>=0),rs=ix.map(i=>sample[i]);return {cluster:c,size:rs.length,share:rs.length/sample.length,defaultRate:rs.reduce((s,r)=>s+r[TARGET],0)/rs.length,meanLimit:rs.reduce((s,r)=>s+r.LIMIT_BAL,0)/rs.length,meanAge:rs.reduce((s,r)=>s+r.AGE,0)/rs.length,meanPay0:rs.reduce((s,r)=>s+r.PAY_0,0)/rs.length,meanMembershipProbability:ix.reduce((s,i)=>s+chosen.resp[i][c],0)/Math.max(1,ix.length)};});
  const probSummary={meanMax:chosen.resp.reduce((s,r)=>s+Math.max(...r),0)/sample.length,hardCount:chosen.resp.filter(r=>Math.max(...r)<.6).length,softCount:chosen.resp.filter(r=>Math.max(...r)<.75).length};
  const rl=trainDqn(split.train);const rlCurve=windowStats(rl.episodeRewards,50);
  const rlTest=evaluatePolicy(rl.net,split.test,SEED+72),rlRandom=evaluatePolicy(rl.net,split.test,SEED+73,true);
  const numCols=Object.keys(sample[0]).filter(c=>![ID,TARGET,...CATS].includes(c));
  const stats=describe(sample,['LIMIT_BAL','AGE','BILL_AMT1','PAY_AMT1','PAY_0','PAY_2']);
  const categoricalSummary=Object.fromEntries(CATS.map(c=>[c,[...new Set(sample.map(r=>r[c]))].sort((a,b)=>a-b).map(v=>{const g=sample.filter(r=>r[c]===v);return {value:v,count:g.length,defaultRate:g.reduce((s,r)=>s+r[TARGET],0)/g.length};})]));
  const correlationVars=['LIMIT_BAL','AGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6','BILL_AMT1','PAY_AMT1',TARGET];
  const targetCorrelations=correlationVars.filter(c=>c!==TARGET).map(c=>({feature:c,correlation:pearson(sample,c,TARGET)})).sort((a,b)=>Math.abs(b.correlation)-Math.abs(a.correlation));
  const data={seed:SEED,sourceRows:raw.length,sampleRows:sample.length,columns:Object.keys(sample[0]).length,categorical:CATS,numericPredictors:numCols.length,sourceDefault:getTargetRates(raw),sampleDefault:getTargetRates(sample),split:{train:split.train.length,test:split.test.length,trainDefault:getTargetRates(split.train),testDefault:getTargetRates(split.test)},quality:{missingValues:raw.reduce((s,r)=>s+Object.values(r).filter(Number.isNaN).length,0),duplicateRows:raw.length-new Set(raw.map(r=>Object.values(r).join('|'))).size,duplicateIDs:raw.length-new Set(raw.map(r=>r[ID])).size,uniqueIDs:new Set(raw.map(r=>r[ID])).size,invalidTargetValues:raw.some(r=>![0,1].includes(r[TARGET]))},descriptive:stats,categoricalSummary,targetCorrelations,treeGrid,bestTree:best,treeLeaves:(function count(n){return n.leaf?1:count(n.left)+count(n.right)})(tree),topTreeFeatures:usedFeatures,gmm:gmm.map(({k,bic,ll,iterations,weights})=>({k,bic,ll,iterations,weights})),chosenGmm:{k:chosen.k,bic:chosen.bic,iterations:chosen.iterations,clusterProfiles,probSummary,features:selected},dqn:{episodes:rl.episodes,horizon:rl.horizon,epsilonEnd:rl.epsilon,rewardCurve:rlCurve,policy:rlTest,randomPolicy:rlRandom,rewardDefinition:{approve:{default:-10,nonDefault:3},reject:{default:2,nonDefault:-2},review:{default:-1.5,nonDefault:1}}}};
  fs.mkdirSync(path.join(ROOT,'results'),{recursive:true});fs.writeFileSync(path.join(ROOT,'results','analysis_results.json'),JSON.stringify(data,null,2));
  console.log(JSON.stringify(data,null,2));
}
if (import.meta.url === pathToFileURL(process.argv[1] || '').href) main();
