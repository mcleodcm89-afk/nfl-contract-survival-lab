const fs=require('fs'),E=require('./site/engine.js');
const model=JSON.parse(fs.readFileSync('site/model.json')),C=JSON.parse(fs.readFileSync('site/contracts.json'));
const byId=new Map(C.map(c=>[c.id,c]));
let maxL=0,maxG=0,n=0;
for(const line of fs.readFileSync('parity_python.csv','utf8').trim().split('\n').slice(1)){
  const [cid,k,hl,hg]=line.split(',').map(Number),c=byId.get(cid);if(!c)continue;   // the published contracts.json holds only the example contracts
  maxL=Math.max(maxL,Math.abs(E.hazardLogit(model,c,k)-hl));maxG=Math.max(maxG,Math.abs(E.hazardGbm(model,c,k)-hg));n++;
}
console.log('contract-years compared:',n,'| max abs diff logit:',maxL.toExponential(2),'| gbm:',maxG.toExponential(2));
const p=E.predict(model,C[0]);console.log(C[0].name,p.years.map(y=>[y.k,y.sLogit.toFixed(3),y.lo.toFixed(3),y.hi.toFixed(3),y.sGbm.toFixed(3),y.sBase.toFixed(3)]),p.total,Math.round(p.evLogit),Math.round(p.evLo),Math.round(p.evHi));
