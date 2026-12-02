import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const R=JSON.parse(fs.readFileSync(path.join(ROOT,'results','analysis_results.json'),'utf8'));
const W=960,H=540,slides=[];
const C={navy:[.11,.19,.31],blue:[.22,.47,.66],teal:[.27,.55,.49],gold:[.82,.62,.23],coral:[.82,.36,.25],paper:[.97,.98,.99],ink:[.13,.17,.22],muted:[.38,.43,.48],white:[1,1,1],line:[.85,.88,.9],pale:[.91,.95,.97]};
const fmt=(x,d=3)=>(+x).toFixed(d);
const pct=x=>(100*Number(x)).toFixed(1)+'%';
function cp1252Code(cp){if(cp<=0x7f||cp>=0xa0&&cp<=0xff)return cp;const m={0x20ac:0x80,0x201a:0x82,0x192:0x83,0x201e:0x84,0x2026:0x85,0x2020:0x86,0x2021:0x87,0x02c6:0x88,0x2030:0x89,0x0160:0x8a,0x2039:0x8b,0x0152:0x8c,0x017d:0x8e,0x2018:0x91,0x2019:0x92,0x201c:0x93,0x201d:0x94,0x2022:0x95,0x2013:0x96,0x2014:0x97,0x02dc:0x98,0x2122:0x99,0x0161:0x9a,0x203a:0x9b,0x0153:0x9c,0x017e:0x9e,0x0178:0x9f};return m[cp]??63;}
const pdfStr=s=>[...String(s)].map(c=>{const cp=cp1252Code(c.codePointAt(0));if(cp===40||cp===41||cp===92)return '\\'+String.fromCharCode(cp);if(cp<32||cp>126)return '\\'+cp.toString(8).padStart(3,'0');return String.fromCharCode(cp);}).join('');
const f=(n)=>Number(n).toFixed(3).replace(/0+$/,'').replace(/\.$/,'');
function newSlide(title,section='RESULTADOS') {const ops=[]; slides.push({title,section,ops});const s=slides.at(-1);s.ops.push(`${f(C.paper[0])} ${f(C.paper[1])} ${f(C.paper[2])} rg 0 0 ${W} ${H} re f`);s.ops.push(`${f(C.navy[0])} ${f(C.navy[1])} ${f(C.navy[2])} rg 0 ${H-9} ${W} 9 re f`);text(s,48,26,12,section,'FB',C.teal);text(s,48,52,28,title,'FB',C.navy);s.ops.push(`${f(C.line[0])} ${f(C.line[1])} ${f(C.line[2])} RG 48 ${H-93} ${W-96} 0 re S`);return s;}
function text(s,x,top,size,value,font='F1',color=C.ink){const y=H-top-size;s.ops.push(`${f(color[0])} ${f(color[1])} ${f(color[2])} rg BT /${font} ${size} Tf 1 0 0 1 ${f(x)} ${f(y)} Tm (${pdfStr(value)}) Tj ET`);}
function lines(s,x,top,size,values,font='F1',color=C.ink,leading=size*1.35){values.forEach((v,i)=>text(s,x,top+i*leading,size,v,font,color));}
function wrap(s,x,top,size,value,maxChars=82,color=C.ink,leading=size*1.35){const words=String(value).split(/\s+/),out=[];let line='';for(const word of words){if(line&&`${line} ${word}`.length>maxChars){out.push(line);line=word;}else line+=(line?' ':'')+word;}if(line)out.push(line);lines(s,x,top,size,out,'F1',color,leading);return out.length*leading;}
function rect(s,x,top,w,h,color){s.ops.push(`${f(color[0])} ${f(color[1])} ${f(color[2])} rg ${x} ${H-top-h} ${w} ${h} re f`);}
function stroke(s,x1,t1,x2,t2,color=C.line,width=1){s.ops.push(`${f(color[0])} ${f(color[1])} ${f(color[2])} RG ${width} w ${x1} ${H-t1} m ${x2} ${H-t2} l S`);}
function circle(s,cx,top,r,color){s.ops.push(`${f(color[0])} ${f(color[1])} ${f(color[2])} rg ${f(cx-r)} ${f(H-top-r)} ${f(2*r)} ${f(2*r)} re f`);}
function footer(s,n,source=''){if(source)text(s,48,512,9,source,'F1',C.muted);text(s,906,512,10,String(n),'FB',C.muted);}
function labelValue(s,x,y,label,value,color=C.blue){text(s,x,y,12,label,'FB',C.muted);text(s,x,y+22,32,value,'FB',color);}

// Cover: a small credit-network motif uses vectors, not documentary imagery.
{
 const s={title:'Evaluación de riesgo crediticio',section:'',ops:[]};slides.push(s);rect(s,0,0,W,H,C.navy);rect(s,640,0,320,H,[.14,.25,.39]);
 const nodes=[[712,122],[824,95],[893,161],[762,224],[865,282],[718,345],[836,404],[913,365],[773,468]];
 const edges=[[0,1],[0,3],[1,2],[1,3],[2,4],[3,4],[3,5],[4,6],[4,7],[5,6],[6,7],[6,8]];for(const [a,b] of edges)stroke(s,nodes[a][0],nodes[a][1],nodes[b][0],nodes[b][1],[.38,.59,.69],2);nodes.forEach((p,i)=>circle(s,p[0],p[1],i%3===0?12:8,i%3===0?C.gold:C.teal));
 text(s,54,68,14,'UNIVERSIDAD DEL VALLE  /  LI22','FB',[.62,.79,.85]);
 text(s,54,156,40,'Evaluación de riesgo','FB',C.white);text(s,54,207,40,'crediticio','FB',C.white);
 text(s,54,281,20,'Árbol de decisión, GMM y DQN','F1',[.86,.9,.93]);
 stroke(s,54,336,518,336,[.43,.58,.68],1.5);
 text(s,54,367,16,'Rafaela Marta','FB',C.white);text(s,54,402,13,'Muestra analizada: 5.000 solicitudes','F1',[.78,.84,.88]);text(s,54,431,13,'6 de diciembre de 2026','F1',[.78,.84,.88]);
 text(s,54,503,10,'Experimento académico. No usar para decisiones reales de crédito.','F1',[.68,.76,.82]);
}

// Dataset selection and scale.
{
 const s=newSlide('5.000 registros conservan la tasa original','DATOS');
 text(s,48,112,15,'Muestra estratificada de Default of Credit Card Clients, semilla 20261206.','F1',C.muted);
 labelValue(s,55,162,'FILAS EN LA MUESTRA','5.000');labelValue(s,290,162,'COLUMNAS','25');labelValue(s,510,162,'PREDICTORES','23');labelValue(s,730,162,'INCUMPLIMIENTO','22,12%',C.coral);
 rect(s,55,280,395,151,C.white);text(s,77,296,16,'Composición de predictores','FB',C.navy);rect(s,80,340,225,25,C.blue);text(s,91,343,13,'20 numéricos','FB',C.white);rect(s,80,378,90,25,C.teal);text(s,91,381,13,'3 categóricos','FB',C.white);text(s,80,415,11,'ID se conserva para rastreo y se excluye del modelo.','F1',C.muted);
 rect(s,483,280,422,151,C.white);text(s,506,296,16,'Calidad observada','FB',C.navy);text(s,507,337,14,'Nulos','FB',C.muted);text(s,720,337,17,String(R.quality.missingValues),'FB',C.teal);text(s,507,372,14,'IDs repetidos','FB',C.muted);text(s,720,372,17,String(R.quality.duplicateIDs),'FB',C.teal);text(s,507,407,14,'Prevalencia original / muestra','FB',C.muted);text(s,720,407,17,'22,12% / 22,12%','FB',C.blue);
 footer(s,2,'Fuente: Kaggle uciml y ficha UCI, ID 350.');
}

// Exploratory results.
{
 const s=newSlide('Los atrasos recientes se asocian más con el incumplimiento','EDA');
 const x0=86,y0=414,barW=112,scale=250/3894;const vals=[R.sampleDefault.nonDefaults,R.sampleDefault.defaults];vals.forEach((v,i)=>{const h=v*scale,x=x0+i*170;rect(s,x,y0-h,barW,h,i?C.coral:C.blue);text(s,x+8,y0-h-23,17,v.toLocaleString('es-BO'),'FB',C.navy);text(s,x-4,y0+10,12,i?'Incumple':'Sin incumplimiento','FB',C.muted);});
 text(s,492,142,15,'Correlación con la etiqueta','FB',C.navy);const corr=R.targetCorrelations.slice(0,5),base=492;corr.forEach((v,i)=>{const y=190+i*49;text(s,base,y,13,v.feature,'FB',C.ink);rect(s,base+100,y+1,250*Math.abs(v.correlation),16,i===0?C.coral:C.blue);text(s,base+365,y,12,fmt(v.correlation,3),'F1',C.muted);});
 text(s,492,456,12,'PAY_0 r = '+fmt(R.targetCorrelations[0].correlation,3)+'; PAY_2 r = '+fmt(R.targetCorrelations[1].correlation,3),'F1',C.muted);
 footer(s,3,'Muestra: 5.000. Correlación lineal descriptiva, no causal.');
}

// Supervised model.
{
 const s=newSlide('El árbol detecta riesgo, pero omite muchos casos','SUPERVISADO');
 const m=R.bestTree.metrics;
 labelValue(s,58,128,'MODELO','Entropía, prof. 3',C.blue);labelValue(s,58,220,'F1','0,452',C.teal);labelValue(s,282,220,'ROC-AUC','0,724',C.blue);labelValue(s,506,220,'RECALL','0,348',C.coral);labelValue(s,730,220,'ACCURACY','0,813',C.navy);
 rect(s,60,344,375,118,C.white);text(s,80,356,16,'Matriz de confusión','FB',C.navy);text(s,82,395,13,'Verdaderos positivos: '+m.tp,'F1');text(s,82,421,13,'Falsos negativos: '+m.fn,'FB',C.coral);text(s,250,395,13,'Verdaderos negativos: '+m.tn,'F1');text(s,250,421,13,'Falsos positivos: '+m.fp,'F1');
 const depths=R.treeGrid.filter(x=>x.criterion==='gini');const start=530,top=391,w=70;depths.forEach((x,i)=>{const h=x.metrics.f1*180;rect(s,start+i*78,top-h,w,h,C.blue);text(s,start+i*78+10,top-h-20,11,fmt(x.metrics.f1,2),'FB',C.navy);text(s,start+i*78+20,top+8,11,String(x.depth),'F1',C.muted);});text(s,530,351,13,'F1 según profundidad (Gini)','FB',C.navy);
 footer(s,4,'Prueba: 1.000 solicitudes. Umbral de clase 0,5.');
}

// Unsupervised model.
{
 const s=newSlide('Seis componentes dan el menor BIC entre los probados','NO SUPERVISADO');
 const xs=[100,210,320,430,540],ys=R.gmm.map(g=>g.bic),min=Math.min(...ys),max=Math.max(...ys),pts=ys.map((v,i)=>[xs[i],324-(v-min)/(max-min||1)*140]);
 stroke(s,80,326,606,326,C.muted,1);pts.forEach((p,i)=>{if(i)stroke(s,pts[i-1][0],pts[i-1][1],p[0],p[1],C.teal,4);circle(s,p[0],p[1],6,C.teal);text(s,p[0]-27,p[1]-21,10,Math.round(R.gmm[i].bic).toLocaleString('es-BO'),'F1',C.muted);text(s,p[0]-18,337,12,'K='+R.gmm[i].k,'FB',C.muted);});
 text(s,75,150,14,'BIC','FB',C.muted);text(s,75,374,12,'Menor es mejor. Sigue bajando al límite K=6.','F1',C.muted);
 const hi=R.chosenGmm.clusterProfiles.reduce((a,b)=>a.defaultRate>b.defaultRate?a:b),lo=R.chosenGmm.clusterProfiles.reduce((a,b)=>a.defaultRate<b.defaultRate?a:b);
 rect(s,650,145,258,284,C.white);text(s,674,164,16,'Perfiles observados','FB',C.navy);text(s,674,218,13,'Mayor tasa','FB',C.muted);text(s,674,243,22,pct(hi.defaultRate),'FB',C.coral);text(s,674,269,12,'N='+hi.size+'; límite medio NT$ '+Math.round(hi.meanLimit).toLocaleString('es-BO'),'F1',C.muted);stroke(s,674,303,884,303,C.line,1);text(s,674,324,13,'Menor tasa','FB',C.muted);text(s,674,350,22,pct(lo.defaultRate),'FB',C.teal);text(s,674,377,12,'N='+lo.size+'; límite medio NT$ '+Math.round(lo.meanLimit).toLocaleString('es-BO'),'F1',C.muted);
 footer(s,5,'Etiqueta excluida del ajuste GMM. Se usa después para perfilar.');
}

// Reinforcement model.
{
 const s=newSlide('La política DQN mejora la recompensa en prueba','REFUERZO');
 const curve=R.dqn.rewardCurve,lo=Math.min(...curve.map(a=>a.mean)),hi=Math.max(...curve.map(a=>a.mean)),pts=curve.map((a,i)=>[84+i*(500/(curve.length-1)),322-(a.mean-lo)/(hi-lo||1)*145]);
 stroke(s,75,324,605,324,C.muted,1);pts.forEach((p,i)=>{if(i)stroke(s,pts[i-1][0],pts[i-1][1],p[0],p[1],C.blue,2.5);});
 text(s,76,144,14,'Retorno medio por bloques de 50 episodios','FB',C.navy);text(s,76,356,12,fmt(curve[0].mean,1)+' al inicio','F1',C.muted);text(s,386,156,12,fmt(curve.at(-1).mean,1)+' en el último bloque','FB',C.blue);
 rect(s,640,138,270,305,C.white);text(s,665,156,16,'Agente y entorno','FB',C.navy);text(s,665,198,13,'1.200 episodios, 32 casos cada uno','F1');text(s,665,225,13,'Red 8-16-3, gamma 0,9','F1');text(s,665,252,13,'Acciones: aprobar, rechazar, revisar','F1');stroke(s,665,282,884,282,C.line,1);
 const counts=R.dqn.policy.actions;text(s,665,302,13,'Política en 1.000 casos de prueba','FB',C.navy);text(s,665,330,12,'Aprobar '+counts[0]+'  ('+pct(R.dqn.policy.defaultRateByAction[0])+' mora)','F1',C.ink);text(s,665,355,12,'Rechazar '+counts[1]+'  ('+pct(R.dqn.policy.defaultRateByAction[1])+' mora)','F1',C.ink);text(s,665,380,12,'Revisar '+counts[2]+'  ('+pct(R.dqn.policy.defaultRateByAction[2])+' mora)','F1',C.ink);text(s,665,412,13,'Recompensa/solicitud: '+fmt(R.dqn.policy.meanRewardPerRequest,3),'FB',C.teal);
 footer(s,6,'Recompensas sintéticas; no representan dólares ni utilidad observada.');
}

// Comparison and limitations.
{
 const s=newSlide('Cada método responde una pregunta distinta','COMPARACIÓN');
 const cards=[
  {x:50,color:C.blue,title:'Árbol',q:'¿Quién puede incumplir?',v:'F1 0,452  /  AUC 0,724',note:'Recall bajo: 144 incumplimientos omitidos en prueba.'},
  {x:354,color:C.teal,title:'GMM',q:'¿Qué perfiles aparecen?',v:'K=6, menor BIC probado',note:'BIC baja en K=6; ampliar búsqueda antes de fijar K.'},
  {x:658,color:C.gold,title:'DQN',q:'¿Qué acción premia el simulador?',v:'0,953 vs -0,073 aleatorio',note:'Acción guiada por una recompensa inventada.'},
 ];
 for(const c of cards){rect(s,c.x,145,252,270,C.white);rect(s,c.x,145,252,8,c.color);text(s,c.x+20,173,20,c.title,'FB',C.navy);wrap(s,c.x+20,216,14,c.q,27,C.muted);text(s,c.x+20,267,17,c.v,'FB',c.color);wrap(s,c.x+20,313,13,c.note,29,C.ink,18);}
 text(s,52,453,14,'Limitación común: Taiwán, 2005. No hay ingreso, deuda total ni capacidad de pago directa.','FB',C.coral);
 footer(s,7,'No comparar como un único ranking: clasificación, segmentación y política tienen objetivos distintos.');
}

// Close and citations.
{
 const s=newSlide('Conclusiones y referencias','CIERRE');
 const left=[
  'El historial PAY_0 y PAY_2 muestra la asociación lineal más alta con incumplimiento.',
  'El árbol necesita un umbral ajustado al costo de errores; no usarlo como aprobador automático.',
  'GMM describe grupos, no clases verdaderas. K=6 queda abierto a validación adicional.',
  'El DQN responde al diseño de recompensa. Una política simulada no equivale a una recomendación real.',
  'Antes de entregar, confirmar la reserva del dataset con el docente.'
 ];let y=134;for(const v of left){circle(s,61,y+8,4,C.gold);const h=wrap(s,78,y,14,v,66,C.ink,19);y+=Math.max(45,h+10);}
 stroke(s,535,128,535,464,C.line,1.3);text(s,568,137,14,'Referencias APA','FB',C.navy);
 const refs=[
  'Breiman et al. (1984). Classification and regression trees. Chapman & Hall/CRC.',
  'Bishop (2006). Pattern recognition and machine learning. Springer.',
  'Sutton & Barto (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.',
  'Yeh (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473-2480.',
  'Kaggle uciml / UCI Machine Learning Repository, Default of Credit Card Clients, ID 350.'
 ];y=177;for(const v of refs){const h=wrap(s,568,y,11,v,54,C.ink,15);y+=h+13;}
 text(s,568,449,9,'CC BY 4.0. Atribuir la ficha UCI y la fuente Kaggle.','F1',C.muted);footer(s,8,'Rafaela Marta  /  Universidad del Valle  /  LI22');
}

// Assemble a compact vector-only PDF. Each page is a 16:9 slide.
const objects=[];
const addObj=(bytes)=>{objects.push(Buffer.isBuffer(bytes)?bytes:Buffer.from(bytes,'binary'));return objects.length;};
const rootId=addObj('');const pagesId=addObj('');
const fontRegular=addObj('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>');
const fontBold=addObj('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>');
const pageIds=[];
for(const [index,slide] of slides.entries()){
 const content=Buffer.from(slide.ops.join('\n')+'\n','ascii');
 const contentId=addObj(Buffer.concat([Buffer.from(`<< /Length ${content.length} >>\nstream\n`,'ascii'),content,Buffer.from('endstream','ascii')]));
 const pageId=addObj(`<< /Type /Page /Parent ${pagesId} 0 R /MediaBox [0 0 ${W} ${H}] /Resources << /Font << /F1 ${fontRegular} 0 R /FB ${fontBold} 0 R >> >> /Contents ${contentId} 0 R >>`);pageIds.push(pageId);
}
objects[rootId-1]=Buffer.from(`<< /Type /Catalog /Pages ${pagesId} 0 R >>`,'ascii');
objects[pagesId-1]=Buffer.from(`<< /Type /Pages /Kids [${pageIds.map(x=>`${x} 0 R`).join(' ')}] /Count ${pageIds.length} >>`,'ascii');
let pdf='%PDF-1.4\n%PDF slide deck\n';const offsets=[0];for(let i=0;i<objects.length;i++){offsets.push(Buffer.byteLength(pdf,'binary'));pdf+=`${i+1} 0 obj\n`;pdf+=objects[i].toString('binary');pdf+='\nendobj\n';}
const xref=Buffer.byteLength(pdf,'binary');pdf+=`xref\n0 ${objects.length+1}\n0000000000 65535 f \n`;for(let i=1;i<offsets.length;i++)pdf+=`${String(offsets[i]).padStart(10,'0')} 00000 n \n`;pdf+=`trailer\n<< /Size ${objects.length+1} /Root ${rootId} 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
const file=path.join(ROOT,'docs','presentacion.pdf');fs.mkdirSync(path.dirname(file),{recursive:true});fs.writeFileSync(file,Buffer.from(pdf,'binary'));console.log(`Created ${file} (${slides.length} slides, ${fs.statSync(file).size} bytes)`);
