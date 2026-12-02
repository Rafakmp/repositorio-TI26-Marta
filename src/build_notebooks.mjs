import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const md = (source) => ({cell_type:'markdown',metadata:{},source:source.split('\n').map((x,i,a)=>x+(i<a.length-1?'\n':''))});
const code = (source) => ({cell_type:'code',execution_count:null,metadata:{},outputs:[],source:source.split('\n').map((x,i,a)=>x+(i<a.length-1?'\n':''))});
function save(file,cells){
  const doc={cells,metadata:{kernelspec:{display_name:'Python 3',language:'python',name:'python3'},language_info:{name:'python',version:'3.11'}},nbformat:4,nbformat_minor:5};
  fs.writeFileSync(path.join(ROOT,'notebooks',file),JSON.stringify(doc,null,1),'utf8');
}

save('01_EDA.ipynb',[
  md('# 01 · Análisis exploratorio\n\nObjetivo: caracterizar las 5.000 solicitudes seleccionadas, revisar calidad y distribución de riesgo. La etiqueta no se utiliza para agrupar; se usa únicamente en el análisis descriptivo.'),
  code(`from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path('..')
DATA = ROOT / 'data' / 'processed' / 'credit_default_5000.csv'
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
df = pd.read_csv(DATA)
TARGET = 'default.payment.next.month'
print('Dimensiones:', df.shape)
display(df.head())`),
  code(`# Inventario de calidad y tipos
audit = pd.DataFrame({
    'tipo': df.dtypes.astype(str),
    'nulos': df.isna().sum(),
    'valores_unicos': df.nunique(),
})
display(audit)
print('Filas duplicadas:', df.duplicated().sum())
print('IDs duplicados:', df['ID'].duplicated().sum())
print('Valores del objetivo:', df[TARGET].value_counts().sort_index().to_dict())
display(df.describe().T.round(2))`),
  code(`# Distribución de incumplimiento
counts = df[TARGET].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=['Sin incumplimiento (0)', 'Incumplimiento (1)'], y=counts.values, ax=ax, color='#3976a8')
ax.set(title='Incumplimiento en la muestra estratificada', ylabel='Solicitudes', xlabel=''); ax.bar_label(ax.containers[0])
fig.tight_layout(); fig.savefig(FIG/'eda_target.png', dpi=160); plt.show()`),
  code(`# Variables financieras e historial de pago
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
sns.histplot(df['LIMIT_BAL'], bins=30, ax=axes[0,0], color='#3976a8'); axes[0,0].set_title('Límite de crédito')
sns.histplot(df['AGE'], bins=25, ax=axes[0,1], color='#539879'); axes[0,1].set_title('Edad')
sns.countplot(data=df, x='PAY_0', hue=TARGET, ax=axes[1,0]); axes[1,0].set_title('Estado de pago más reciente')
sns.boxplot(data=df, x=TARGET, y='BILL_AMT1', showfliers=False, ax=axes[1,1]); axes[1,1].set_title('Factura de septiembre por resultado')
fig.tight_layout(); fig.savefig(FIG/'eda_distributions.png', dpi=160); plt.show()`),
  code(`# Variables demográficas categóricas y correlaciones numéricas
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, col in zip(axes, ['SEX','EDUCATION','MARRIAGE']):
    sns.countplot(data=df, x=col, hue=TARGET, ax=ax); ax.set_title(col)
fig.tight_layout(); fig.savefig(FIG/'eda_categoricals.png', dpi=160); plt.show()

numeric = [c for c in df.select_dtypes(include='number').columns if c != 'ID']
corr = df[numeric].corr()
plt.figure(figsize=(12, 10)); sns.heatmap(corr, cmap='vlag', center=0, linewidths=.1)
plt.title('Correlaciones de Pearson'); plt.tight_layout(); plt.savefig(FIG/'eda_correlations.png', dpi=160); plt.show()
display(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(10).to_frame('correlacion_con_incumplimiento'))`),
]);

save('02_preprocessing.ipynb',[
  md('# 02 · Preprocesamiento\n\nSe conservan las 5.000 filas estratificadas. Se revisan nulos, duplicados y códigos; se excluye ID por ser identificador. Los predictores numéricos se estandarizan y las tres variables categóricas se codifican one-hot.'),
  code(`from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path('..'); DATA = ROOT/'data'/'processed'/'credit_default_5000.csv'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
df = pd.read_csv(DATA); target='default.payment.next.month'; cats=['SEX','EDUCATION','MARRIAGE'];
num=[c for c in df.columns if c not in cats+[target,'ID']]
audit={'rows':len(df),'columns':len(df.columns),'missing_cells':int(df.isna().sum().sum()),'duplicate_rows':int(df.duplicated().sum()),'duplicate_ids':int(df.ID.duplicated().sum()),'categorical_predictors':cats,'numeric_predictors':len(num),'target_rate':float(df[target].mean())}
print(json.dumps(audit,indent=2))
assert len(df)>=5000 and len(df.columns)>=13 and len(cats)>=3 and len(num)>=10`),
  code(`# División estratificada y ajuste solo en train para evitar fuga de información
train, test = train_test_split(df, test_size=.20, stratify=df[target], random_state=20261206)
transformer = ColumnTransformer([
    ('numeric', StandardScaler(), num),
    ('categorical', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), cats)
], remainder='drop', verbose_feature_names_out=False)
X_train = transformer.fit_transform(train[num+cats]); X_test = transformer.transform(test[num+cats])
y_train = train[target].to_numpy(); y_test = test[target].to_numpy()
feature_names = transformer.get_feature_names_out()
np.savez_compressed(OUT/'preprocessed_data.npz', X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, feature_names=feature_names)
with open(OUT/'preprocessing_audit.json','w',encoding='utf-8') as f: json.dump({**audit,'train_rows':len(train),'test_rows':len(test),'encoded_features':len(feature_names)},f,indent=2)
print('Train:',X_train.shape,'Test:',X_test.shape,'Predictores codificados:',len(feature_names))`),
  md('### Decisiones\n\n- Las categorías `SEX`, `EDUCATION` y `MARRIAGE` se tratan como nominales pese a sus códigos enteros.\n- Las variables `PAY_*` representan orden de retraso; se conservan como medidas ordinales.\n- Los árboles no necesitan escalado, pero el pipeline escalado facilita comparar entradas y es requisito útil para GMM.\n- El identificador `ID` no entra en ningún modelo. No se imputan nulos si la auditoría confirma que no existen.'),
]);

save('03_supervised_model.ipynb',[
  md('# 03 · Árbol de decisión para riesgo\n\nObjetivo: clasificar el incumplimiento del mes siguiente. Se comparan profundidades 2–6 y criterios Gini/entropía. Métrica de selección: F1; se reporta además matriz de confusión y ROC-AUC por el desbalance de clases.'),
  code(`from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
ROOT=Path('..'); arr=np.load(ROOT/'results'/'preprocessed_data.npz')
X_train,X_test,y_train,y_test=arr['X_train'],arr['X_test'],arr['y_train'],arr['y_test']; names=arr['feature_names'].astype(str)
rows=[]; models={}
for criterion in ['gini','entropy']:
    for depth in range(2,7):
        model=DecisionTreeClassifier(max_depth=depth, criterion=criterion, min_samples_leaf=25, random_state=20261206)
        model.fit(X_train,y_train); p=model.predict_proba(X_test)[:,1]; pred=(p>=.5).astype(int)
        row={'criterion':criterion,'depth':depth,'leaves':model.get_n_leaves(),'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),'roc_auc':roc_auc_score(y_test,p)}
        rows.append(row); models[(criterion,depth)]=model
results=pd.DataFrame(rows).sort_values(['f1','roc_auc'],ascending=False); display(results.round(4))
best_row=results.iloc[0]; best=models[(best_row.criterion,int(best_row.depth))]
ROOT.joinpath('results','tree_metrics.csv').write_text(results.to_csv(index=False),encoding='utf-8')
print('Seleccionado:',best_row.criterion,'profundidad',int(best_row.depth))
print('Matriz de confusión:\n',confusion_matrix(y_test,best.predict(X_test)))`),
  code(`fig, axes=plt.subplots(1,2,figsize=(13,5))
ConfusionMatrixDisplay.from_estimator(best,X_test,y_test,ax=axes[0],cmap='Blues',colorbar=False)
axes[0].set_title('Matriz de confusión')
axes[1].plot(results[results.criterion=='gini'].depth,results[results.criterion=='gini'].f1,marker='o',label='Gini')
axes[1].plot(results[results.criterion=='entropy'].depth,results[results.criterion=='entropy'].f1,marker='s',label='Entropía')
axes[1].set(xlabel='Profundidad máxima',ylabel='F1',title='Sensibilidad a profundidad'); axes[1].legend(); fig.tight_layout()
fig.savefig(ROOT/'figures'/'tree_evaluation.png',dpi=160); plt.show()
imp=pd.Series(best.feature_importances_,index=names).sort_values(ascending=False).head(12)
display(imp.to_frame('importancia'))
plt.figure(figsize=(8,5)); imp.sort_values().plot.barh(color='#3976a8'); plt.title('Importancia de variables'); plt.tight_layout(); plt.savefig(ROOT/'figures'/'tree_importance.png',dpi=160); plt.show()`),
  md('### Lectura\n\nLa profundidad limita complejidad y sobreajuste; `min_samples_leaf=25` evita reglas sustentadas por pocos casos. Una accuracy aparentemente alta puede ocultar incumplimientos no detectados, así que se informan recall y F1. El umbral 0,5 es una referencia académica, no una política crediticia.'),
]);

save('04_unsupervised_model.ipynb',[
  md('# 04 · Gaussian Mixture Models\n\nGMM descubre perfiles sin usar la etiqueta de incumplimiento. Se comparan 2–6 componentes por BIC; solo después se usa el objetivo para interpretar tasas por perfil. Las variables financieras se transforman y estandarizan.'),
  code(`from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
ROOT=Path('..'); df=pd.read_csv(ROOT/'data'/'processed'/'credit_default_5000.csv'); target='default.payment.next.month'
bill_cols=[f'BILL_AMT{i}' for i in range(1,7)]; pay_cols=[f'PAY_AMT{i}' for i in range(1,7)]; delay_cols=['PAY_0']+[f'PAY_{i}' for i in range(2,7)]
mean_bill=df[bill_cols].abs().mean(axis=1); mean_payment=df[pay_cols].mean(axis=1); delay=df[delay_cols]
features=pd.DataFrame({'log_LIMIT_BAL':np.log1p(df.LIMIT_BAL),'log_mean_abs_bill':np.log1p(mean_bill),'log_mean_payment':np.log1p(mean_payment),'mean_payment_delay':delay.mean(axis=1),'months_delayed':(delay>0).sum(axis=1),'bill_volatility':df[bill_cols].std(axis=1),'credit_utilization':mean_bill/df.LIMIT_BAL.replace(0,np.nan),'payment_to_bill':df[pay_cols].sum(axis=1)/(df[bill_cols].abs().sum(axis=1)+1)})
features=features.replace([np.inf,-np.inf],np.nan).fillna(0); Z=StandardScaler().fit_transform(features)
models=[]
for k in range(2,7):
    g=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=.08,n_init=3,random_state=20261206).fit(Z)
    models.append((g.bic(Z),k,g))
table=pd.DataFrame([{'components':k,'bic':bic,'log_likelihood':g.score(Z)*len(Z)} for bic,k,g in models]).sort_values('components')
display(table.round(2)); best_bic,k,g=min(models,key=lambda x:x[0]); resp=g.predict_proba(Z); labels=resp.argmax(axis=1); df['cluster']=labels
profiles=df.groupby('cluster').agg(size=(target,'size'),default_rate=(target,'mean'),mean_limit=('LIMIT_BAL','mean'),mean_age=('AGE','mean'),mean_latest_delay=('PAY_0','mean')).round(3)
profiles['share']=profiles['size']/len(df); profiles['mean_membership_probability']=[resp[labels==c,c].mean() for c in profiles.index]
display(profiles); print('Componentes seleccionados:',k,'; BIC:',round(best_bic,2),' ; probabilidad máxima media:',round(resp.max(axis=1).mean(),3))
df[['ID','cluster']].assign(max_posterior=resp.max(axis=1)).to_csv(ROOT/'results'/'gmm_memberships.csv',index=False)
table.to_csv(ROOT/'results'/'gmm_bic.csv',index=False); profiles.to_csv(ROOT/'results'/'gmm_profiles.csv')`),
  code(`fig,axes=plt.subplots(1,3,figsize=(14,4))
axes[0].plot(table.components,table.bic,marker='o'); axes[0].set(xlabel='Componentes',ylabel='BIC (menor es mejor)',title='Selección de K')
profiles.default_rate.plot.bar(ax=axes[1],color='#d67b45'); axes[1].set(ylabel='Proporción de incumplimiento',title='Riesgo observado por perfil'); axes[1].tick_params(axis='x',rotation=0)
axes[2].hist(resp.max(axis=1),bins=20,color='#3976a8'); axes[2].set(xlabel='Probabilidad posterior máxima',ylabel='Clientes',title='Certeza de pertenencia')
fig.tight_layout(); fig.savefig(ROOT/'figures'/'gmm_profiles.png',dpi=160); plt.show()`),
  md('### Interpretación\n\nLas etiquetas del GMM son arbitrarias y no significan “bueno/malo”. El BIC pondera ajuste y complejidad. Las tasas de incumplimiento se calculan al final solo para describir los perfiles; no se usan para ajustar la mezcla. Si el menor BIC queda en el límite K=6, se debe ampliar el rango antes de afirmar que seis sea el número intrínseco de grupos.'),
]);

save('05_reinforcement_learning.ipynb',[
  md('# 05 · Deep Q-Network en un entorno crediticio simulado\n\nCada episodio procesa 32 solicitudes. El agente observa rasgos financieros y el resumen acumulado de aprobaciones; actúa, recibe recompensa y pasa a la solicitud siguiente. El historial real de incumplimiento sirve solo para asignar la recompensa simulada, nunca como estado.'),
  code(`from pathlib import Path
from collections import deque
import json, random
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
ROOT=Path('..'); df=pd.read_csv(ROOT/'data'/'processed'/'credit_default_5000.csv'); target='default.payment.next.month'
train,test=train_test_split(df,test_size=.2,stratify=df[target],random_state=20261206)
def state(row, approved, defaults, t):
    bills=np.array([row[f'BILL_AMT{i}'] for i in range(1,7)],float); delay=np.array([row['PAY_0']]+[row[f'PAY_{i}'] for i in range(2,7)],float); payments=np.array([row[f'PAY_AMT{i}'] for i in range(1,7)],float); limit=max(float(row['LIMIT_BAL']),1.)
    return np.array([np.log1p(limit)/14, np.max(bills)/limit, np.max(delay)/9, np.sum(delay>0)/6, payments.sum()/(np.abs(bills).sum()+1), payments.mean()/limit, approved/max(t,1), defaults/max(approved,1)],dtype=float)
def reward(y,a): return (-10 if y else 3) if a==0 else ((2 if y else -2) if a==1 else (-1.5 if y else 1))

class QNet:
    def __init__(self,seed):
        r=np.random.default_rng(seed); self.w1=r.normal(0,.04,(8,16)); self.b1=np.zeros(16); self.w2=r.normal(0,.04,(16,3)); self.b2=np.zeros(3)
    def copy(self):
        n=QNet(0); n.w1=self.w1.copy(); n.b1=self.b1.copy(); n.w2=self.w2.copy(); n.b2=self.b2.copy(); return n
    def forward(self,x):
        z=x@self.w1+self.b1; h=np.maximum(z,0); return h,z,h@self.w2+self.b2
    def update(self,x,a,target,lr=.0015):
        h,z,q=self.forward(x); d2=np.zeros(3); d2[a]=q[a]-target; d1=(self.w2@d2)*(z>0)
        self.w2-=lr*np.outer(h,d2); self.b2-=lr*d2; self.w1-=lr*np.outer(x,d1); self.b1-=lr*d1
`),
  code(`rng=np.random.default_rng(20261261); random.seed(20261261); online=QNet(20261261); target_net=online.copy(); memory=deque(maxlen=1024)
episodes,horizon=1200,32; epsilon,gamma,lr=1.,.9,.0015; rewards=[]
train_rows=train.reset_index(drop=True)
for ep in range(episodes):
    idx=rng.integers(0,len(train_rows),size=horizon); episode=train_rows.iloc[idx].to_dict('records'); approved=defaults=0; total=0.
    for t,row in enumerate(episode):
        s=state(row,approved,defaults,t); q=online.forward(s)[2]; a=int(rng.integers(0,3)) if rng.random()<epsilon else int(np.argmax(q)); y=int(row[target]); r=reward(y,a); total+=r
        if a==0: approved+=1; defaults+=y
        done=t==horizon-1; nxt=np.zeros(8) if done else state(episode[t+1],approved,defaults,t+1); memory.append((s,a,r,nxt,done))
        if len(memory)>=64:
            for j in rng.integers(0,len(memory),size=16):
                ss,aa,rr,nn,dd=memory[j]; future=0 if dd else np.max(target_net.forward(nn)[2]); online.update(ss,aa,rr+gamma*future,lr)
    epsilon=max(.05,epsilon*.995); rewards.append(total)
    if (ep+1)%25==0: target_net=online.copy()
curve=pd.DataFrame({'episode':np.arange(episodes),'reward':rewards}); curve['mean_50']=curve.reward.rolling(50,min_periods=1).mean(); curve.to_csv(ROOT/'results'/'dqn_rewards.csv',index=False)
plt.figure(figsize=(9,4)); plt.plot(curve.episode,curve.mean_50); plt.xlabel('Episodio'); plt.ylabel('Recompensa media móvil (50)'); plt.title('Aprendizaje DQN'); plt.tight_layout(); plt.savefig(ROOT/'figures'/'dqn_rewards.png',dpi=160); plt.show()`),
  code(`def evaluate(rows, random_policy=False,seed=20261378):
    rgen=np.random.default_rng(seed); records=rows.sample(frac=1,random_state=seed).to_dict('records'); counts=np.zeros(3,int); bad=np.zeros(3,int); total=0.;
    for start in range(0,len(records),horizon):
        approved=defaults=0; block=records[start:start+horizon]
        for t,row in enumerate(block):
            s=state(row,approved,defaults,t); a=int(rgen.integers(0,3)) if random_policy else int(np.argmax(online.forward(s)[2])); y=int(row[target]); counts[a]+=1; bad[a]+=y; total+=reward(y,a)
            if a==0: approved+=1; defaults+=y
    return {'actions':counts.tolist(),'default_rate_by_action':(bad/np.maximum(counts,1)).tolist(),'mean_reward_per_request':total/len(records),'total_reward':total}
learned=evaluate(test); random_result=evaluate(test,True)
print('Recompensa media móvil final:',round(float(curve.mean_50.iloc[-1]),3)); print('Política:',learned); print('Aleatoria:',random_result)
with open(ROOT/'results'/'dqn_evaluation.json','w') as f: json.dump({'learned':learned,'random':random_result,'episodes':episodes,'horizon':horizon,'epsilon_end':epsilon,'actions':['aprobar','rechazar','revisar']},f,indent=2)`),
  md('### Funcion de recompensa\n\n| Decision | No incumple | Incumple |\n|---|---:|---:|\n| Aprobar | +3 | -10 |\n| Rechazar | -2 | +2 |\n| Revisar | +1 | -1,5 |\n\nEl episodio termina tras 32 solicitudes. La recompensa representa una economia simulada, no rentabilidad observada. La evaluacion debe revisar cuantas veces el agente usa cada accion.'),
]);

save('06_model_comparison.ipynb',[
  md('# 06 · Comparación e interpretación\n\nIntegra las salidas de los tres notebooks. El árbol predice incumplimiento, GMM segmenta sin etiquetas y DQN aprende una política bajo recompensas sintéticas; sus métricas no son directamente equivalentes.'),
  code(`from pathlib import Path
import json, pandas as pd
ROOT=Path('..'); OUT=ROOT/'results'
tree=pd.read_csv(OUT/'tree_metrics.csv').sort_values(['f1','roc_auc'],ascending=False).iloc[0]
gmm=pd.read_csv(OUT/'gmm_bic.csv'); gmm_best=gmm.loc[gmm.bic.idxmin()]
with open(OUT/'dqn_evaluation.json',encoding='utf-8') as f: rl=json.load(f)
summary=pd.DataFrame([
 {'enfoque':'Árbol de decisión','selección':f"{tree.criterion}, profundidad {int(tree.depth)}",'resultado':f"F1={tree.f1:.3f}; AUC={tree.roc_auc:.3f}; accuracy={tree.accuracy:.3f}"},
 {'enfoque':'GMM','selección':f"{int(gmm_best.components)} componentes (menor BIC probado)",'resultado':f"BIC={gmm_best.bic:.1f}; interpretar tamaños, perfiles y probabilidades"},
 {'enfoque':'DQN','selección':'MLP 8–16–3; 1200 episodios; 32 solicitudes/episodio','resultado':f"recompensa={rl['learned']['mean_reward_per_request']:.3f}/solicitud; aleatoria={rl['random']['mean_reward_per_request']:.3f}"}
]); display(summary); summary.to_csv(OUT/'model_comparison.csv',index=False)`),
  md('## Conclusiones\n\n- Priorizar recall/F1 para revisar el costo de incumplimientos omitidos; accuracy aislada es insuficiente.\n- Usar perfiles GMM como insumo de exploración, revisar posterior y estabilidad; no confundir componentes con clases reales.\n- El DQN solo optimiza la recompensa diseñada. Debe evaluarse en episodios de prueba y con análisis de sensibilidad de pagos y costos.\n- Los datos reflejan tarjetas de Taiwán de 2005; no contienen ingresos ni razón deuda/ingreso y no representan decisiones actuales en Bolivia.'),
]);

console.log('Cuadernos creados: 6');
