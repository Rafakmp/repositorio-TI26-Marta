import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const md=s=>({cell_type:'markdown',metadata:{},source:s.split('\n').map((x,i,a)=>x+(i<a.length-1?'\n':''))});
const py=s=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source:s.split('\n').map((x,i,a)=>x+(i<a.length-1?'\n':''))});
const cells=[
md(`# Evaluación de riesgo crediticio\n\nNotebook integrado para ejecutar en Google Colab. Sigue el flujo de la práctica: análisis exploratorio, preprocesamiento, árbol de decisión, GMM y DQN simulado.\n\n**Datos necesarios:** sube el archivo UCI_Credit_Card.csv o UCI_Credit_Card.csv.zip cuando el notebook lo solicite. No requiere token de Kaggle.`),
md('## PreparaciÃ³n del entorno\n\nEjecuta esta celda primero. Instala las bibliotecas usadas por el anÃ¡lisis si no estÃ¡n disponibles en la sesiÃ³n de Colab.'),
py(`# Instala las dependencias que necesita el anÃ¡lisis en Colab.
%pip install -q numpy pandas matplotlib seaborn scikit-learn`),
py(`import io, zipfile, warnings, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.mixture import GaussianMixture

# Fija semillas para poder repetir la muestra y el experimento.
SEED = 20261206
TARGET = 'default.payment.next.month'
ID_COL = 'ID'
CATEGORICAL = ['SEX', 'EDUCATION', 'MARRIAGE']
np.random.seed(SEED)
random.seed(SEED)
sns.set_theme(style='whitegrid')
print('Sube UCI_Credit_Card.csv.zip o UCI_Credit_Card.csv')
uploaded = files.upload()`),
py(`# Lee un CSV directo o el CSV que está dentro del ZIP.
if not uploaded:
    raise ValueError('No se subió ningún archivo.')
filename = next(iter(uploaded))
content = uploaded[filename]
if filename.lower().endswith('.zip'):
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith('.csv')]
        if not csv_names:
            raise ValueError('El ZIP no contiene un archivo CSV.')
        with zf.open(csv_names[0]) as stream:
            df_full = pd.read_csv(stream)
elif filename.lower().endswith('.csv'):
    df_full = pd.read_csv(io.BytesIO(content))
else:
    raise ValueError('Formato no reconocido. Sube un CSV o ZIP.')

if TARGET not in df_full.columns:
    raise ValueError(f'No se encontró la columna objetivo {TARGET!r}. Revisa que subiste el dataset correcto.')
print('Dataset original:', df_full.shape)
display(df_full.head())`),
md('## 1. Muestreo y revisión de calidad\n\nSe seleccionan 5.000 filas con estratificación por incumplimiento, de modo que la muestra conserve aproximadamente la proporción del archivo completo. La semilla permite repetir la selección.'),
py(`# Selecciona exactamente 5.000 filas y conserva la proporci?n de las clases.
if len(df_full) < 5000:
    raise ValueError(f'El dataset tiene {len(df_full)} registros. Se requieren al menos 5.000.')

sample_df, _ = train_test_split(
    df_full, train_size=5000, stratify=df_full[TARGET], random_state=SEED
)
sample_df = sample_df.reset_index(drop=True)

numeric_features = [c for c in sample_df.select_dtypes(include='number').columns
                    if c not in [ID_COL, TARGET] + CATEGORICAL]
audit = pd.DataFrame({
    'tipo': sample_df.dtypes.astype(str),
    'nulos': sample_df.isna().sum(),
    'valores_unicos': sample_df.nunique()
})
print('Muestra:', sample_df.shape)
print('Categóricas:', len(CATEGORICAL), CATEGORICAL)
print('Numéricas predictoras:', len(numeric_features))
print('Tasa de incumplimiento:', round(sample_df[TARGET].mean(), 4))
print('Filas duplicadas:', sample_df.duplicated().sum())
print('IDs repetidos:', sample_df[ID_COL].duplicated().sum())
display(audit)
assert sample_df.shape[0] >= 5000
assert sample_df.shape[1] >= 13
assert len(CATEGORICAL) >= 3 and len(numeric_features) >= 10`),
md('## 2. Análisis exploratorio'),
py(`# Resume columnas y grafica clases, l?mites, historial de pago y correlaciones.
display(sample_df.describe().T.round(2))
counts = sample_df[TARGET].value_counts().sort_index()
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(data=sample_df, x=TARGET, ax=axes[0], color='#3976a8')
axes[0].set_title('Incumplimiento siguiente mes')
axes[0].set_xlabel('0 = no, 1 = sí')
sns.histplot(sample_df['LIMIT_BAL'], bins=30, ax=axes[1], color='#539879')
axes[1].set_title('Límite de crédito')
sns.countplot(data=sample_df, x='PAY_0', hue=TARGET, ax=axes[2])
axes[2].set_title('Estado de pago más reciente')
plt.tight_layout()
plt.show()

for col in CATEGORICAL:
    print(f'\\nDistribución de {col}')
    display(sample_df.groupby(col)[TARGET].agg(['count','mean']).rename(columns={'mean':'tasa_incumplimiento'}).round(3))

numeric_for_corr = [c for c in sample_df.select_dtypes(include='number').columns if c != ID_COL]
corr = sample_df[numeric_for_corr].corr()
plt.figure(figsize=(12, 9))
sns.heatmap(corr, cmap='vlag', center=0)
plt.title('Correlaciones de Pearson')
plt.tight_layout()
plt.show()
display(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(8).to_frame('correlacion_con_objetivo'))`),
md('## 3. Preprocesamiento y árbol de decisión\n\nEl ID no entra al modelo. Las categorías se codifican one-hot. Se reserva el 20% para prueba con estratificación. Se comparan criterios Gini/entropía y profundidades 2–6.'),
py(`# Divide train y prueba antes de ajustar el codificador para evitar fuga de datos.
train_df, test_df = train_test_split(
    sample_df, test_size=0.20, stratify=sample_df[TARGET], random_state=SEED
)
predictors = [c for c in sample_df.columns if c not in [ID_COL, TARGET]]
num_cols = [c for c in predictors if c not in CATEGORICAL]
cat_cols = [c for c in CATEGORICAL if c in predictors]

try:
    ohe = OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False)
except TypeError:  # compatibilidad con versiones anteriores de scikit-learn
    ohe = OneHotEncoder(handle_unknown='ignore', drop='first', sparse=False)
preprocessor = ColumnTransformer([
    ('numeric', 'passthrough', num_cols),
    ('categorical', ohe, cat_cols)
], remainder='drop', verbose_feature_names_out=False)

X_train = preprocessor.fit_transform(train_df[predictors])
X_test = preprocessor.transform(test_df[predictors])
y_train = train_df[TARGET].to_numpy()
y_test = test_df[TARGET].to_numpy()
feature_names = preprocessor.get_feature_names_out()
print('Train:', X_train.shape, 'Test:', X_test.shape)`),
py(`# Compara Gini/entrop?a y profundidades 2-6 sobre el mismo conjunto de prueba.
tree_rows = []
tree_models = {}
for criterion in ['gini', 'entropy']:
    for depth in range(2, 7):
        model = DecisionTreeClassifier(
            criterion=criterion, max_depth=depth, min_samples_leaf=25,
            random_state=SEED
        )
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        prediction = (probabilities >= 0.5).astype(int)
        row = {
            'criterio': criterion, 'profundidad': depth,
            'hojas': model.get_n_leaves(),
            'accuracy': accuracy_score(y_test, prediction),
            'precision': precision_score(y_test, prediction, zero_division=0),
            'recall': recall_score(y_test, prediction, zero_division=0),
            'F1': f1_score(y_test, prediction, zero_division=0),
            'ROC_AUC': roc_auc_score(y_test, probabilities)
        }
        tree_rows.append(row)
        tree_models[(criterion, depth)] = model

tree_results = pd.DataFrame(tree_rows).sort_values(['F1','ROC_AUC'], ascending=False)
display(tree_results.round(4))
best = tree_results.iloc[0]
best_tree = tree_models[(best['criterio'], int(best['profundidad']))]
print('Modelo elegido:', best['criterio'], 'profundidad', int(best['profundidad']))
ConfusionMatrixDisplay.from_estimator(best_tree, X_test, y_test, cmap='Blues', colorbar=False)
plt.title('Matriz de confusión del árbol seleccionado')
plt.show()

importance = pd.Series(best_tree.feature_importances_, index=feature_names).sort_values(ascending=False).head(10)
display(importance.to_frame('importancia'))`),
md('## 4. Gaussian Mixture Model\n\nSe construyen variables financieras derivadas y se escalan. El GMM se ajusta sin la etiqueta de incumplimiento. Después del ajuste, se usa la etiqueta únicamente para describir la tasa observada de cada grupo.'),
py(`# Crea rasgos financieros. La etiqueta de incumplimiento no entra al ajuste GMM.
bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
payment_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
delay_cols = ['PAY_0'] + [f'PAY_{i}' for i in range(2, 7)]
mean_bill = sample_df[bill_cols].abs().mean(axis=1)
mean_payment = sample_df[payment_cols].mean(axis=1)
delays = sample_df[delay_cols]

gmm_features = pd.DataFrame({
    'log_LIMIT_BAL': np.log1p(sample_df['LIMIT_BAL']),
    'log_mean_abs_bill': np.log1p(mean_bill),
    'log_mean_payment': np.log1p(mean_payment),
    'mean_payment_delay': delays.mean(axis=1),
    'months_delayed': (delays > 0).sum(axis=1),
    'bill_volatility': sample_df[bill_cols].std(axis=1),
    'credit_utilization': mean_bill / sample_df['LIMIT_BAL'].replace(0, np.nan),
    'payment_to_bill': sample_df[payment_cols].sum(axis=1) / (sample_df[bill_cols].abs().sum(axis=1) + 1)
}).replace([np.inf, -np.inf], np.nan).fillna(0)
scaler = StandardScaler()
Z = scaler.fit_transform(gmm_features)

gmm_rows, gmm_models = [], {}
for k in range(2, 7):
    model = GaussianMixture(
        n_components=k, covariance_type='diag', reg_covar=0.08,
        n_init=3, random_state=SEED
    ).fit(Z)
    gmm_models[k] = model
    gmm_rows.append({'componentes': k, 'BIC': model.bic(Z), 'AIC': model.aic(Z)})
gmm_results = pd.DataFrame(gmm_rows)
display(gmm_results.round(2))
k_best = int(gmm_results.loc[gmm_results['BIC'].idxmin(), 'componentes'])
gmm = gmm_models[k_best]
responsibilities = gmm.predict_proba(Z)
labels = responsibilities.argmax(axis=1)
print('Componentes elegidos en el rango probado:', k_best)
print('Probabilidad posterior máxima media:', round(responsibilities.max(axis=1).mean(), 3))
print('Casos con probabilidad máxima < 0,75:', int((responsibilities.max(axis=1) < 0.75).sum()))`),
py(`# Asigna el componente m?s probable. El objetivo solo describe los grupos despu?s del ajuste.
clustered = sample_df.copy()
clustered['cluster'] = labels
cluster_profiles = clustered.groupby('cluster').agg(
    clientes=(TARGET, 'size'),
    tasa_incumplimiento=(TARGET, 'mean'),
    limite_medio=('LIMIT_BAL', 'mean'),
    edad_media=('AGE', 'mean'),
    retraso_reciente_medio=('PAY_0', 'mean')
).round(3)
cluster_profiles['participacion'] = cluster_profiles['clientes'] / len(clustered)
cluster_profiles['probabilidad_pertenencia_media'] = [
    responsibilities[labels == c, c].mean() for c in cluster_profiles.index
]
display(cluster_profiles)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(gmm_results['componentes'], gmm_results['BIC'], marker='o')
axes[0].set(title='BIC según número de componentes', xlabel='Componentes', ylabel='BIC')
cluster_profiles['tasa_incumplimiento'].plot.bar(ax=axes[1], color='#d67b45')
axes[1].set(title='Incumplimiento observado por grupo', ylabel='Tasa', xlabel='Grupo')
axes[2].hist(responsibilities.max(axis=1), bins=20, color='#3976a8')
axes[2].set(title='Certeza de pertenencia', xlabel='Probabilidad posterior máxima', ylabel='Clientes')
plt.tight_layout()
plt.show()
if k_best == 6:
    print('Aviso: el menor BIC está en el borde superior probado. Conviene probar más valores de K antes de fijarlo.')`),
md('## 5. Entorno simulado y DQN\n\nEl estado incluye variables financieras del cliente y un resumen de la cartera. El objetivo real no forma parte del estado; se utiliza solamente para calcular la recompensa simulada.'),
py(`# El estado resume se?ales financieras y de cartera, sin incluir la etiqueta objetivo.
def make_state(row, approved, defaults, t):
    limit = max(float(row['LIMIT_BAL']), 1.0)
    bills = np.array([row[f'BILL_AMT{i}'] for i in range(1, 7)], dtype=float)
    delays = np.array([row['PAY_0']] + [row[f'PAY_{i}'] for i in range(2, 7)], dtype=float)
    payments = np.array([row[f'PAY_AMT{i}'] for i in range(1, 7)], dtype=float)
    return np.array([
        np.log1p(limit) / 14,
        np.max(bills) / limit,
        np.max(delays) / 9,
        np.sum(delays > 0) / 6,
        payments.sum() / (np.abs(bills).sum() + 1),
        payments.mean() / limit,
        approved / max(t, 1),
        defaults / max(approved, 1)
    ], dtype=float)

def reward_for(y, action):
    # acciones: 0 aprobar, 1 rechazar, 2 revisar
    if action == 0:
        return -10 if y == 1 else 3
    if action == 1:
        return 2 if y == 1 else -2
    return -1.5 if y == 1 else 1

class QNetwork:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.04, (8, 16)); self.b1 = np.zeros(16)
        self.W2 = rng.normal(0, 0.04, (16, 3)); self.b2 = np.zeros(3)
    def copy(self):
        other = QNetwork(0)
        other.W1=self.W1.copy(); other.b1=self.b1.copy()
        other.W2=self.W2.copy(); other.b2=self.b2.copy()
        return other
    def forward(self, x):
        z = x @ self.W1 + self.b1
        h = np.maximum(z, 0)
        q = h @ self.W2 + self.b2
        return h, z, q
    def update(self, x, action, target, lr=0.0015):
        h, z, q = self.forward(x)
        delta2 = np.zeros(3); delta2[action] = q[action] - target
        delta1 = (self.W2 @ delta2) * (z > 0)
        self.W2 -= lr * np.outer(h, delta2); self.b2 -= lr * delta2
        self.W1 -= lr * np.outer(x, delta1); self.b1 -= lr * delta1`),
py(`# Entrenamiento: 1.200 episodios, 32 solicitudes por episodio
# Entrena 1.200 episodios con exploraci?n, replay buffer y red objetivo.
# Cada episodio procesa 32 solicitudes consecutivas.
rng = np.random.default_rng(SEED + 55)
online = QNetwork(SEED + 55)
target_net = online.copy()
memory = []
max_memory = 1024
episodes, horizon = 1200, 32
epsilon, gamma, learning_rate = 1.0, 0.9, 0.0015
episode_returns = []
train_rows = train_df.reset_index(drop=True)

for episode_idx in range(episodes):
    indexes = rng.integers(0, len(train_rows), size=horizon)
    episode = [train_rows.iloc[i].to_dict() for i in indexes]
    approved = defaults = 0
    total_return = 0.0
    for t, row in enumerate(episode):
        state = make_state(row, approved, defaults, t)
        q_values = online.forward(state)[2]
        action = int(rng.integers(0, 3)) if rng.random() < epsilon else int(np.argmax(q_values))
        y = int(row[TARGET])
        reward = reward_for(y, action)
        total_return += reward
        if action == 0:
            approved += 1
            defaults += y
        done = (t == horizon - 1)
        next_state = np.zeros(8) if done else make_state(episode[t+1], approved, defaults, t+1)
        memory.append((state, action, reward, next_state, done))
        if len(memory) > max_memory:
            memory.pop(0)
        if len(memory) >= 64:
            for idx in rng.integers(0, len(memory), size=16):
                s, a, r, ns, terminal = memory[idx]
                future = 0.0 if terminal else np.max(target_net.forward(ns)[2])
                online.update(s, a, r + gamma * future, learning_rate)
    epsilon = max(0.05, epsilon * 0.995)
    episode_returns.append(total_return)
    if (episode_idx + 1) % 25 == 0:
        target_net = online.copy()

returns = pd.Series(episode_returns)
moving_return = returns.rolling(50, min_periods=1).mean()
print('Retorno medio del primer bloque:', round(moving_return.iloc[49], 2))
print('Retorno medio del último bloque:', round(moving_return.iloc[-1], 2))
print('Epsilon final:', round(epsilon, 3))
plt.figure(figsize=(9, 4))
plt.plot(moving_return)
plt.title('DQN: retorno medio móvil de 50 episodios')
plt.xlabel('Episodio'); plt.ylabel('Retorno acumulado')
plt.show()`),
py(`# Eval?a la pol?tica aprendida y comp?rala con decisiones aleatorias en test.
def evaluate_policy(rows, random_policy=False, seed=SEED+72):
    eval_rng = np.random.default_rng(seed)
    records = rows.sample(frac=1, random_state=seed).to_dict('records')
    action_counts = np.zeros(3, dtype=int)
    defaults_by_action = np.zeros(3, dtype=int)
    total = 0.0
    for start in range(0, len(records), horizon):
        approved = defaults = 0
        block = records[start:start+horizon]
        for t, row in enumerate(block):
            state = make_state(row, approved, defaults, t)
            action = int(eval_rng.integers(0, 3)) if random_policy else int(np.argmax(online.forward(state)[2]))
            y = int(row[TARGET])
            action_counts[action] += 1
            defaults_by_action[action] += y
            total += reward_for(y, action)
            if action == 0:
                approved += 1
                defaults += y
    return {
        'acciones [aprobar, rechazar, revisar]': action_counts.tolist(),
        'tasa de incumplimiento por acción': (defaults_by_action / np.maximum(action_counts, 1)).round(3).tolist(),
        'recompensa media por solicitud': round(total / len(records), 4),
        'recompensa total': round(total, 2)
    }

learned_result = evaluate_policy(test_df)
random_result = evaluate_policy(test_df, random_policy=True, seed=SEED+73)
print('Política DQN en prueba:', learned_result)
print('Política aleatoria en prueba:', random_result)`),
md('## 6. Resumen final y cómo interpretar\n\n- El árbol clasifica incumplimiento. Revisa F1, recall y la matriz de confusión; una accuracy alta por sí sola puede ocultar incumplimientos no detectados.\n- GMM busca perfiles sin entrenarse con la etiqueta. Los números de grupo no significan “bueno” o “malo”.\n- DQN aprende según una recompensa inventada para esta simulación. No representa ganancias reales ni debe usarse para decidir créditos.\n- El dataset es de tarjetas de Taiwán de 2005 y no incluye ingresos ni deuda total. Esos factores no se pueden medir directamente con esta base.'),
py(`# Resume las m?tricas de los tres m?todos para facilitar la exposici?n.
summary = pd.DataFrame([
    {'enfoque':'Árbol', 'resultado':f"{best['criterio']}, profundidad {int(best['profundidad'])}, F1 {best['F1']:.3f}, AUC {best['ROC_AUC']:.3f}"},
    {'enfoque':'GMM', 'resultado':f"{k_best} componentes elegidos dentro de K=2..6 por BIC"},
    {'enfoque':'DQN', 'resultado':f"recompensa DQN {learned_result['recompensa media por solicitud']:.3f} vs aleatoria {random_result['recompensa media por solicitud']:.3f}"}
])
display(summary)
print('Notebook completado. Guarda o descarga las tablas y gráficas que necesites para tu exposición.')`)
];

const notebook={cells,metadata:{colab:{name:'Colab_riesgo_crediticio.ipynb',provenance:[]},kernelspec:{display_name:'Python 3',language:'python',name:'python3'},language_info:{name:'python',version:'3.10'}},nbformat:4,nbformat_minor:5};
const output=path.join(ROOT,'notebooks','Colab_riesgo_crediticio.ipynb');
fs.writeFileSync(output,JSON.stringify(notebook,null,1),'utf8');
console.log(`Created ${output} (${cells.length} cells)`);
