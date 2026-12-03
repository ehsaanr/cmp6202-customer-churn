"""Analysis extracted from the annotated CMP6202 notebook. Run from repository root after placing the UCI CSV there."""

# ## Setup and imports

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.inspection import permutation_importance


# ## Load, inspect and split the data

out=Path('outputs'); out.mkdir(exist_ok=True)
figures=out/'figures'; figures.mkdir(exist_ok=True)
path=Path('data.csv')
if not path.exists():
    path=Path('Customer Churn.csv')
if not path.exists():
    raise FileNotFoundError('Download and extract Customer Churn.csv from https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset')
df=pd.read_csv(path); df.columns=df.columns.str.strip().str.lower().str.replace(r'\s+', '_', regex=True)
print('Raw shape:',df.shape,'Missing:',df.isna().sum(),'Exact duplicates:',df.duplicated().sum())
# Group exact duplicate records by removing repeated full rows; no IDs available to distinguish them.
df=df.drop_duplicates().copy()
assert set(df.churn.unique())=={0,1}
# Exclude status and customer value conservatively: operational definition/timing may be ambiguous.
X=df.drop(columns=['churn','status','customer_value','age_group'],errors='ignore'); y=df.churn
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
train=Xtr.assign(churn=ytr)
train.describe().to_csv(out/'summary.csv')
train.isna().sum().to_csv(out/'missing.csv')
print('Train/test:',len(Xtr),len(Xte),'Churn rate:',ytr.mean())


# ## Exploratory data analysis

def save(name):
    plt.tight_layout(); plt.savefig(figures/f'{name}.png',dpi=170); plt.close()
train.churn.value_counts().sort_index().plot.bar(); plt.title('Training target distribution'); save('target')
for col in ['complains','call_failure','subscription_length','seconds_of_use']:
    if col not in train: continue
    if col=='complains':
        train.groupby(col).churn.mean().plot.bar(); plt.ylabel('Churn proportion'); plt.ylim(0,1)
    else: train.boxplot(column=col,by='churn',showfliers=False)
    plt.title(f'{col} by churn'); save(col)
sns.heatmap(train.corr(numeric_only=True),cmap='vlag',center=0); plt.title('Training correlation matrix'); save('correlations')


# ## Preprocessing and model configuration

cat=[c for c in ['tariff_plan'] if c in Xtr]; num=[c for c in Xtr if c not in cat]
prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
models={'Dummy':DummyClassifier(strategy='most_frequent'),'Logistic':LogisticRegression(max_iter=2000,random_state=42),'Tree':DecisionTreeClassifier(random_state=42),'Forest':RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1)}
grids={'Logistic':{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']},'Tree':{'model__max_depth':[3,5,10,None],'model__min_samples_leaf':[1,5,15]},'Forest':{'model__max_depth':[5,10,None],'model__min_samples_leaf':[1,5],'model__class_weight':[None,'balanced']}}


# ## Cross-validation and tuning

cv=StratifiedKFold(5,shuffle=True,random_state=42); scoring=['accuracy','precision','recall','f1','roc_auc']; rows=[]; fitted={}
for name,model in models.items():
    pipe=Pipeline([('prep',prep),('model',model)])
    scores=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=scoring,return_train_score=True)
    rows.append({'model':name,'stage':'default',**{f'cv_{m}':scores[f'test_{m}'].mean() for m in scoring},'cv_f1_sd':scores['test_f1'].std(),'fold_train_f1':scores['train_f1'].mean()})
    if name in grids:
        search=GridSearchCV(pipe,grids[name],cv=cv,scoring=scoring,refit='f1',n_jobs=1,return_train_score=True); search.fit(Xtr,ytr)
        i=search.best_index_; r=search.cv_results_
        rows.append({'model':name,'stage':'tuned',**{f'cv_{m}':r[f'mean_test_{m}'][i] for m in scoring},'cv_f1_sd':r['std_test_f1'][i],'fold_train_f1':r['mean_train_f1'][i],'parameters':str(search.best_params_)})
        pd.DataFrame(r).to_csv(out/f'grid_{name}.csv',index=False); fitted[name]=search.best_estimator_
    else: fitted[name]=pipe.fit(Xtr,ytr)
cv_table=pd.DataFrame(rows); cv_table.to_csv(out/'validation.csv',index=False)
winner=cv_table[cv_table.stage=='tuned'].sort_values('cv_f1',ascending=False).iloc[0].model
print('Selected using CV only:',winner)


# ## Final evaluation

# All choices are frozen before accessing the holdout.
results=[]
for name,model in fitted.items():
    for split,Xs,ys in [('train',Xtr,ytr),('test',Xte,yte)]:
        p=model.predict(Xs); prob=model.predict_proba(Xs)[:,1]
        results.append(dict(model=name,split=split,accuracy=accuracy_score(ys,p),precision=precision_score(ys,p,zero_division=0),recall=recall_score(ys,p,zero_division=0),f1=f1_score(ys,p,zero_division=0),roc_auc=roc_auc_score(ys,prob)))
    ConfusionMatrixDisplay.from_estimator(model,Xte,yte); plt.title(f'{name}: holdout confusion matrix'); save(f'confusion_{name}')
    RocCurveDisplay.from_estimator(model,Xte,yte); save(f'roc_{name}')
res=pd.DataFrame(results); res.to_csv(out/'results.csv',index=False); print(res.to_string(index=False))
res.pivot(index='model',columns='split',values='f1').plot.bar(); plt.ylim(0,1); save('comparison')
imp=permutation_importance(fitted[winner],Xte,yte,scoring='f1',n_repeats=10,random_state=42)
pd.Series(imp.importances_mean,index=Xte.columns).sort_values().plot.barh(); plt.xlabel('Mean decrease in F1'); save('permutation_importance')
