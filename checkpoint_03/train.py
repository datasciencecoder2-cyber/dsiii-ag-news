"""Checkpoint 03: selección exclusivamente en train; test oficial una vez fijado el modelo."""
import argparse, hashlib, json, platform
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import sklearn
import spacy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score
import preprocessing as prep
from refinement_v2 import self_test

ROOT = Path(__file__).resolve().parent
CLASSES = ['World','Sports','Business','Sci_Tech']
HASHES = {'train':'923ca3cb5bf0537e1d15b01840c762092cddfae7e1a48af0faa5b10b0812fe71','test':'f71b40d115917ee508a84377aa35c08986d4b435e633b922214476ee1e9fd2ea'}
SEED=42
CONFIGS=[(m,n) for m in (5000,10000,20000) for n in ((1,1),(1,2))]

def load_split(directory, split):
    path=directory/f'ag_news_{split}.csv'
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=HASHES[split]: raise ValueError(f'SHA-256 distinto del oficial: {path}')
    df=pd.read_csv(path)
    expected=8000 if split=='train' else 2000
    if list(df.columns)!=['text','label'] or len(df)!=expected or df.isna().any().any():
        raise ValueError(f'Formato inválido: {split}')
    if set(df.label)!=set(CLASSES) or any(not x.strip() for x in df.text): raise ValueError('Clases o texto inválidos')
    if df.text.duplicated().any(): print(f'AVISO: duplicados internos en {split}',flush=True)
    return df

def make_pipeline(max_features, ngram_range):
    # El tokenizer respeta exactamente los lemas de M2, incluidas iniciales y negaciones.
    return Pipeline([('tfidf',TfidfVectorizer(max_features=max_features,ngram_range=ngram_range,
        tokenizer=str.split,token_pattern=None,lowercase=False,sublinear_tf=False,norm='l2')),
        ('clf',LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000,random_state=SEED))])

def select_config(texts, labels, configs=CONFIGS, folds=5):
    cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=SEED)
    rows=[]
    for i,(m,n) in enumerate(configs,1):
        scores=cross_validate(make_pipeline(m,n),texts,labels,cv=cv,
            scoring={'f1_macro':'f1_macro','accuracy':'accuracy'},n_jobs=1,error_score='raise')
        row={'experiment':f'E{i:02d}','max_features':m,'ngram_range':f'{n[0]},{n[1]}',
             'f1_macro_mean':float(np.mean(scores['test_f1_macro'])),'f1_macro_std':float(np.std(scores['test_f1_macro'])),
             'accuracy_mean':float(np.mean(scores['test_accuracy'])),'accuracy_std':float(np.std(scores['test_accuracy']))}
        for j,(f,a) in enumerate(zip(scores['test_f1_macro'],scores['test_accuracy']),1):
            row[f'fold_{j}_f1']=float(f); row[f'fold_{j}_accuracy']=float(a)
        rows.append(row)
        print(f"{row['experiment']} | features={m} | ngrams={n} | CV F1={row['f1_macro_mean']:.4f} | acc={row['accuracy_mean']:.4f}",flush=True)
    # Regla fija: mayor F1 macro; empate exacto: menor desviación, vocabulario y rango.
    winner=min(rows,key=lambda r:(-r['f1_macro_mean'],r['f1_macro_std'],r['max_features'],r['ngram_range']))
    return rows,winner

def evaluate_fixed(model,texts,labels):
    predictions=model.predict(texts)
    return (classification_report(labels,predictions,labels=CLASSES,output_dict=True,zero_division=0),
            confusion_matrix(labels,predictions,labels=CLASSES),predictions)

def save_results(out, rows,winner,report,cm,meta):
    pd.DataFrame(rows).to_csv(out/'cv_experiments.csv',index=False)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).rename_axis('real').to_csv(out/'confusion_matrix.csv')
    pd.DataFrame([{**report[c], 'class':c} for c in CLASSES+['macro avg','weighted avg']]+[{'class':'accuracy','f1-score':report['accuracy'],'support':int(cm.sum())}]).set_index('class').to_csv(out/'classification_report.csv')
    (out/'classification_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'run.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7.3,6)); ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.set(title='AG News | Matriz de confusión — test oficial',xlabel='Predicción',ylabel='Clase real'); fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar([r['experiment'] for r in rows],[r['f1_macro_mean'] for r in rows],yerr=[r['f1_macro_std'] for r in rows],capsize=4)
    ax.set(title='Selección de TF-IDF | Validación cruzada en train',ylabel='F1 macro (media ± desviación)',ylim=(0,1));ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'cv_experiments.png',dpi=180);plt.close(fig)
    difficult=sorted(CLASSES,key=lambda c:report[c]['f1-score'])
    errors=sorted([(int(cm[i,j]),a,b) for i,a in enumerate(CLASSES) for j,b in enumerate(CLASSES) if i!=j],reverse=True)
    lines=['# Resultados — Checkpoint 3','', '## Selección interna (solo train)', '', '| Experimento | max_features | n-gramas | F1 macro CV | Desv. F1 | Accuracy CV |','|---|---:|---|---:|---:|---:|']
    for r in rows: lines.append(f"| {r['experiment']} | {r['max_features']} | {r['ngram_range']} | {r['f1_macro_mean']:.4f} | {r['f1_macro_std']:.4f} | {r['accuracy_mean']:.4f} |")
    lines += ['',f"Configuración seleccionada antes de evaluar el test: **{winner['experiment']}**, max_features={winner['max_features']}, ngram_range=({winner['ngram_range']}). Vocabulario efectivo: {meta['vocabulary_size']}.", '', '![Comparación CV](cv_experiments.png)', '', '## Evaluación sobre test oficial', '', f"Accuracy: **{report['accuracy']:.4%}** · F1 macro: **{report['macro avg']['f1-score']:.4f}**.", '', '| Clase | Precision | Recall | F1 | Support |','|---|---:|---:|---:|---:|']
    for c in CLASSES+['macro avg','weighted avg']:
        d=report[c];lines.append(f"| {c} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1-score']:.4f} | {int(d['support'])} |")
    lines += ['', '![Matriz de confusión](confusion_matrix.png)', '', '## Análisis de errores', '', f"La clase con menor F1 es **{difficult[0]}** ({report[difficult[0]]['f1-score']:.4f}); le sigue {difficult[1]} ({report[difficult[1]]['f1-score']:.4f}). La clase con menor recall es **{min(CLASSES,key=lambda c:report[c]['recall'])}**.", '', 'Confusiones direccionales más frecuentes (real → predicción):']
    for count,a,b in errors[:3]: lines.append(f'- {a} → {b}: {count} documentos.')
    lines += ['', 'La matriz describe errores, no prueba por sí sola su causa. La superposición de temas y el vocabulario compartido son hipótesis que requieren análisis adicional. El test se usa para reportar rendimiento, no para cambiar parámetros. No se compara directamente con el MLP de M1, entrenado sobre otra muestra.', '', 'Evidencia: [CV CSV](cv_experiments.csv) · [Reporte CSV](classification_report.csv) · [Matriz CSV](confusion_matrix.csv) · [Configuración](run.json).']
    (out/'RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports');args=p.parse_args()
    self_test(); nlp=prep.initialize()
    if nlp.meta['version']!='3.8.0': raise RuntimeError('Se requiere en_core_web_sm 3.8.0, como en M2')
    train=load_split(args.data_dir,'train')
    print('Preprocesando train oficial...',flush=True); x=prep.preprocess_corpus(train.text.tolist()); y=train.label.tolist()
    # Control de regresión con el EDA aprobado (mismo corpus y modelo lingüístico).
    total=sum(len(t.split()) for t in x); vocab=len(set(word for t in x for word in t.split()))
    if (total,vocab)!=(186034,17085): raise RuntimeError(f'Regresión respecto de M2 V2: tokens={total}, vocab={vocab}')
    print(f'PASS: M2 V2 reproducido | tokens={total} | vocab={vocab}',flush=True)
    for i in (0,1,1999,3999,5999,7999):
        if prep.preprocess_text(train.text.iloc[i])!=x[i]: raise RuntimeError('Diferencia lote/individual')
    rows,winner=select_config(x,y); n=tuple(map(int,winner['ngram_range'].split(',')))
    print('Configuración fijada:',winner['experiment'],flush=True)
    model=make_pipeline(winner['max_features'],n);model.fit(x,y)
    if max(model.named_steps['clf'].n_iter_)>=1000: raise RuntimeError('Convergencia no confirmada')
    # No se abre el test hasta finalizar la selección y el fit sobre los 8.000 registros.
    test=load_split(args.data_dir,'test'); overlap=len(set(train.text)&set(test.text))
    if overlap: raise RuntimeError(f'Solapamiento exacto train/test: {overlap}. Revisar antes de evaluar.')
    print('Preprocesando test oficial con las mismas reglas fijas...',flush=True)
    xt=prep.preprocess_corpus(test.text.tolist()); yt=test.label.tolist()
    report,cm,pred=evaluate_fixed(model,xt,yt)
    if int(cm.sum())!=len(test): raise RuntimeError('Matriz incompleta')
    meta=dict(dataset='AG News - muestra oficial Coderhouse',hashes=HASHES,train_size=len(train),test_size=len(test),classes=CLASSES,train_counts=dict(Counter(y)),test_counts=dict(Counter(yt)),exact_overlap=overlap,preprocessing='M2 V2',train_tokens=total,train_preprocessed_vocab=vocab,seed=SEED,cv_folds=5,selection_metric='f1_macro',winner=winner,vocabulary_size=len(model.named_steps['tfidf'].vocabulary_),classifier='LogisticRegression',C=1.0,solver='lbfgs',max_iter=1000,iterations=model.named_steps['clf'].n_iter_.tolist(),python=platform.python_version(),spacy=spacy.__version__,spacy_model=nlp.meta['version'],sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,test_used_for_selection=False,accuracy=float(accuracy_score(yt,pred)),f1_macro=float(f1_score(yt,pred,average='macro')))
    args.out.mkdir(parents=True,exist_ok=True);save_results(args.out,rows,winner,report,cm,meta)
    print(f'PASS: checkpoint 03 | {args.out}',flush=True)

if __name__=='__main__': main()
