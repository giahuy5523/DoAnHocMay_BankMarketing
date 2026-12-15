"""Read-only verification: no fitting, no artifact writes, no Git required."""
import hashlib,json
from pathlib import Path
import joblib,numpy as np,pandas as pd,sklearn
from sklearn.metrics import average_precision_score,roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
def verify():
    assert sklearn.__version__=='1.6.1','scikit-learn must be 1.6.1'
    info=json.loads((ROOT/'models/Group_final_model_info.json').read_text(encoding='utf-8-sig'))
    model_path=ROOT/'models/Group_final_model.joblib';data_path=ROOT/'data/bank-additional-full.csv'
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==info['model_sha256']=='140bc8cdb10c04eabaf6f6e4261692e5721ba4e515f7785e77e4ec75121897ac'
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==info['data_sha256']=='74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8'
    data=pd.read_csv(data_path,sep=';');manifest=pd.read_csv(ROOT/'data/split_manifest.csv')
    expected=np.where(np.arange(len(data))<28831,'train',np.where(np.arange(len(data))<35009,'validation','test'))
    assert len(data)==41188 and np.array_equal(manifest.row_id.to_numpy(),np.arange(41188)) and np.array_equal(manifest.split.to_numpy(),expected)
    model=joblib.load(model_path);cols=info['input_columns']
    assert len(cols)==19 and 'duration' not in cols and list(model.feature_names_in_)==cols
    assert info['algorithm']=='LogisticRegression' and info['variant']=='initial'
    params=model.named_steps['model'].get_params()
    for k,v in dict(C=1.0,penalty='l2',solver='lbfgs',class_weight=None,max_iter=3000,random_state=42).items():assert params[k]==info['params'][k]==v,k
    threshold=info['threshold'];assert threshold==0.12835330288319205 and info['positive_label']==1 and info['threshold_rule']=='predict_proba >= threshold'
    test=data.iloc[35009:];y=test.y.map({'no':0,'yes':1})
    p=model.predict_proba(test[cols])[:,list(model.classes_).index(1)];pred=p>=threshold
    metrics=dict(ap=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred)),recall=float(recall_score(y,pred)),f1=float(f1_score(y,pred)))
    metrics.update(dict(zip(['TN','FP','FN','TP'],map(int,confusion_matrix(y,pred).ravel()))))
    expected_row=pd.read_csv(ROOT/'results/Group_final_test_results.csv').iloc[0]
    assert int(expected_row.samples)==6179
    for k,v in metrics.items():assert abs(v-float(expected_row[k]))<1e-12,k
    saved=pd.read_csv(ROOT/'results/Group_test_predictions.csv')
    assert np.array_equal(saved.row_id.to_numpy(),np.arange(35009,41188))
    assert np.array_equal(saved.y_true.to_numpy(),y.to_numpy()) and np.array_equal(saved.y_pred.to_numpy(),pred.astype(int))
    assert np.allclose(saved.score.to_numpy(),p,rtol=0,atol=1e-14)
    return dict(status='PASS',rows=41188,split={'train':28831,'validation':6178,'test':6179},input_features=19,threshold=threshold,test_metrics=metrics)

if __name__=='__main__':print(json.dumps(verify(),ensure_ascii=False,indent=2))
