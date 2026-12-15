import ast, hashlib, importlib.util, json, sys, traceback, subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import joblib, sklearn, streamlit as st
from streamlit.testing.v1 import AppTest
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'qa'/'evidence'
OUT.mkdir(exist_ok=True)
RESULTS=[]
def check(i,name,fn):
    try:
        detail=fn()
        RESULTS.append(dict(id=i,name=name,status='PASS',detail=str(detail or 'OK')))
    except Exception as e:
        RESULTS.append(dict(id=i,name=name,status='FAIL',detail=f'{type(e).__name__}: {e}'))
    print(RESULTS[-1],flush=True)
def require(ok,msg='assertion failed'):
    if not ok: raise AssertionError(msg)
def load(path):
    spec=importlib.util.spec_from_file_location('qa_app_'+path.parent.name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def suite(folder="release"):
    global RESULTS
    RESULTS=[]
    base=ROOT; app=load(base/'app.py'); source=(base/'app.py').read_text(encoding='utf-8-sig')
    info=json.loads((base/'models/Group_final_model_info.json').read_text(encoding='utf-8-sig'))
    model=joblib.load(base/'models/Group_final_model.joblib')
    cols=info['input_columns']; t=app.THRESHOLD
    data=pd.read_csv(base/'data/bank-additional-full.csv',sep=';')
    manifest=pd.read_csv(base/'data/split_manifest.csv')
    test=data.iloc[manifest.loc[manifest.split.eq('test'),'row_id']]
    fixture=pd.read_csv(ROOT/'qa/fixtures/20_samples.csv',float_precision='round_trip')
    expected_samples=pd.read_csv(ROOT/'qa/fixtures/20_expected.csv',float_precision='round_trip')
    ids=fixture.row_id.astype(int).tolist()
    require(ids==expected_samples.row_id.tolist(),'V3 fixture IDs changed')
    X=data.loc[ids,cols]
    pd.testing.assert_frame_equal(fixture[cols],X.reset_index(drop=True),check_dtype=False,check_exact=True)
    def at(inject=''):
        st.cache_resource.clear(); st.cache_data.clear()
        code=source.replace('if __name__ == "__main__":',inject+'\nif __name__ == "__main__":')
        # AppTest uses a temporary script; set artifact paths explicitly in memory only.
        code=code.replace('BASE_DIR = Path(__file__).resolve().parent',f'BASE_DIR = Path({str(base)!r})')
        obj=AppTest.from_string(code,default_timeout=30).run()
        return obj
    normal=at()
    def startup(): require(not normal.exception, str(normal.exception)); require(len(normal.tabs)==3); return '3 tabs, no exception'
    check('R01','Startup',startup)
    check('R02','19 widgets / no duration',lambda: require(len(normal.number_input)+len(normal.selectbox)==19 and not any(w.key=='in_duration' for w in list(normal.number_input)+list(normal.selectbox))))
    check('R03','Pipeline input schema',lambda: require(list(model.feature_names_in_)==cols and len(cols)==19 and 'duration' not in cols))
    learned=app.categories_from_pipeline(model)
    legacy_ok=len(learned)==10 and all(set(app.get_spec(c,learned)['options'])==set(learned[c]) for c in learned)
    (OUT/'R04_V2_legacy.json').write_text(json.dumps(dict(status='PASS' if legacy_ok else 'FAIL',criterion='UI categories equal learned encoder categories; superseded by V3 raw-data coverage'),indent=2),encoding='utf-8')
    check('R04','SCHEMA / raw data / UI category coverage (V3)',lambda: require(len(learned)==10 and all(set(app.get_spec(c,learned)['options'])==set(app.SCHEMA[c]['options'])==set(data[c].unique()) and set(learned[c])<=set(app.SCHEMA[c]['options']) for c in learned)))
    def raw_values():
        normal.button[0].click().run()
        require(not normal.exception,str(normal.exception))
        raw=normal.dataframe[0].value
        require(list(raw.columns)==cols)
        for w in list(normal.number_input)+list(normal.selectbox): require(raw.iloc[0][w.key[3:]]==w.value,w.key)
        return 'All 19 raw values preserved'
    check('R05','Raw dataframe / original values',raw_values)
    def defaults():
        raw=normal.dataframe[0].value; p=app.class1_proba(model,raw)
        require(normal.metric[0].value==('YES' if p>=t else 'NO')); require(normal.metric[1].value==f'{p:.4f}'); return p
    check('R06','Default prediction',defaults)
    probabilities=np.array([app.class1_proba(model,X.iloc[[i]]) for i in range(20)])
    reference=model.predict_proba(X)[:,list(model.classes_).index(1)]
    check('R07','20 real probabilities',lambda: require(np.allclose(probabilities,reference,rtol=0,atol=1e-14)))
    def sample_ui():
        unavailable=[]; submitted=0
        for i in range(20):
            unsupported={c:str(X.iloc[i][c]) for c in learned if str(X.iloc[i][c]) not in app.get_spec(c,learned)['options']}
            if unsupported:
                unavailable.append({'row_id':ids[i],'unavailable':unsupported})
                continue
            for c in cols:
                value=X.iloc[i][c]
                if c in learned: normal.selectbox(key='in_'+c).set_value(str(value))
                else: normal.number_input(key='in_'+c).set_value(int(value) if app.SCHEMA[c]['type']=='int' else float(value))
            normal.button[0].click().run()
            require(not normal.exception,str(normal.exception))
            require(normal.metric[0].value==('YES' if probabilities[i]>=t else 'NO'),str(ids[i]))
            require(normal.metric[1].value==f'{probabilities[i]:.4f}',str(ids[i]))
            raw=normal.dataframe[0].value
            pd.testing.assert_frame_equal(raw.reset_index(drop=True),X.iloc[[i]].reset_index(drop=True),check_dtype=False)
            submitted+=1
        (OUT/f'{folder}_sample_ui.json').write_text(json.dumps(dict(submitted=submitted,unavailable=unavailable),indent=2),encoding='utf-8')
        require(not unavailable,f'{submitted}/20 form submissions match; unavailable valid raw categories: {unavailable}')
        return '20/20 form submissions; raw values, labels and displayed probability match'
    check('R08','20 real samples through UI form',sample_ui)
    class Fake:
        classes_=np.array([1,0])
        def predict_proba(self,X): return np.array([[.73,.27]])
        def predict(self,X): raise AssertionError('predict must not be called')
    check('R09','Positive class index reversed',lambda: require(app.class1_proba(Fake(),X)==.73))
    def boundary(p,expected):
        a=at(f'class1_proba = lambda *a, **kw: {p!r}')
        a.button[0].click().run(); require(not a.exception,str(a.exception)); require(a.metric[0].value==expected)
    check('R10','Threshold immediately below => NO',lambda: boundary(float(np.nextafter(t,-np.inf)),'NO'))
    check('R11','Threshold equal => YES',lambda: boundary(t,'YES'))
    check('R12','Threshold immediately above => YES',lambda: boundary(float(np.nextafter(t,np.inf)),'YES'))
    def guard(inject,text):
        with patch.object(joblib,'load',wraps=joblib.load) as spy:
            a=at(inject)
            require(spy.call_count==0,f'joblib.load called {spy.call_count} times'); require(not a.exception,str(a.exception))
            require(len(a.button)==0 and any(text in e.value for e in a.error),str(a.error))
        return 'Stopped with error; joblib.load calls=0; no prediction form'
    corrupt=OUT/'corrupted-model-fixture.joblib'
    corrupt.write_bytes(b'QA deliberately invalid model fixture; not an official model')
    check('R13','SHA mismatch blocks before load',lambda: guard(f"MODEL_PATH = Path({str(corrupt)!r})",'SHA-256'))
    check('R14','Wrong sklearn blocks before load',lambda: guard("sklearn.__version__ = '0.0.qa'",'scikit-learn'))
    sklearn.__version__='1.6.1'
    check('R15','Missing SHA blocks before load',lambda: guard("_original_info=load_info()\n_original_info.pop('model_sha256',None)\nload_info=lambda: _original_info",'model_sha256'))
    check('R16','Missing model stops',lambda: guard("MODEL_PATH = BASE_DIR/'missing-model.joblib'",'Không tìm thấy'))
    check('R17','Missing metadata stops',lambda: guard("INFO_PATH = BASE_DIR/'missing-info.json'",'Không tìm thấy'))
    def missing_results():
        a=at("TEST_RESULTS_PATH=BASE_DIR/'missing-results.csv'"); require(not a.exception); require(any('Không tìm thấy' in w.value for w in a.warning)); require(len(a.button)==1)
    check('R18','Missing results warns; prediction available',missing_results)
    def duration():
        a=at("_i=load_info()\n_i['input_columns']=_i['input_columns']+['duration']\nload_info=lambda:_i")
        require(not a.exception); require(any('duration' in e.value for e in a.error)); require(not a.button)
    check('R19','Duration metadata rejected',duration)
    def threshold_warning():
        a=at("_i=load_info()\n_i['threshold']=0.99\nload_info=lambda:_i"); require(any('Ngưỡng' in w.value for w in a.warning)); a.button[0].click().run(); require(a.metric[2].value==f'{t:.6f}')
    check('R20','Metadata threshold mismatch retains locked threshold',threshold_warning)
    check('R21','README Windows commands and pinned runtime',lambda: require(all(x in (base/'README.md').read_text(encoding='utf-8') for x in ['python -m venv .venv','-m pip install -r requirements.txt','-m streamlit run app.py','1.68.0'])))
    check('R22','test_evaluated explained in both tabs',lambda: require(sum('test_evaluated' in w.value and 'locked_before_test' in w.value for w in normal.info)==2))
    check('R23','19 Vietnamese labels and help',lambda: require(len(app.LABELS)==19 and all(w.label!=w.key[3:] and bool(w.help) for w in list(normal.number_input)+list(normal.selectbox))))
    check('R24','Vietnamese categories retain originals',lambda: require(all(set(app.VALUE_LABELS[c])>=set(opts) for c,opts in learned.items()) and all(w.value in learned[w.key[3:]] for w in normal.selectbox)))
    check('R25','Streamlit pinned to 1.68.0',lambda: require('streamlit==1.68.0' in (base/'requirements.txt').read_text()))
    def official():
        baseline=json.loads((ROOT/'qa/artifact_baseline.json').read_text(encoding='utf-8'))
        for record in baseline:
            current=hashlib.sha256((ROOT/record['path']).read_bytes()).hexdigest()
            require(current==record['checkout_sha256'],record['path'])
        require(hashlib.sha256((ROOT/'models/Group_final_model.joblib').read_bytes()).hexdigest()==info['model_sha256'])
        require(hashlib.sha256((ROOT/'data/bank-additional-full.csv').read_bytes()).hexdigest()==info['data_sha256'])
        return f"All {len(baseline)} protected artifacts equal official checkout baseline"
    check('R26','Official artifacts / data hashes',official)
    r=pd.read_csv(base/'results/Group_final_test_results.csv').iloc[0]
    def displayed():
        metrics={m.label:m.value for m in normal.metric}
        for label,k in [('AP','ap'),('ROC-AUC','roc_auc'),('Accuracy','accuracy'),('Precision','precision'),('Recall','recall'),('F1','f1')]: require(metrics[label]==f'{r[k]:.4f}')
        cm=normal.dataframe[2].value.to_numpy(); require(np.array_equal(cm,np.array([[r.TN,r.FP],[r.FN,r.TP]])))
    check('R27','Displayed six metrics / confusion matrix',displayed)
    def recompute():
        y=test.y.eq('yes').astype(int); p=model.predict_proba(test[cols])[:,list(model.classes_).index(1)]; pred=p>=t
        computed=dict(ap=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred),recall=recall_score(y,pred),f1=f1_score(y,pred))
        computed.update(dict(zip(['TN','FP','FN','TP'],confusion_matrix(y,pred).ravel().tolist())))
        (OUT/f'{folder}_recomputed.json').write_text(json.dumps(computed,indent=2),encoding='utf-8')
        require(len(test)==int(r.samples)); require(all(abs(computed[k]-float(r[k]))<1e-12 for k in computed),str(computed)); return computed
    check('R28','Recompute official held-out test (6179 rows)',recompute)
    def extremes():
        a=at()
        for end in ['min','max']:
            for c,s in app.SCHEMA.items():
                if s['type']!='cat': a.number_input(key='in_'+c).set_value(s[end])
            a.button[0].click().run(); require(not a.exception,str(a.exception)); require(a.metric[0].value in ['YES','NO'])
        return 'All 9 numeric fields at min/max; prediction succeeds'
    check('R29','Numeric bounds and extreme predictions',extremes)
    # Browser responsive is recorded separately by the browser runner.
    RESULTS.append(dict(id='R30',name='Browser responsive / interaction',status='BLOCKED',detail='Manual browser run required for this execution; no automatic PASS from stored evidence'))
    pd.DataFrame({'row_id':ids,'actual':data.loc[ids,'y'].values,'probability':probabilities,'label':np.where(probabilities>=t,'YES','NO')}).to_csv(OUT/f'{folder}_20_samples.csv',index=False,float_format='%.17g')
    X.assign(row_id=ids).to_csv(OUT/'sample_inputs.csv',index=False)
    (OUT/f'{folder}_tests.json').write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2),encoding='utf-8')
    return probabilities

if __name__=='__main__':
    suite()
    expected=pd.read_csv(ROOT/'qa/fixtures/20_expected.csv',float_precision='round_trip')
    actual=pd.read_csv(OUT/'release_20_samples.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(expected.drop(columns='probability'),actual.drop(columns='probability'),check_exact=True)
    deltas=np.abs(expected.probability.to_numpy()-actual.probability.to_numpy())
    require(np.all(deltas<=1e-14),'Historical probabilities differ beyond 1e-14 absolute tolerance')
    (OUT/'historical_deltas.json').write_text(json.dumps(dict(max_abs_delta=float(deltas.max()),absolute_tolerance=1e-14,identical_labels=True,rows=[dict(row_id=int(row),abs_delta=float(delta)) for row,delta in zip(expected.row_id,deltas)]),indent=2),encoding='utf-8')
    print('V3 twenty-sample labels unchanged; historical probability max delta',float(deltas.max()))
    print('R30 remains BLOCKED until a real browser run is recorded for this build')
    sys.exit(1 if any(r['status']=='FAIL' for r in RESULTS) else 2)
