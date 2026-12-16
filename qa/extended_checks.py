import hashlib,json,subprocess,sys,traceback
from pathlib import Path
from unittest.mock import patch
import joblib,numpy as np,pandas as pd,streamlit as st
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'evidence';BASE=ROOT.parent
from run_checks import load
app=load(BASE/'app.py');model=joblib.load(BASE/'models/Group_final_model.joblib')
info=json.loads((BASE/'models/Group_final_model_info.json').read_text(encoding='utf-8-sig'))
cols=info['input_columns'];learned=app.categories_from_pipeline(model)
data=pd.read_csv(BASE/'data/bank-additional-full.csv',sep=';')
fixture=pd.read_csv(ROOT/'fixtures/20_samples.csv',float_precision='round_trip')
old=pd.read_csv(ROOT/'fixtures/20_expected.csv',float_precision='round_trip')
results=[]
def test(name,fn):
    try: detail=fn();r=dict(name=name,status='PASS',detail=detail)
    except Exception as e:r=dict(name=name,status='FAIL',detail=f'{type(e).__name__}: {e}');traceback.print_exc()
    results.append(r);print(r,flush=True)
def require(ok,msg):
    if not ok:raise AssertionError(msg)
coverage=[]
def schema_coverage():
    for c,s in app.SCHEMA.items():
        if s['type']!='cat':continue
        raw=set(data[c].astype(str).unique());declared=set(s['options']);ui=set(app.get_spec(c,learned)['options'])
        entry=dict(column=c,raw=sorted(raw),schema=s['options'],ui=app.get_spec(c,learned)['options'],encoder=learned[c],raw_missing_from_schema=sorted(raw-declared),schema_not_in_raw=sorted(declared-raw),raw_missing_from_ui=sorted(raw-ui))
        coverage.append(entry)
        require(raw==declared==ui,f'{c}: {entry}')
        require(set(learned[c])<=ui,f'Encoder values omitted for {c}')
        require(set(app.VALUE_LABELS[c])>=ui,f'Missing Vietnamese values {c}')
    require(len(coverage)==10,'Expected ten categorical columns')
    return dict(columns=10,options=sum(len(x['schema']) for x in coverage),coverage=coverage)
test('S01_SCHEMA_vs_entire_original_data_and_encoder',schema_coverage)
(OUT/'category_coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf-8')
class Recorder:
    def __init__(self,delegate):self.delegate=delegate;self.calls=[]
    def __getattr__(self,name):return getattr(self.delegate,name)
    def predict_proba(self,X):
        p=self.delegate.predict_proba(X);self.calls.append((X.copy(deep=True),p.copy()));return p
    def predict(self,*a,**kw):raise AssertionError('App must not call predict')
recorder=Recorder(model)
st.cache_resource.clear();st.cache_data.clear()
samples=[];category_submissions=[]
with patch.object(joblib,'load',return_value=recorder):
    ui=AppTest.from_file(str(BASE/'app.py'),default_timeout=30).run()
    def real_samples():
        require(not ui.exception,str(ui.exception))
        for i,row in fixture.iterrows():
            for c in cols:
                v=row[c]
                if app.SCHEMA[c]['type']=='cat':ui.selectbox(key='in_'+c).set_value(str(v))
                else:ui.number_input(key='in_'+c).set_value(int(v) if app.SCHEMA[c]['type']=='int' else float(v))
            n=len(recorder.calls);ui.button[0].click().run()
            require(not ui.exception,str(ui.exception));require(len(recorder.calls)==n+1,'One inference per submit')
            actual,proba=recorder.calls[-1]
            target=fixture.loc[[i],cols].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual,target,check_dtype=False,check_exact=True)
            pd.testing.assert_frame_equal(ui.dataframe[0].value,target,check_dtype=False,check_exact=True)
            p=float(proba[0,list(model.classes_).index(1)])
            direct=app.class1_proba(model,target);previous=float(old.iloc[i].probability)
            label='YES' if p>=app.THRESHOLD else 'NO'
            require(p==direct and abs(p-previous)<=1e-14,f'Probability mismatch row {row.row_id}')
            require(ui.metric[0].value==label==old.iloc[i].label,'Label mismatch')
            require(ui.metric[1].value==f'{direct:.4f}','Displayed probability mismatch')
            month=ui.selectbox(key='in_month')
            require('Tháng 9 (sep)' in month.options,'Vietnamese September absent')
            samples.append(dict(row_id=int(row.row_id),month=actual.iloc[0]['month'],display_month=month.format_func(month.value),pipeline_probability=direct,ui_inference_probability=p,v2_probability=previous,ui_display_probability=ui.metric[1].value,ui_label=label,raw_input=actual.to_dict('records')[0],status='PASS'))
        require(len(samples)==20,'Not all twenty samples executed')
        return dict(submitted=20,september_rows=[r['row_id'] for r in samples if r['month']=='sep'],max_abs_delta=max(abs(r['ui_inference_probability']-r['v2_probability']) for r in samples))
    test('S02_exact_V2_20_UI_submissions_intercept_raw_pipeline_input',real_samples)
    def every_category():
        for c,s in app.SCHEMA.items():
            if s['type']!='cat':continue
            for value in s['options']:
                w=ui.selectbox(key='in_'+c)
                display=w.format_func(value)
                require(display in w.options,f'Display absent {c}={value}')
                w.set_value(value);n=len(recorder.calls);ui.button[0].click().run()
                require(not ui.exception,str(ui.exception));require(len(recorder.calls)==n+1,'No inference')
                actual,p=recorder.calls[-1]
                require(actual.iloc[0][c]==value,f'Raw value changed {c}')
                direct=app.class1_proba(model,actual)
                require(float(p[0,list(model.classes_).index(1)])==direct,'Probability changed')
                require(ui.metric[1].value==f'{direct:.4f}','Wrong displayed probability')
                require(ui.metric[0].value==('YES' if direct>=app.THRESHOLD else 'NO'),'Wrong label')
                category_submissions.append(dict(column=c,value=value,display=display,status='PASS'))
        return dict(submissions=len(category_submissions),all_original_values_reachable=True)
    test('S03_every_SCHEMA_categorical_option_through_UI',every_category)
(OUT/'ui_20_samples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'category_submissions.json').write_text(json.dumps(category_submissions,ensure_ascii=False,indent=2),encoding='utf-8')
def artifacts():
    from verify_model import verify
    return verify()
test('S04_official_artifacts_and_locked_threshold',artifacts)
(OUT/'extended_tests.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
if any(r['status']!='PASS' for r in results):sys.exit(1)
