"""Malformed artifact tests use only in-memory fixtures; no model edits."""
import json
from pathlib import Path
from unittest.mock import patch
import joblib,streamlit as st
from streamlit.testing.v1 import AppTest
BASE=Path(__file__).resolve().parents[1];OUT=BASE/'qa/evidence';OUT.mkdir(exist_ok=True)
src=(BASE/'app.py').read_text(encoding='utf-8-sig').replace('BASE_DIR = Path(__file__).resolve().parent',f'BASE_DIR = Path({str(BASE)!r})')
records=[]
probes=[
('H01','metadata JSON syntax error',"def load_info():\n    raise json.JSONDecodeError('QA invalid JSON','{',1)",'error',False,True),
('H02','empty results CSV',"load_test_results=lambda: pd.DataFrame()",'warning',True,False),
('H03','missing result column',"_r=load_test_results().drop(columns=['ap'])\nload_test_results=lambda:_r",'warning',True,False),
('H04','invalid positive label',"_i=load_info()\n_i['positive_label']=2\nload_info=lambda:_i",'error',False,True),
('H05','metadata is a list',"load_info=lambda: []",'error',False,True),
('H06','missing input columns',"_i=load_info()\n_i.pop('input_columns')\nload_info=lambda:_i",'error',False,True),
('H07','duplicate input columns',"_i=load_info()\n_i['input_columns'][0]=_i['input_columns'][1]\nload_info=lambda:_i",'error',False,True),
('H08','invalid metadata threshold',"_i=load_info()\n_i['threshold']='bad'\nload_info=lambda:_i",'error',False,True),
('H09','nonfinite result metric',"_r=load_test_results()\n_r.loc[0,'ap']=float('nan')\nload_test_results=lambda:_r",'warning',True,False),
('H10','model load failure after valid hash',"def load_model():\n    raise ValueError('QA unreadable model')",'error',False,False),
]
for ident,name,inject,kind,available,before_load in probes:
    st.cache_resource.clear();st.cache_data.clear()
    with patch.object(joblib,'load',wraps=joblib.load) as spy:
        a=AppTest.from_string(src.replace('if __name__ == "__main__":',inject+'\nif __name__ == "__main__":'),default_timeout=30).run()
        ok=not a.exception and bool(getattr(a,kind)) and bool(a.button)==available and (not before_load or spy.call_count==0)
        if available:
            a.button[0].click().run()
            ok=ok and not a.exception and a.metric[0].value in ['YES','NO']
        records.append(dict(id=ident,name=name,status='PASS' if ok else 'FAIL',message=[e.value for e in getattr(a,kind)],load_calls=spy.call_count,stopped_before_load=before_load,prediction_available=available))
(OUT/'hardening_tests.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(records,ensure_ascii=False,indent=2))
raise SystemExit(0 if all(r['status']=='PASS' for r in records) else 1)
