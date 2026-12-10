"""Streamlit app: dự đoán khách hàng đăng ký tiền gửi kỳ hạn (Bank Marketing).

Quy tắc bắt buộc:
- Dùng models/Group_final_model.joblib + models/Group_final_model_info.json.
- Đưa dữ liệu THÔ vào pipeline, không tự chuẩn hóa / mã hóa.
- Xác suất lớp 1 lấy bằng predict_proba.
- Dự đoán "yes" khi xác suất >= THRESHOLD. KHÔNG dùng pipeline.predict().
- Không huấn luyện lại, không đổi ngưỡng.
"""
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "Group_final_model.joblib"
INFO_PATH = BASE_DIR / "models" / "Group_final_model_info.json"
TEST_RESULTS_PATH = BASE_DIR / "results" / "Group_final_test_results.csv"

# Ngưỡng đã chốt của nhóm. Không thay đổi.
THRESHOLD = 0.12835330288319205

# Metadata chỉ có tên cột, nên kiểu dữ liệu và khoảng giá trị lấy từ đây
# (bộ UCI bank-additional-full, đã bỏ duration).
# Với biến phân loại, danh sách giá trị hợp lệ ưu tiên lấy từ encoder trong pipeline.
SCHEMA = {
    "age": {"type": "int", "min": 17, "max": 98, "default": 40},
    "job": {"type": "cat", "options": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"]},
    "marital": {"type": "cat", "options": ["divorced", "married", "single", "unknown"]},
    "education": {"type": "cat", "options": ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate", "professional.course", "university.degree", "unknown"]},
    "default": {"type": "cat", "options": ["no", "yes", "unknown"]},
    "housing": {"type": "cat", "options": ["no", "yes", "unknown"]},
    "loan": {"type": "cat", "options": ["no", "yes", "unknown"]},
    "contact": {"type": "cat", "options": ["cellular", "telephone"]},
    "month": {"type": "cat", "options": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]},
    "day_of_week": {"type": "cat", "options": ["mon", "tue", "wed", "thu", "fri"]},
    "campaign": {"type": "int", "min": 1, "max": 56, "default": 2},
    "pdays": {"type": "int", "min": 0, "max": 999, "default": 999},
    "previous": {"type": "int", "min": 0, "max": 7, "default": 0},
    "poutcome": {"type": "cat", "options": ["failure", "nonexistent", "success"]},
    "emp.var.rate": {"type": "float", "min": -3.4, "max": 1.4, "default": 1.1},
    "cons.price.idx": {"type": "float", "min": 92.2, "max": 94.8, "default": 93.994},
    "cons.conf.idx": {"type": "float", "min": -50.8, "max": -26.9, "default": -36.4},
    "euribor3m": {"type": "float", "min": 0.6, "max": 5.1, "default": 4.857},
    "nr.employed": {"type": "float", "min": 4963.0, "max": 5228.2, "default": 5191.0},
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    with open(INFO_PATH, "r", encoding="utf-8-sig") as f:
        return json.load(f)


@st.cache_data
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@st.cache_data
def load_test_results():
    return pd.read_csv(TEST_RESULTS_PATH, encoding="utf-8-sig")


def categories_from_pipeline(pipeline):
    """Lấy các giá trị biến phân loại mà encoder trong pipeline đã học."""
    found = {}
    try:
        for _, step in getattr(pipeline, "steps", []):
            for _, trans, cols in getattr(step, "transformers_", []):
                if isinstance(cols, str):
                    cols = [cols]
                try:
                    cols = list(cols)
                except TypeError:
                    continue
                parts = [trans] + [s for _, s in getattr(trans, "steps", [])]
                for enc in parts:
                    cats = getattr(enc, "categories_", None)
                    if cats is not None and len(cols) == len(cats):
                        for c, vals in zip(cols, cats):
                            found[str(c)] = [str(v) for v in vals]
    except Exception:
        return {}
    return found


def get_spec(name, learned):
    spec = dict(SCHEMA.get(name, {}))
    if name in learned:
        opts = learned[name]
        ref = SCHEMA.get(name, {}).get("options", [])
        if ref and set(opts) <= set(ref):
            opts = [o for o in ref if o in opts]  # giữ thứ tự dễ đọc (vd: tháng)
        spec.update({"type": "cat", "options": opts})
    return spec


def render_input(name, spec):
    t = spec.get("type")
    if t == "cat" and spec.get("options"):
        return st.selectbox(name, spec["options"], key=f"in_{name}")
    if t == "int":
        lo, hi = int(spec["min"]), int(spec["max"])
        return int(st.number_input(name, min_value=lo, max_value=hi, value=int(spec["default"]), step=1, key=f"in_{name}"))
    if t == "float":
        lo, hi = float(spec["min"]), float(spec["max"])
        return float(st.number_input(name, min_value=lo, max_value=hi, value=float(spec["default"]), step=0.01, format="%.3f", key=f"in_{name}"))
    st.error(f"Chưa có thông tin kiểu dữ liệu cho đặc trưng '{name}'.")
    st.stop()


def class1_proba(pipeline, X, positive_label=1):
    """Xác suất lớp 1 bằng predict_proba (đúng cột theo classes_)."""
    proba = pipeline.predict_proba(X)[0]
    classes = list(pipeline.classes_)
    return float(proba[classes.index(positive_label)])


def main():
    st.set_page_config(page_title="Bank Marketing - Dự đoán", page_icon="🏦", layout="wide")
    st.title("🏦 Dự đoán khách hàng đăng ký tiền gửi kỳ hạn")

    missing = [p for p in (MODEL_PATH, INFO_PATH) if not p.exists()]
    if missing:
        st.error("Không tìm thấy file:\n\n" + "\n\n".join(f"`{p}`" for p in missing))
        st.stop()

    pipeline = load_model()
    info = load_info()
    columns = info["input_columns"]
    positive_label = info.get("positive_label", 1)

    # Kiểm tra tính nhất quán
    if "duration" in columns:
        st.error("Metadata có chứa 'duration', không hợp lệ. Vui lòng kiểm tra lại.")
        st.stop()
    if len(columns) != 19:
        st.warning(f"Metadata có {len(columns)} đặc trưng (kỳ vọng 19).")
    if abs(float(info.get("threshold", THRESHOLD)) - THRESHOLD) > 1e-12:
        st.warning(f"Ngưỡng trong metadata ({info.get('threshold')}) khác ngưỡng đã chốt ({THRESHOLD}). App dùng ngưỡng đã chốt.")
    if info.get("scikit_learn_version") and info["scikit_learn_version"] != sklearn.__version__:
        st.warning(f"scikit-learn đang chạy là {sklearn.__version__}, mô hình được lưu bằng {info['scikit_learn_version']}. Kết quả có thể sai hoặc lỗi.")
    if info.get("model_sha256") and file_sha256(MODEL_PATH) != info["model_sha256"]:
        st.warning("SHA-256 của file mô hình không khớp metadata. File có thể đã bị thay đổi.")

    learned = categories_from_pipeline(pipeline)
    tab_pred, tab_model, tab_test = st.tabs(["Dự đoán", "Thông tin mô hình", "Kết quả thực nghiệm (test)"])

    # ---------- Dự đoán ----------
    with tab_pred:
        values = {}
        with st.form("predict_form"):
            cols = st.columns(3)
            for i, name in enumerate(columns):
                with cols[i % 3]:
                    values[name] = render_input(name, get_spec(name, learned))
            submitted = st.form_submit_button("Dự đoán", type="primary")

        if submitted:
            # Dữ liệu thô, đúng thứ tự cột theo metadata. Không scale/encode ở đây.
            X = pd.DataFrame([values], columns=columns)
            p1 = class1_proba(pipeline, X, positive_label)
            is_yes = p1 >= THRESHOLD

            st.subheader("Kết quả")
            c1, c2, c3 = st.columns(3)
            c1.metric("Dự đoán", "YES" if is_yes else "NO")
            c2.metric("Xác suất lớp 1 (yes)", f"{p1:.4f}")
            c3.metric("Ngưỡng quyết định", f"{THRESHOLD:.6f}")
            st.progress(min(max(p1, 0.0), 1.0))
            if is_yes:
                st.success(f"Xác suất {p1:.4f} ≥ ngưỡng {THRESHOLD:.6f}: dự đoán khách hàng sẽ đăng ký (yes).")
            else:
                st.info(f"Xác suất {p1:.4f} < ngưỡng {THRESHOLD:.6f}: dự đoán khách hàng sẽ không đăng ký (no).")
            with st.expander("Dữ liệu đầu vào đã đưa vào pipeline"):
                st.dataframe(X, hide_index=True)

    # ---------- Thông tin mô hình ----------
    with tab_model:
        st.write(f"**Quy tắc quyết định:** `{info.get('threshold_rule', 'predict_proba >= threshold')}` với ngưỡng `{THRESHOLD}`")
        summary = {k: v for k, v in info.items() if k not in ("input_columns", "params", "data_sha256", "model_sha256")}
        st.dataframe(
            pd.DataFrame({"Thông tin": list(summary.keys()), "Giá trị": [str(v) for v in summary.values()]}),
            hide_index=True,
        )
        st.write(f"**{len(columns)} đặc trưng đầu vào (không có duration):** " + ", ".join(columns))
        with st.expander("Tham số mô hình"):
            st.json(info.get("params", {}))
        with st.expander("Mã băm (SHA-256)"):
            st.code(f"data : {info.get('data_sha256')}\nmodel: {info.get('model_sha256')}")

    # ---------- Kết quả test ----------
    with tab_test:
        if not TEST_RESULTS_PATH.exists():
            st.warning(f"Không tìm thấy `{TEST_RESULTS_PATH}`.")
        else:
            res = load_test_results()
            r = res.iloc[0]
            st.caption(f"{r['algorithm']} ({r['variant']}) · tập {r['dataset']} · {int(r['samples'])} mẫu · ngưỡng {float(r['threshold']):.6f}. Số liệu cố định từ notebook, app không tính lại.")
            m = st.columns(6)
            for col, key, label in zip(m, ["ap", "roc_auc", "accuracy", "precision", "recall", "f1"],
                                       ["AP", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1"]):
                col.metric(label, f"{float(r[key]):.4f}")
            st.write("**Ma trận nhầm lẫn**")
            cm = pd.DataFrame(
                [[int(r["TN"]), int(r["FP"])], [int(r["FN"]), int(r["TP"])]],
                index=["Thực tế: no", "Thực tế: yes"],
                columns=["Dự đoán: no", "Dự đoán: yes"],
            )
            st.dataframe(cm)
            with st.expander("Toàn bộ dòng kết quả"):
                st.dataframe(res, hide_index=True)


if __name__ == "__main__":
    main()