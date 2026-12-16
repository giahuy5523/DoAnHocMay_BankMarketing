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

# Phiên bản scikit-learn đã dùng để lưu và kiểm thử mô hình.
REQUIRED_SKLEARN_VERSION = "1.6.1"

# Tên hiển thị tiếng Việt cho 19 trường nhập liệu.
# Chỉ đổi nhãn trên giao diện; tên cột và giá trị đưa vào pipeline giữ nguyên.
LABELS = {
    "age": ("Tuổi", "Tuổi của khách hàng."),
    "job": ("Nghề nghiệp", "Loại công việc của khách hàng."),
    "marital": ("Tình trạng hôn nhân", "divorced bao gồm cả ly hôn và góa."),
    "education": ("Trình độ học vấn", "Trình độ học vấn cao nhất."),
    "default": ("Có nợ xấu (vỡ nợ tín dụng)", "Khách hàng có khoản tín dụng bị vỡ nợ hay không."),
    "housing": ("Có vay mua nhà", "Khách hàng có khoản vay mua nhà hay không."),
    "loan": ("Có vay cá nhân", "Khách hàng có khoản vay cá nhân hay không."),
    "contact": ("Hình thức liên lạc", "Loại điện thoại dùng để liên lạc."),
    "month": ("Tháng liên hệ gần nhất", "Tháng của lần liên hệ gần nhất. Dữ liệu gốc chỉ có từ tháng 3 đến tháng 12."),
    "day_of_week": ("Thứ liên hệ gần nhất", "Ngày trong tuần của lần liên hệ gần nhất."),
    "campaign": ("Số lần liên hệ trong chiến dịch này", "Tính cả lần liên hệ gần nhất."),
    "pdays": ("Số ngày từ lần liên hệ chiến dịch trước", "999 nghĩa là chưa từng được liên hệ trước đó."),
    "previous": ("Số lần liên hệ trước chiến dịch này", "Số lần liên hệ khách hàng trước chiến dịch hiện tại."),
    "poutcome": ("Kết quả chiến dịch trước", "Kết quả của chiến dịch marketing trước."),
    "emp.var.rate": ("Tỷ lệ biến động việc làm", "Chỉ số theo quý."),
    "cons.price.idx": ("Chỉ số giá tiêu dùng (CPI)", "Chỉ số theo tháng."),
    "cons.conf.idx": ("Chỉ số niềm tin người tiêu dùng", "Chỉ số theo tháng."),
    "euribor3m": ("Lãi suất Euribor 3 tháng", "Chỉ số theo ngày."),
    "nr.employed": ("Số người có việc làm (nghìn người)", "Chỉ số theo quý."),
}

# Nghĩa tiếng Việt của giá trị phân loại. Giá trị đưa vào pipeline vẫn là giá trị gốc.
VALUE_LABELS = {
    "job": {"admin.": "Hành chính", "blue-collar": "Lao động phổ thông", "entrepreneur": "Chủ doanh nghiệp",
            "housemaid": "Giúp việc", "management": "Quản lý", "retired": "Nghỉ hưu",
            "self-employed": "Tự kinh doanh", "services": "Dịch vụ", "student": "Sinh viên",
            "technician": "Kỹ thuật viên", "unemployed": "Thất nghiệp", "unknown": "Không rõ"},
    "marital": {"divorced": "Ly hôn/Góa", "married": "Đã kết hôn", "single": "Độc thân", "unknown": "Không rõ"},
    "education": {"basic.4y": "Tiểu học (4 năm)", "basic.6y": "Tiểu học (6 năm)", "basic.9y": "THCS (9 năm)",
                  "high.school": "THPT", "illiterate": "Mù chữ", "professional.course": "Trung cấp nghề",
                  "university.degree": "Đại học", "unknown": "Không rõ"},
    "default": {"no": "Không", "yes": "Có", "unknown": "Không rõ"},
    "housing": {"no": "Không", "yes": "Có", "unknown": "Không rõ"},
    "loan": {"no": "Không", "yes": "Có", "unknown": "Không rõ"},
    "contact": {"cellular": "Di động", "telephone": "Điện thoại bàn"},
    "month": {"mar": "Tháng 3", "apr": "Tháng 4", "may": "Tháng 5", "jun": "Tháng 6", "jul": "Tháng 7",
              "aug": "Tháng 8", "sep": "Tháng 9", "oct": "Tháng 10", "nov": "Tháng 11", "dec": "Tháng 12"},
    "day_of_week": {"mon": "Thứ Hai", "tue": "Thứ Ba", "wed": "Thứ Tư", "thu": "Thứ Năm", "fri": "Thứ Sáu"},
    "poutcome": {"failure": "Thất bại", "nonexistent": "Chưa từng tham gia", "success": "Thành công"},
}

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


TEST_EVALUATED_NOTE = (
    "**Về `test_evaluated: false`:** đây là trạng thái được ghi tại thời điểm khóa mô hình "
    "(`status: locked_before_test`), tức là mô hình, ngưỡng và metadata đã được chốt **trước khi** "
    "đánh giá trên tập test. Việc đánh giá test được thực hiện sau đó và kết quả nằm ở tab "
    "\"Kết quả thực nghiệm (test)\". File JSON gốc được giữ nguyên để đảm bảo tính toàn vẹn, "
    "nên giá trị này không được cập nhật."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    with open(INFO_PATH, "r", encoding="utf-8-sig") as f:
        return json.load(f)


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
    """Danh sách lựa chọn của biến phân loại lấy theo SCHEMA (đủ giá trị của dữ liệu gốc).

    Không lọc theo các giá trị encoder đã học: tập train chia theo thời gian nên không có
    tháng 9 (sep), nếu lọc thì form sẽ mất 'sep'. OneHotEncoder trong pipeline dùng
    handle_unknown='ignore' nên vẫn nhận giá trị chưa học, giống khi đánh giá trên tập test.
    Chỉ dùng giá trị encoder đã học khi SCHEMA không khai báo options cho cột đó.
    """
    spec = dict(SCHEMA.get(name, {}))
    if not spec.get("options") and name in learned:
        spec.update({"type": "cat", "options": learned[name]})
    return spec


def field_label(name):
    """Nhãn hiển thị: tên tiếng Việt kèm tên cột gốc."""
    vi = LABELS.get(name, (name, ""))[0]
    return f"{vi} ({name})"


def field_help(name):
    return LABELS.get(name, (name, ""))[1] or None


def render_input(name, spec):
    t = spec.get("type")
    label, help_text = field_label(name), field_help(name)
    if t == "cat" and spec.get("options"):
        names = VALUE_LABELS.get(name, {})
        # format_func chỉ đổi chữ hiển thị; giá trị trả về vẫn là giá trị gốc.
        return st.selectbox(label, spec["options"], key=f"in_{name}", help=help_text,
                            format_func=lambda v: f"{names[v]} ({v})" if v in names else v)
    if t == "int":
        lo, hi = int(spec["min"]), int(spec["max"])
        return int(st.number_input(label, min_value=lo, max_value=hi, value=int(spec["default"]), step=1, key=f"in_{name}", help=help_text))
    if t == "float":
        lo, hi = float(spec["min"]), float(spec["max"])
        return float(st.number_input(label, min_value=lo, max_value=hi, value=float(spec["default"]), step=0.01, format="%.3f", key=f"in_{name}", help=help_text))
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

    try:
        info = load_info()
    except (OSError, ValueError, UnicodeError):
        st.error("Không thể đọc metadata mô hình. Vui lòng khôi phục file JSON chính thức.")
        st.stop()
    if not isinstance(info, dict):
        st.error("Metadata mô hình phải là một đối tượng JSON. Vui lòng khôi phục file chính thức.")
        st.stop()

    # Kiểm tra môi trường và tính toàn vẹn TRƯỚC khi load mô hình.
    # Không đạt thì dừng ứng dụng, không cho dự đoán.
    if sklearn.__version__ != REQUIRED_SKLEARN_VERSION:
        st.error(
            f"Phiên bản scikit-learn không hợp lệ: đang chạy **{sklearn.__version__}**, "
            f"yêu cầu **{REQUIRED_SKLEARN_VERSION}**. Ứng dụng đã dừng và không load mô hình.\n\n"
            "Cài lại đúng phiên bản bằng lệnh: `pip install -r requirements.txt`"
        )
        st.stop()
    expected_sha = info.get("model_sha256")
    if not expected_sha:
        st.error("Metadata không có `model_sha256`, không thể xác minh file mô hình. Ứng dụng đã dừng và không load mô hình.")
        st.stop()
    actual_sha = file_sha256(MODEL_PATH)
    if actual_sha != expected_sha:
        st.error(
            "SHA-256 của file mô hình không khớp metadata. File có thể đã bị thay đổi hoặc hỏng. "
            "Ứng dụng đã dừng và không load mô hình.\n\n"
            f"- Kỳ vọng: `{expected_sha}`\n- Thực tế: `{actual_sha}`"
        )
        st.stop()

    columns = info.get("input_columns")
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        st.error("Metadata thiếu danh sách input_columns hợp lệ. Ứng dụng đã dừng.")
        st.stop()
    positive_label = info.get("positive_label", 1)

    # Kiểm tra tính nhất quán
    if "duration" in columns:
        st.error("Metadata có chứa 'duration', không hợp lệ. Vui lòng kiểm tra lại.")
        st.stop()
    if len(columns) != 19 or len(set(columns)) != 19 or set(columns) != set(SCHEMA):
        st.error("Metadata phải chứa đúng 19 đặc trưng hợp lệ, không trùng lặp. Ứng dụng đã dừng.")
        st.stop()
    if positive_label != 1:
        st.error("Metadata có positive_label không hợp lệ; mô hình chính thức dùng lớp 1 (yes).")
        st.stop()
    try:
        metadata_threshold = float(info.get("threshold", THRESHOLD))
    except (TypeError, ValueError):
        st.error("Ngưỡng trong metadata không hợp lệ. Vui lòng khôi phục metadata chính thức.")
        st.stop()
    if not 0.0 <= metadata_threshold <= 1.0:
        st.error("Ngưỡng trong metadata phải nằm trong khoảng 0 đến 1.")
        st.stop()
    if abs(metadata_threshold - THRESHOLD) > 1e-12:
        st.warning(f"Ngưỡng trong metadata ({info.get('threshold')}) khác ngưỡng đã chốt ({THRESHOLD}). App dùng ngưỡng đã chốt.")

    try:
        pipeline = load_model()
    except Exception:
        st.error("Không thể load mô hình. Vui lòng khôi phục model chính thức và cài đúng requirements.txt.")
        st.stop()
    if list(getattr(pipeline, "feature_names_in_", [])) != columns or positive_label not in list(getattr(pipeline, "classes_", [])):
        st.error("Mô hình và metadata không khớp tên/thứ tự đặc trưng hoặc nhãn lớp. Ứng dụng đã dừng.")
        st.stop()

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
        if info.get("test_evaluated") is False:
            st.info(TEST_EVALUATED_NOTE)
        with st.expander("Tham số mô hình"):
            st.json(info.get("params", {}))
        with st.expander("Mã băm (SHA-256)"):
            st.code(f"data : {info.get('data_sha256')}\nmodel: {info.get('model_sha256')}")

    # ---------- Kết quả test ----------
    with tab_test:
        if not TEST_RESULTS_PATH.exists():
            st.warning(f"Không tìm thấy `{TEST_RESULTS_PATH}`.")
        else:
            try:
                res = load_test_results()
                required = {"algorithm", "variant", "dataset", "samples", "threshold", "ap", "roc_auc", "accuracy", "precision", "recall", "f1", "TN", "FP", "FN", "TP"}
                if res.empty or not required.issubset(res.columns):
                    raise ValueError("Bảng kết quả thiếu dữ liệu hoặc cột bắt buộc")
                r = res.iloc[0].copy()
                numeric = ["samples", "threshold", "ap", "roc_auc", "accuracy", "precision", "recall", "f1", "TN", "FP", "FN", "TP"]
                r[numeric] = pd.to_numeric(r[numeric], errors="raise")
                if r[numeric].isna().any() or any(not 0 <= float(r[k]) <= 1 for k in ["threshold", "ap", "roc_auc", "accuracy", "precision", "recall", "f1"]) or any(float(r[k]) < 0 or float(r[k]) % 1 for k in ["samples", "TN", "FP", "FN", "TP"]):
                    raise ValueError("Số liệu kết quả không hợp lệ")
            except (OSError, ValueError, TypeError, KeyError, UnicodeError):
                st.warning("Không thể đọc bảng kết quả thực nghiệm hợp lệ. Vui lòng khôi phục file CSV chính thức; chức năng dự đoán vẫn sử dụng mô hình đã xác minh.")
                return
            st.caption(f"{r['algorithm']} ({r['variant']}) · tập {r['dataset']} · {int(r['samples'])} mẫu · ngưỡng {float(r['threshold']):.6f}. Số liệu cố định từ notebook, app không tính lại.")
            m = st.columns(6)
            for col, key, label in zip(m, ["ap", "roc_auc", "accuracy", "precision", "recall", "f1"],
                                       ["AP", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1"]):
                col.metric(label, f"{float(r[key]):.4f}")
            if info.get("test_evaluated") is False:
                st.info(TEST_EVALUATED_NOTE)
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
