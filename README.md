# DoAnHocMay_BankMarketing

Ứng dụng Streamlit dự đoán khách hàng có đăng ký tiền gửi có kỳ hạn hay không (bộ dữ liệu UCI Bank Marketing, `bank-additional-full`, đã bỏ cột `duration`).

Ứng dụng dùng mô hình cuối của nhóm đã được khóa:

| Thành phần | Giá trị |
|---|---|
| Mô hình | `models/Group_final_model.joblib` (Logistic Regression, pipeline gồm cả tiền xử lý) |
| Metadata | `models/Group_final_model_info.json` |
| Ngưỡng phân loại | `0.12835330288319205` (dự đoán `yes` khi `predict_proba >= ngưỡng`) |
| Kết quả test | `results/Group_final_test_results.csv` |

Ứng dụng không huấn luyện lại, không đổi ngưỡng, không sửa model hay metadata.

## Yêu cầu

- Windows 10 hoặc 11
- **Python 3.11, 3.12 hoặc 3.13** (khuyến nghị 3.12). Không dùng Python 3.10 trở xuống hoặc 3.14 vì không cài được đúng các phiên bản thư viện đã khóa.
- Git (nếu tải mã bằng `git clone`)

Kiểm tra phiên bản Python:

```powershell
py --version
```

## Cài đặt

Mở **PowerShell** và chạy lần lượt:

```powershell
# 1. Tải mã nguồn (hoặc tải ZIP trên GitHub rồi giải nén)
git clone -b minh-dang https://github.com/giahuy5523/DoAnHocMay_BankMarketing.git
cd DoAnHocMay_BankMarketing

# 2. Tạo môi trường ảo bằng Python 3.12
py -3.12 -m venv .venv

# 3. Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# 4. Cài đúng các phiên bản thư viện đã kiểm thử
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu bước 3 báo lỗi *"running scripts is disabled on this system"*, chạy lệnh sau một lần rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Nếu dùng **Command Prompt (cmd)** thay vì PowerShell, bước 3 là:

```bat
.venv\Scripts\activate.bat
```

Các phiên bản trong `requirements.txt`:

| Thư viện | Phiên bản |
|---|---|
| scikit-learn | 1.6.1 |
| pandas | 2.2.3 |
| numpy | 2.4.6 |
| joblib | 1.6.0 |
| streamlit | 1.68.0 |

## Chạy ứng dụng

Trong thư mục dự án, với môi trường ảo đã kích hoạt:

```powershell
streamlit run app.py
```

Trình duyệt sẽ tự mở `http://localhost:8501`. Nếu không tự mở, hãy copy địa chỉ này vào trình duyệt. Nhấn `Ctrl + C` trong cửa sổ PowerShell để tắt ứng dụng.

Những lần chạy sau chỉ cần:

```powershell
cd DoAnHocMay_BankMarketing
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Cách sử dụng

1. Tab **Dự đoán**: nhập 19 thông tin của khách hàng rồi bấm **Dự đoán**. Mỗi trường hiển thị tên tiếng Việt kèm tên cột gốc trong ngoặc, ví dụ `Tuổi (age)`. Dữ liệu đưa vào pipeline vẫn là tên cột và giá trị gốc. Bạn có thể xem lại trong mục *"Dữ liệu đầu vào đã đưa vào pipeline"*.
2. Tab **Thông tin mô hình**: thuật toán, ngưỡng, tham số, mã SHA-256.
3. Tab **Kết quả thực nghiệm (test)**: các chỉ số và ma trận nhầm lẫn trên tập test. Số liệu lấy cố định từ notebook, ứng dụng không tính lại.

Về `test_evaluated: false` trong metadata: đây là trạng thái được ghi lúc khóa mô hình (`status: locked_before_test`), trước khi đánh giá trên tập test. Việc đánh giá test được thực hiện sau đó, kết quả nằm ở tab thứ 3. File JSON gốc được giữ nguyên nên giá trị này không thay đổi.

## Kiểm tra an toàn khi khởi động

Trước khi load mô hình, ứng dụng kiểm tra hai điều kiện. Nếu không đạt, ứng dụng báo lỗi, dừng lại và **không cho dự đoán**:

| Kiểm tra | Khi không đạt |
|---|---|
| Phiên bản scikit-learn phải đúng `1.6.1` | Cài lại bằng `pip install -r requirements.txt` trong môi trường ảo |
| SHA-256 của `Group_final_model.joblib` phải khớp `model_sha256` trong metadata | Tải lại file mô hình gốc từ repo, không dùng file đã bị sửa |

Tự kiểm tra SHA-256 của file mô hình trên Windows:

```powershell
Get-FileHash .\models\Group_final_model.joblib -Algorithm SHA256
```

Kết quả phải là `140BC8CDB10C04EABAF6F6E4261692E5721BA4E515F7785E77E4EC75121897AC`.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `'streamlit' is not recognized...` | Chưa kích hoạt môi trường ảo, hãy chạy `.\.venv\Scripts\Activate.ps1` |
| `py -3.12` báo không tìm thấy | Cài Python 3.12 từ python.org, nhớ tick *Add python.exe to PATH* |
| `pip install` báo không tìm thấy `scikit-learn==1.6.1` | Đang dùng Python không phù hợp, tạo lại `.venv` bằng Python 3.11 đến 3.13 |
| Báo lỗi phiên bản scikit-learn khi mở ứng dụng | Đang chạy ngoài môi trường ảo hoặc đã cài nhầm phiên bản, hãy kích hoạt `.venv` rồi chạy lại `pip install -r requirements.txt` |
| Cổng 8501 đã bị dùng | `streamlit run app.py --server.port 8502` |
