# Dự đoán khách hàng đăng ký tiền gửi có kỳ hạn — Bank Marketing

**Phiên bản bàn giao: v1.0.0.** Đồ án Học máy của nhóm **Huy, Đạt, Đăng**.

Ứng dụng nhận thông tin khách hàng và chiến dịch liên hệ, trả về xác suất khách hàng đăng ký tiền gửi có kỳ hạn và nhãn YES/NO. Mục tiêu là thực nghiệm các thuật toán phân loại trên cùng dữ liệu, lựa chọn mô hình bằng validation và cung cấp ứng dụng minh họa dùng đúng pipeline đã khóa.

## Dữ liệu và nguồn tham khảo

Dự án dùng **bank-additional-full.csv**, thuộc UCI Bank Marketing: 41.188 dòng, 20 biến đầu vào ban đầu và nhãn `y`, được sắp theo thời gian. Sau khi bỏ `duration`, mô hình nhận **19 đặc trưng**. Không nhầm với biến thể bank-full có 45.211 dòng.

Nguồn: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306). Trích dẫn: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing [Dataset]*. UCI Machine Learning Repository. Dữ liệu được UCI công bố theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Notebook tổng hợp: `notebooks/DoAn_HocMay.ipynb`. Notebook cá nhân và kết quả trung gian được giữ để đối chiếu, không phải các mô hình ứng dụng tự lựa chọn lúc chạy.

## Thực nghiệm và lựa chọn mô hình

Nhóm đã thực nghiệm Logistic Regression, SVM (LinearSVC), KNN, Gaussian Naive Bayes, Decision Tree và Random Forest; có DummyClassifier làm mốc so sánh. Các biến thể và số liệu nằm trong notebook và `results/Group_validation_comparable.csv`.

Giữ nguyên thứ tự dòng, không xáo trộn:

| Tập | Số mẫu | row_id, bắt đầu từ 0 | Số nhãn yes | Tỷ lệ yes |
|---|---:|---|---:|---:|
| Train | 28.831 | 0–28.830 | 1.606 | 5,57% |
| Validation | 6.178 | 28.831–35.008 | 658 | 10,65% |
| Test | 6.179 | 35.009–41.187 | 2.376 | 38,45% |

`data/split_manifest.csv` là mốc đối chiếu việc chia tập. `yes = 1`, `no = 0`. `duration` bị loại vì thời lượng cuộc gọi chưa có tại thời điểm cần dự đoán trước cuộc gọi. Các giá trị `unknown` và `pdays=999` được giữ theo quy ước dữ liệu.

Pipeline chính thức chứa:

- Biến số: điền thiếu bằng median, StandardScaler.
- Biến phân loại: điền thiếu bằng `unknown`, OneHotEncoder với `handle_unknown='ignore'`.
- Logistic Regression **initial**: `C=1`, `penalty='l2'`, `solver='lbfgs'`, `class_weight=None`, `max_iter=3000`, `random_state=42`.

Tiền xử lý được học trên train. Ứng dụng đưa dữ liệu thô, đúng tên và thứ tự 19 cột vào pipeline; không tự scale/encode thêm lần nữa. Mô hình được chọn bằng AP cao nhất trên validation, sau đó chọn ngưỡng bằng F1 trên validation; không lựa chọn lại bằng test.

## Ngưỡng và kết quả chính thức

**Ngưỡng cố định: `0.12835330288319205`.** Lấy xác suất lớp 1 bằng `predict_proba`; nếu xác suất **lớn hơn hoặc bằng** ngưỡng thì YES, còn lại NO. Không thay bằng `pipeline.predict()` hoặc ngưỡng 0,5. Giao diện làm tròn xác suất để hiển thị; phép so sánh dùng số đầy đủ.

| Chỉ số | Validation, ngưỡng đã chọn | Test |
|---|---:|---:|
| AP | 0.20938167775564342 | 0.4465621372060663 |
| ROC-AUC | 0.6649756618651161 | 0.5773177364848414 |
| Accuracy | 0.7620589187439301 | 0.5479851108593623 |
| Precision | 0.21041369472182597 | 0.4435418359057677 |
| Recall | 0.44832826747720367 | 0.6893939393939394 |
| F1 | 0.28640776699029125 | 0.5397923875432526 |

Ma trận test: **TN=1748, FP=2055, FN=738, TP=1638**. Nguồn: `results/Group_final_threshold_validation.csv` (dòng optimized) và `results/Group_final_test_results.csv`.

Không thể kết luận mô hình có độ chính xác cao. Accuracy test khoảng 54,80%, ROC-AUC chỉ khoảng 0,5773 và có nhiều dương tính giả. Tỷ lệ yes thay đổi mạnh giữa các giai đoạn; AP tăng đồng thời với tỷ lệ lớp dương nên không tự chứng minh mô hình tổng quát hóa tốt hơn. ROC-AUC giảm từ validation sang test cho thấy khả năng phân biệt hạn chế. Bộ test là giai đoạn thời gian khác; cần kiểm chứng thêm trước khi áp dụng ngoài phạm vi đồ án. Ngưỡng hiện tại phản ánh lựa chọn thực nghiệm theo F1, không phải tối ưu chi phí kinh doanh.

Metadata có `status: locked_before_test` và `test_evaluated: false`: đó là ảnh chụp trạng thái lúc khóa mô hình/ngưỡng, trước khi đánh giá test. Phần đánh giá được thực hiện sau, kết quả nằm trong CSV và cuối notebook. Không sửa JSON để đổi cờ này. Dòng giới thiệu cũ ở đầu notebook còn nói chưa chốt; các mục chọn mô hình, khóa artifact và đánh giá test ở cuối là kết quả sau cùng.

## Cấu trúc sản phẩm

```text
DoAnHocMay_BankMarketing/
├── app.py
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── data/          # Dữ liệu gốc và split_manifest
├── notebooks/     # DoAn_HocMay.ipynb và notebook cá nhân cần bảo toàn
├── models/        # Group_final_model.joblib, metadata và các model thực nghiệm
├── results/       # Validation, test, dự đoán, phân tích lỗi và kết quả trung gian
└── qa/            # Báo cáo, checklist, kiểm tra và đúng 20 mẫu hồi quy
```

## Cài đặt trên Windows

Môi trường bàn giao được kiểm thử bằng **Python 3.12 trên Windows**. Cài Python 3.12 và chọn thêm Python vào PATH; mở lại PowerShell, kiểm tra:

```powershell
python --version
```

Kết quả phải là Python 3.12.x. Giải nén gói nộp, mở PowerShell tại thư mục `DoAnHocMay_BankMarketing` có `app.py` rồi chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe qa\verify_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Không cần kích hoạt Activate.ps1 hoặc đổi ExecutionPolicy. Truy cập `http://localhost:8501`, nhấn Ctrl+C ở terminal để dừng. Các lần sau chỉ cần chạy lại lệnh Streamlit. Nếu cổng bận:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Cài đặt cần Internet để tải các thư viện. `requirements.txt` giữ các phiên bản đã kiểm thử; `requirements-lock.txt` ràng buộc phụ thuộc gián tiếp cho Windows/Python 3.12. Các pin chính: scikit-learn **1.6.1**, numpy **2.4.6**, pandas **2.2.3**, joblib **1.6.0**, Streamlit **1.68.0**; SciPy **1.16.3**, matplotlib **3.10.0**, seaborn **0.13.2** giữ theo nhánh thực nghiệm. Không thay phiên bản hoặc cài trực tiếp vào Python global để thử sửa lỗi load model.

Nếu `python` không tìm thấy hoặc không phải 3.12, kiểm tra cài đặt/PATH trước khi tạo môi trường. Nếu báo sai SHA hoặc metadata không đọc được, khôi phục file chính thức từ gói nộp, không chỉnh model/JSON. Nếu thiếu bảng kết quả, ứng dụng thông báo và giữ chức năng dự đoán khi model hợp lệ.

## Sử dụng ứng dụng

1. Tab **Dự đoán**: nhập 19 trường; tên Việt đi kèm tên cột gốc, biểu tượng trợ giúp giải thích dữ liệu. Trường số có giới hạn. `pdays=999` nghĩa là chưa được liên hệ ở chiến dịch trước. Danh sách có đủ 53 giá trị phân loại thực tế, gồm **Tháng 9 (sep)**; dữ liệu không có tháng 1/2 nên không thêm hai tháng đó.
2. Bấm **Dự đoán** để xem YES/NO, xác suất lớp 1, ngưỡng và giải thích. Mở mục dữ liệu đầu vào để kiểm tra giá trị thô đã gửi tới pipeline.
3. Tab **Thông tin mô hình**: xem thuật toán, 19 đặc trưng, tham số, ngưỡng và SHA-256.
4. Tab **Kết quả thực nghiệm (test)**: xem số liệu cố định của notebook và ma trận nhầm lẫn. Ứng dụng không huấn luyện hay đánh giá lại test mỗi lần nhập khách hàng.

Trước khi load model, ứng dụng kiểm tra phiên bản scikit-learn và SHA-256, đồng thời kiểm tra cấu trúc metadata. File kết quả lỗi/rỗng được báo bằng thông báo có kiểm soát.

## Notebook và Google Colab

Notebook tổng hợp là bản thực nghiệm được giữ nguyên cùng đầu ra đã lưu. Có thể mở trực tiếp `notebooks/DoAn_HocMay.ipynb` bằng chức năng **Upload notebook** của Colab hoặc chọn repository trong tab GitHub sau khi nhánh release được công bố.

**Đọc kết quả:** xem các mục ở cuối về chọn mô hình, ngưỡng, khóa artifact và test; không cần Run all. Để kiểm tra dự đoán mà không huấn luyện lại, upload ZIP bàn giao vào một runtime Colab riêng, giải nén vào `/content/bankmarketing_submission`, xác định thư mục có `requirements.txt`, cài bằng `%pip install -r <thư_mục_sản_phẩm>/requirements.txt`, khởi động lại runtime nếu Colab yêu cầu, rồi chạy:

```python
# Thay bằng thư mục sản phẩm vừa giải nén trên Colab.
from pathlib import Path
import runpy
product = Path('/content/bankmarketing_submission/DoAnHocMay_BankMarketing')
runpy.run_path(str(product / 'qa' / 'verify_model.py'), run_name='__main__')
```

Script chỉ đọc dữ liệu/model và tính lại inference, không ghi đè artifact. Notebook gốc tự tạo workspace `/content/DoAn_HocMay_TongHop`, tải dữ liệu theo commit cố định và có nhiều cell `.fit`, GridSearchCV, ghi model/kết quả. Nếu nghiên cứu tái lập toàn bộ thực nghiệm, dùng runtime/thư mục riêng và xem kỹ các cell ghi file; không chạy chúng trên bản bàn giao đang bảo vệ. Không sửa đường dẫn trong notebook chính thức chỉ để chạy app Windows.

**Giới hạn xác minh:** đã kiểm tra notebook về cú pháp, phụ thuộc, đường dẫn và phần dữ liệu/inference an toàn; không tuyên bố chạy lại toàn bộ notebook hoặc huấn luyện lại. Chưa kiểm chứng trực tiếp giao diện/runtime Colab hiện hành; môi trường Colab có thể cần giải quyết khác biệt Python và các thư viện cài sẵn. Bản chạy được kiểm chứng cho giảng viên là ứng dụng Windows/Python 3.12 và script kiểm tra chỉ đọc kèm gói.

## Kiểm thử và tính toàn vẹn

```powershell
.\.venv\Scripts\python.exe qa\run_checks.py
```

Script chạy các ca tự động trên AppTest, ghi evidence vào `qa/evidence` và để ca trình duyệt ở trạng thái BLOCKED nếu chưa chạy browser trong phiên đó. Báo cáo nghiệm thu bàn giao có bằng chứng Chrome riêng ở 1440, 768, 390 và 360 px. R04 V2 cũ đòi UI bằng category encoder sẽ bỏ mất sep; kết quả cũ được giữ riêng, tiêu chí V3 kiểm tra đầy đủ SCHEMA/dữ liệu gốc/UI và truyền raw value.

SHA-256 model: `140bc8cdb10c04eabaf6f6e4261692e5721ba4e515f7785e77e4ec75121897ac`.

SHA-256 dataset: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.

Các báo cáo trong `qa/` nêu rõ PASS/FAIL/BLOCKED, môi trường, artifact được bảo toàn và giới hạn kiểm thử. Gói nộp không chứa `.git`, môi trường ảo, token, cache hoặc log hệ thống.
