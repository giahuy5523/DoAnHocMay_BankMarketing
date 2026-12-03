# Phần Đăng: Decision Tree và Random Forest

Đồ án Học máy: dự đoán khách hàng đăng ký tiền gửi có kỳ hạn (UCI Bank Marketing).

## Cách chạy trên Google Colab

1. Vào Colab, chọn **Tệp > Tải sổ tay lên**, chọn `notebooks/Dang_DT_RF.ipynb`.
2. Chọn **Thời gian chạy > Chạy tất cả**.
3. Không cần tải dữ liệu lên. Notebook tự lấy `bank-additional-full.csv` và `split_manifest.csv` từ nhánh `gia-huy` của repo nhóm, nên cần có mạng.
4. Chạy xong, trình duyệt tải về `Dang_DT_RF_nop.zip` chứa kết quả, mô hình và file phiên bản thư viện.

Ô đầu tiên cài `scikit-learn==1.6.1`. Nếu Colab yêu cầu khởi động lại phiên, hãy khởi động lại rồi chạy tất cả một lần nữa.

File zip không chứa notebook. Muốn nộp notebook kèm kết quả, chọn **Tệp > Tải xuống > Tải xuống .ipynb**.

## Quy ước

- Bỏ cột `duration`; nhãn `yes = 1`, `no = 0`.
- Chia train/validation/test theo `split_manifest.csv` (70/15/15, giữ thứ tự dòng).
- Tiền xử lý giống notebook của Huy: điền thiếu, chuẩn hóa cột số, mã hóa one-hot cột chữ.
- Tìm siêu tham số trên train bằng `TimeSeriesSplit` 5 fold, chỉ số chính là AP.
- Số cấu hình: Decision Tree 16, Random Forest 12.
- Ngưỡng 0.5 là mặc định, chưa phải ngưỡng cuối.
- **Chưa đánh giá tập test.**

## Cấu trúc bàn giao

| Tệp | Nội dung |
|---|---|
| `notebooks/Dang_DT_RF.ipynb` | Mã nguồn |
| `results/Dang_all_results.csv` | Kết quả train, validation và từng fold, theo cột của `results_template.csv` |
| `results/Dang_dt_gridsearch.csv`, `results/Dang_rf_gridsearch.csv` | Điểm của mọi cấu hình |
| `results/Dang_DT_val_predictions.csv`, `results/Dang_RF_val_predictions.csv` | Dự đoán từng dòng trên validation |
| `results/Dang_dt_confusion_matrix.png`, `results/Dang_rf_confusion_matrix.png` | Ma trận nhầm lẫn |
| `results/Dang_dt_overfitting.png`, `results/Dang_rf_overfitting.png` | AP train và validation theo `max_depth` |
| `results/Dang_decision_tree.png` | 3 tầng đầu của cây |
| `results/Dang_feature_importance.png` | 15 đặc trưng quan trọng nhất của Random Forest |
| `models/Dang_DT_tuned.joblib`, `models/Dang_RF_tuned.joblib` | Pipeline đã tinh chỉnh (gồm tiền xử lý) |
| `requirements_Dang.txt` | Phiên bản thư viện |

## Dùng lại mô hình đã lưu

Cần đúng phiên bản `scikit-learn` ghi trong `requirements_Dang.txt`.

```python
import joblib
import pandas as pd

model = joblib.load('models/Dang_RF_tuned.joblib')
df = pd.read_csv('bank-additional-full.csv', sep=';')
X = df.drop(columns=['y', 'duration'])
score = model.predict_proba(X.head())[:, 1]  # xác suất lớp yes
print(score)
```

## Trạng thái

Các pipeline này là kết quả thực nghiệm, chưa phải mô hình cuối của nhóm. Ứng dụng dự đoán chưa nằm trong phần bàn giao này.

## Tham khảo

- https://www.geeksforgeeks.org/machine-learning/building-and-implementing-decision-tree-classifiers-with-scikit-learn-a-comprehensive-guide/
- https://www.geeksforgeeks.org/dsa/random-forest-classifier-using-scikit-learn/
