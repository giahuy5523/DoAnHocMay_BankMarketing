# DoAnHocMay - Bank Marketing

## Phần việc của Nguyễn Quốc Đạt

Notebook `notebooks/Dat_Data_KNN_NB_PCA.ipynb` thực hiện:
- Kiểm tra nguồn dữ liệu và SHA-256.
- EDA trên tập train.
- Chia train/validation/test theo thứ tự dòng và đối chiếu manifest chung.
- Tiền xử lý dùng chung.
- Thực nghiệm KNN (không chuẩn hóa, chuẩn hóa, PCA 95%, PCA 99%).
- Thực nghiệm Gaussian Naive Bayes.
- TimeSeriesSplit 5 folds; AP là chỉ số chính.
- Đánh giá validation và kiểm tra pipeline `.joblib` trước/sau khi tải lại.

## Cấu trúc kết quả
- `results_dat/`: CSV, bảng và biểu đồ EDA/CV/validation/PCA.
- `models/Dat/`: các pipeline KNN và GaussianNB đã lưu.

## Chạy notebook
1. Mở notebook bằng Google Colab.
2. Đảm bảo dataset ở `data/bank-additional-full.csv`.
3. Đảm bảo manifest chung ở `data/split_manifest.csv`.
4. Chạy lần lượt tất cả cell từ đầu đến cuối.
5. Kiểm tra các dòng `SHA-256 dataset: PASS`, `Đối chiếu split_manifest: PASS`
   và `PASS: Tất cả pipeline dự đoán khớp trước và sau khi tải lại`.

## Quy ước
- Không dùng `duration` làm đặc trưng.
- `yes = 1`, `no = 0`.
- Giữ nguyên thứ tự dòng, giữ `unknown` và `pdays=999`.
- Không đánh giá test trong notebook cá nhân này; Huy chốt mô hình/ngưỡng
  và chủ trì đánh giá test theo phân công nhóm.
