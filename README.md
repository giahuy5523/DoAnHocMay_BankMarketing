# DoAnHocMay_BankMarketing

Đồ án Học máy: dự đoán khách hàng đăng ký tiền gửi có kỳ hạn.

## Thành viên và môi trường
- Huy: Logistic Regression, LinearSVC và tổng hợp.
- Đạt: KNN, Naive Bayes, dữ liệu và PCA.
- Đăng: Decision Tree, Random Forest và ứng dụng Streamlit.
- Thực nghiệm trên Google Colab; ứng dụng trên VS Code; quản lý mã nguồn bằng GitHub.

## Bàn giao phần Huy
- Notebook: `notebooks/Huy_LR_SVM.ipynb`.
- Hướng dẫn: `README_Huy.md`.
- Phiên bản thư viện thực nghiệm: `requirements_Huy.txt`.
- Dữ liệu và chỉ số chia tập: `data/`.
- Bảng kết quả và biểu đồ: `results/`.
- Pipeline thực nghiệm và thông tin ngưỡng: `models/`.

## Quy ước
Giữ nguyên thứ tự dữ liệu, chia train/validation/test theo tỷ lệ 70/15/15; loại `duration`; nhãn yes=1, no=0. AP là chỉ số chính. Chỉ đánh giá test sau khi khóa lựa chọn mô hình và ngưỡng.

## Trạng thái
Các pipeline hiện tại là sản phẩm thực nghiệm của Huy, chưa phải mô hình cuối của nhóm. Chưa đánh giá test. Notebook và các file gốc được giữ nguyên; cần chạy lại trong môi trường tương thích trước khi nghiệm thu.
