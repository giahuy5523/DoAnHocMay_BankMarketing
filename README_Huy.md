# Bàn giao phần Gia Huy

## Nội dung
- Logistic Regression và SVM tuyến tính.
- Mô hình đối chứng DummyClassifier.
- Tìm siêu tham số bằng 5 fold TimeSeriesSplit.
- Thực nghiệm trọng số lớp, ngưỡng, PCA.
- Biểu đồ đánh giá và phân tích đặc trưng.

## Cách chạy lại
1. Mở notebook phần Huy trên Google Colab.
2. Kiểm tra phiên bản thư viện trong requirements_Huy.txt.
3. Chạy các ô theo thứ tự từ đầu.
4. Khi được yêu cầu, tải bank-additional-full.csv lên.
5. Giữ nguyên thứ tự dòng và cách chia tập đã thống nhất.

## Cấu trúc
- data/: dữ liệu gốc và chỉ số chia tập.
- results/: bảng kết quả, biểu đồ và kiểm tra tải lại.
- models/: pipeline và Huy_handoff_info.json.

## Quy ước chung
- yes=1, no=0; loại duration khỏi đầu vào.
- Train 70% đầu, validation 15% tiếp theo, test 15% cuối.
- Chỉ fit tiền xử lý trong phần train tương ứng.
- AP là chỉ số chính để tìm siêu tham số.
- Chưa đánh giá test và chưa chọn mô hình cuối của nhóm.

## Ngưỡng thử nghiệm
Ngưỡng LR được ghi đầy đủ trong models/Huy_handoff_info.json.
pipeline.predict() vẫn dùng quy tắc mặc định.
Muốn dùng ngưỡng thử nghiệm phải lấy xác suất lớp yes,
sau đó so sánh với ngưỡng đã lưu.

## Notebook
Notebook .ipynb được bàn giao riêng, không tự nằm trong
ZIP tạo từ thư mục /content/DoAn_HocMay.
