# Nội dung PR chuẩn bị (chưa gửi GitHub)

## release/v1.0.0 → tong-hop

**Tiêu đề:** Hoàn thiện sản phẩm Bank Marketing v1.0.0 và nghiệm thu bàn giao

Tích hợp chọn lọc app V3 e7b6b45 trên nền thực nghiệm aee90d24. Giữ nguyên dữ liệu, split, notebook, model, metadata, ngưỡng và kết quả; bổ sung xử lý artifact lỗi có kiểm soát, README đầy đủ, môi trường khóa phiên bản và bộ kiểm thử/biên bản bàn giao.

Validation: xem FINAL_QA_REPORT.md, FINAL_QA_TEST_CASES.csv và ARTIFACT_INTEGRITY.csv. Phân biệt R04 legacy V2 với tiêu chí V3; so xác suất lịch sử với tolerance tuyệt đối 1e-14 do giữ SciPy chính thức 1.16.3. Không huấn luyện lại. Notebook kiểm tra tĩnh/setup/data và inference; không tuyên bố chạy lại toàn bộ huấn luyện hoặc live Colab.

Trước khi gửi: người dùng xác nhận kết quả cuối, xem SHA commit/tag local và ZIP receipt; push nhánh release rồi mở PR vào tong-hop. Không dùng merge nguyên nhánh cá nhân hoặc force push. Sau khi tong-hop được nghiệm thu, chuẩn bị PR tong-hop → main, kiểm tra artifact/ứng dụng một lần trên commit đích rồi mới phát hành tag.

## tong-hop → main (sau PR trên)

**Tiêu đề:** Phát hành sản phẩm Bank Marketing v1.0.0 đã nghiệm thu

Đưa phiên bản tổng hợp đã kiểm chứng vào main, kèm báo cáo QA và artifact bất biến. Chưa xác định SHA đích vì PR đầu chưa được mở/merge; không khẳng định nghiệm thu một commit chưa tồn tại.
