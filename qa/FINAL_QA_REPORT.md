# Nghiệm thu cuối — Bank Marketing v1.0.0

Ngày: 15/12/2026 (Asia/Saigon). **ĐẠT — sẵn sàng bàn giao gói sản phẩm trong phạm vi đã kiểm thử.**

## Nguồn tích hợp và phạm vi

- Nền thực nghiệm: `aee90d24aadd32d8b62b817503abb8b7b1ea4332` của tong-hop.
- Nguồn app: `e7b6b45ee05c36a51b59d6ce43cc98f90eb806d5` của minh-dang.
- Nhánh local: `release/v1.0.0`. Không merge nhánh cá nhân, không push/merge GitHub.
- Commit tích hợp local được tạo sau nghiệm thu; SHA commit/tag cuối và SHA/dung lượng ZIP được ghi trong biên bản `FINAL_RELEASE_INFO.json` đi kèm bên ngoài ZIP, để không nhúng vòng tự tham chiếu SHA vào chính commit đó.
- Huy, Đạt, Đăng là tên nhóm đã được người dùng và notebook xác nhận; không suy đoán thêm họ tên, mã sinh viên hoặc yêu cầu giảng viên.

## Kết quả

Bộ V3: **30 PASS / 0 FAIL / 0 BLOCKED**. Toàn bộ ca nghiệm thu và kiểm tra mở rộng: **54 PASS / 0 FAIL / 0 BLOCKED**. Xem FINAL_QA_TEST_CASES.csv; 50 artifact được đối chiếu riêng trong ARTIFACT_INTEGRITY.csv.

- Đúng 20 mẫu V3, đúng row_id, thứ tự và 19 giá trị thô; có row_id 37984/40648, month=sep. AppTest ghi raw DataFrame và xác suất thực tại predict_proba; Chrome submit đủ 20 mẫu và so nhãn/xác suất hiển thị.
- 10 trường phân loại, 53 giá trị đều khớp distinct của toàn bộ dữ liệu; chọn và submit từng giá trị, không thêm jan/feb.
- Threshold dưới/bằng/trên: NO/YES/YES; thử đảo classes_ để chọn đúng lớp 1.
- Tính lại inference trên 6.179 mẫu test và đối chiếu cả Group_test_predictions.csv, sáu chỉ số và ma trận. Không fit/train hoặc lựa chọn lại ngưỡng.
- Sáu sửa lỗi V2 giữ đạt: SHA/version dừng trước load (spy=0), README, giải thích test_evaluated, 19 nhãn Việt/raw pipeline, Streamlit 1.68.0.
- Chrome tại 1440×1000, 768×844, 390×844, 360×844: đủ 19 trường, dự đoán/chuyển tab được, không tràn ngang toàn trang, không pageerror. Viewport giả lập, không phải điện thoại thật.

## Khác biệt tiêu chí và sai số số học

**R04 cũ của V2 vẫn được giữ FAIL riêng** trong R04_V2_LEGACY.json: đòi UI options bằng encoder categories sẽ loại sep. R04 V3 được thực chạy theo SCHEMA = dữ liệu gốc = UI, encoder là tập con; không âm thầm sửa log cũ. R21 đọc hướng dẫn Windows hiện hành và kiểm tra lệnh đã chạy trong môi trường mới; không giữ điều kiện chuỗi py launcher khi README sử dụng python 3.12 trên PATH.

So V3 (SciPy 1.18.1), môi trường release giữ **SciPy 1.16.3** theo tong-hop. Max |ΔP| lịch sử = **5.5511151231257827e-17**, nhỏ hơn sai số tuyệt đối **1e-14**; nhãn/giá trị hiển thị 4 chữ số không đổi. Các logits tính theo batch giống nhau khi so hai runtime, có khác biệt chữ số cuối ở xác suất; giữ log ban đầu của kiểm tra exact-float bị fail và kết quả đo lại ở hồ sơ QA local. Trong cùng môi trường release, xác suất inference UI và pipeline trực tiếp bằng nhau đầy đủ; không gọi là bằng tuyệt đối với V3.

## File thay đổi và bảo toàn

Thêm app.py có nguồn từ V3 và hardening lỗi artifact; hoàn thiện README.md, requirements.txt, requirements-lock.txt, .gitignore và qa/. Không đổi giao diện hợp lệ hoặc hành vi nghiệp vụ. Toàn bộ data/, models/, notebooks/, results/ từ tong-hop được bảo vệ trước/sau; không di chuyển hoặc xóa file thực nghiệm cá nhân. Model, metadata, notebook, threshold, validation/test và các kết quả phụ giữ nguyên. Gói nộp giữ các file này để đối chiếu, không chỉ model cuối.

Model SHA-256: `140bc8cdb10c04eabaf6f6e4261692e5721ba4e515f7785e77e4ec75121897ac`. Dataset: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`. JSON/CSV có thể khác Git blob ở LF/CRLF của Windows; CSV integrity ghi riêng hash blob và hash checkout. Mọi file phát hành phải khớp hash checkout trước tích hợp.

## Lỗi phát hiện và đã xử lý

Tái hiện trước sửa và xác minh sau sửa: JSON metadata lỗi cú pháp, bảng test rỗng/thiếu cột, positive_label không tồn tại. Đã bổ sung thông báo có kiểm soát; metadata không hợp lệ dừng, CSV test lỗi vẫn cho dự đoán bằng model hợp lệ. Kiểm tra thêm metadata không phải dict, thiếu/trùng input_columns, threshold sai, số liệu CSV không hữu hạn và lỗi load model: H01–H10 đều chạy thực. Không sửa artifact để làm các ca lỗi đạt.

## Môi trường sạch và hướng dẫn

Python 3.12.14, Windows; scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, joblib 1.6.0, Streamlit 1.68.0, matplotlib 3.10.0, seaborn 0.13.2. Môi trường mới không kế thừa site-packages. pip check, import/model load, cú pháp, inference và server thực đã chạy. Lệnh README được chạy với Python 3.12 trên PATH riêng của tiến trình test; không đổi PATH hệ thống/ExecutionPolicy/Codex. Cài bằng pip từ wheel HTTPS đã kiểm tra SHA-256 PyPI qua PIP_FIND_LINKS/PIP_NO_INDEX riêng của tiến trình; không tuyên bố thử lại đường truyền pip tải wheel lớn từ Internet.

## Notebook và giới hạn xác minh

Notebook tổng hợp và notebook cá nhân giữ nguyên SHA. Toàn bộ code cell được parse/compile; cell môi trường và dữ liệu 2/3 của notebook tổng hợp được thực thi với workspace tạm chuyển hướng trong bộ nhớ. Chia tập, hash dữ liệu, 19 cột được kiểm tra. Đã đối chiếu import, đầu ra lưu, đường dẫn, cell ghi file/huấn luyện và quan hệ giữa các phần. Không thực thi Run all, fit/GridSearchCV, cell ghi model/kết quả chính thức hoặc export Colab. Notebook gốc sử dụng /content/ và phần mở đầu còn trạng thái cũ; README giải thích phần kết luận/khóa model/test cuối notebook là kết quả cuối. Không coi giới hạn không chạy lại huấn luyện là PASS cho full Run all. Chưa kiểm chứng trực tiếp runtime/UI Colab, Safari/iOS, điện thoại thật hoặc triển khai cloud. Các mục này ngoài phạm vi nghiệm thu app Windows và không bị tự đánh dấu PASS.

## Đóng gói và bằng chứng

Gói đã được giải nén, tạo môi trường mới, cài requirements và chạy inference/AppTest/trình duyệt từ chính thư mục giải nén. ZIP/CRC, danh sách entry và SHA toàn bộ artifact đã kiểm tra. Không phụ thuộc .git hoặc checkout gốc. Gói chính thức được tạo từ cùng runtime files đã kiểm thử; bằng chứng giải nén cuối và biên bản SHA/dung lượng được lưu ngoài ZIP.

Bằng chứng gọn trong qa/: FINAL_QA_TEST_CASES.csv, FINAL_QA_ENVIRONMENT.json, ARTIFACT_INTEGRITY.csv, V3_ACCEPTANCE_RESULTS.json, BROWSER_VERIFICATION.json, NOTEBOOK_VERIFICATION.json, R04_V2_LEGACY.json và fixtures/. Logs dài, cache, đường dẫn máy, file lỗi fixture và wheel/venv chỉ giữ trong hồ sơ QA local ngoài gói. Chạy qa/run_checks.py độc lập sẽ để R30 BLOCKED cho tới khi có browser run mới, không dùng báo cáo lưu để tự PASS.

## Việc còn lại và phát hành

Sẵn sàng nộp giảng viên theo phạm vi đã kiểm thử; cần giữ README và lưu ý giới hạn mô hình khi bàn giao.

Chưa thực hiện: push nhánh release, mở PR thực trên GitHub, merge vào tong-hop/main, push tag hoặc triển khai công khai. Đã chuẩn bị nội dung PR/checklist; các thao tác GitHub này chờ người dùng xác nhận nghiệm thu cuối. Không tạo Word/slide vì không thuộc yêu cầu.
