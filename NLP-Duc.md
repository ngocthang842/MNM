# Kiểm tra chuyên cần lớp MNM-01

Chạy tại thư mục gốc. Dùng môi trường tương thích với model của nhóm (scikit-learn 1.9.1). Khi phát hiện cảnh báo lệch phiên bản, rag.py bỏ qua model và dùng luật. Không dùng phiên bản pickle không rõ nguồn.

    python test_chips_duc.py
    python demo_nlp_duc.py
    python test_nlp_duc.py

test_chips_duc.py đọc câu hỏi trực tiếp từ static/index.html và static/student.html, sao lưu SQLite vào thư mục tạm và gọi answer_question ở chế độ local. Mặc định dùng data/diemdanh.db, có thể đặt DIEMDANH_DATA_DIR. Kiểm tra theo ngày chạy, từng mã SV, số buổi, phần trăm, ngưỡng và quyền. Hai lệnh sau dùng lớp giả lập riêng. Hạn 48 giờ chỉ là ví dụ.

## Huấn luyện

Dùng python train_intent.py trong bản làm việc riêng có dữ liệu huấn luyện được phép sử dụng, cài scikit-learn đúng phiên bản và matplotlib. Lệnh sẽ thay model và sinh báo cáo. Không đưa model thử nghiệm lên Git. Demo không ghi model. Đã chuyển 18 mẫu và 144 biến thể sang data/intent_seed.csv. Quy trình chuẩn ẩn tên, sinh biến thể không dấu, đánh giá StratifiedGroupKFold theo câu gốc, lưu metadata. nlp_examples.py chỉ hỗ trợ tạo ví dụ và kiểm thử.

## Đối chiếu ngày 27/12/2026

Bản sao MNM-01 có 59 SV, 5 buổi, 101 lượt có mặt. 6 câu GV và 4 câu SV trên từng hồ sơ đã được kiểm tra ở tầng trả lời, không qua giao diện hay Gemini. Ngày kiểm tra chưa có dữ liệu điểm danh. Buổi mới nhất ngày 09/12 có 2 SV. Ba buổi 23/10, 28/10 và 04/11 cùng có 25 SV. Có 38 SV vượt 20%. DB không có bản ghi nghỉ phép nên kiểm thử riêng trường hợp đồng số buổi vắng thô nhưng khác trọng số.

Bản huấn luyện thử dùng scikit-learn 1.6.1, bỏ bước vẽ biểu đồ vì thiếu matplotlib. 404 câu gốc, 3.095 mẫu, 13 nhãn. Accuracy 83,65%, macro F1 80,47% trên 5 fold. Đây không phải chỉ số của model gốc lưu trên nhánh. Bộ 40 câu đã dùng trong phát triển chỉ để kiểm tra hồi quy.

Khi hỏi theo người hoặc lớp, lấy dữ liệu chuyên cần trước. Câu hỏi chung về công thức và ngưỡng trả cả hai nội dung. Xếp hạng vắng tính 0,5 cho có phép, 1 cho không phép. Hiển thị tối đa 5 tên cùng số người đồng hạng còn lại.
