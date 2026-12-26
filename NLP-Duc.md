# Hỏi đáp chuyên cần tiếng Việt • thử nghiệm Local

Chạy tại thư mục gốc. Mô hình của nhánh này dùng Python 3.13, scikit-learn 1.6.1 và NumPy 2.2.5. Sử dụng môi trường riêng và mô hình từ nguồn tin cậy. Nếu phiên bản thư viện khác, huấn luyện lại trong môi trường đích trước khi chạy.

    python demo_nlp_duc.py --train
    python test_nlp_duc.py
    python demo_nlp_duc.py --chat

Lệnh đầu đọc data/intent_dataset.csv và thay models/intent_clf.pkl, sau đó chạy 11 tình huống. Có thể bỏ --train nếu đã có mô hình tương thích. Mỗi chương trình dùng SQLite tạm với 4 sinh viên giả lập. Hạn 48 giờ chỉ dùng để kiểm thử.

## Huấn luyện và truy xuất

Bộ 2.050 mẫu ban đầu cộng 18 câu cũ và 144 cặp mới từ nlp_examples.py sau lọc trùng cho 2.356 dòng, 13 nhãn. Hai bản có dấu và bỏ dấu thường trùng vector sau chuẩn hóa. Chúng tăng trọng số ví dụ và không phải hai ý độc lập. Bộ phân loại ghép TF-IDF từ và ký tự với Logistic Regression.

duc_nlp.py tách người / buổi, có mặt / vắng, ít / nhiều. Ví dụ “Lần học nào có ít bạn đến nhất?” trả về ngày 03/10/2026, có mặt 2/4 SV, thay vì tên sinh viên. Khi bằng nhau, liệt kê các buổi đồng hạng. Phần quy chế dùng 11 nhóm đặc trưng thủ công với BM25 và TF-IDF, không dùng Transformer.

## Kiểm thử cục bộ

- 74 lượt so sánh gồm 37 câu và bản không dấu. Kiểm tra nhãn, ngày hoặc MSSV, chiều so sánh, số lượng và nội dung đối chiếu.
- 9 kiểm tra thêm về quyền, hỏi lại, quy chế, ngữ cảnh và đồng hạng.
- kiem-tra-cuoi.csv giữ kết quả lịch sử 36/40 và 38/40 của hai bản trước. Chạy lại 40 lượt đó trên bản này, riêng ML tăng từ 34 lên 36 lượt đúng, kết hợp luật đạt 40. Bộ này đã dùng để sửa lỗi nên chỉ đo hồi quy, không ước lượng độ chính xác trên câu mới.

Chưa đánh giá lại F1 toàn bộ 13 nhãn, Gemini hoặc Render.
