# Thử nghiệm trợ lý điểm danh tiếng Việt

Chạy từ thư mục gốc với scikit-learn 1.6.1 và numpy 2.2.5 trong môi trường thử nghiệm. Dùng bản sao repo vì tùy chọn --train ghi lại models/intent_clf.pkl từ data/intent_dataset.csv và 18 ví dụ bổ sung. Sao lưu mô hình nếu cần. Chạy ứng dụng với cùng phiên bản scikit-learn đã dùng để train.

    python demo_nlp_duc.py --train --chat

Bỏ --train để giữ mô hình có sẵn. Bỏ --chat để chỉ kiểm tra 11 tình huống Local. Dữ liệu SQLite tạm có 4 sinh viên giả lập và 5 buổi học. Hạn 48 giờ chỉ là dữ liệu minh họa cho truy xuất tài liệu theo lớp.

rag.py gọi duc_nlp.py để xử lý câu hỏi thiếu dấu, hỏi lại khi mơ hồ, tách thống kê người và buổi, xếp hạng nguồn bằng 11 chủ đề kết hợp BM25 và TF-IDF. Chưa dùng Transformer. Quy chế mặc định cần cập nhật thủ công khi thay đổi.

kiem-tra-cuoi.csv ghi kết quả phân loại của bản thử cục bộ trên 20 câu và bản bỏ dấu tương ứng. Bản gốc và bản cải tiến đều huấn luyện lại cùng môi trường. Kết quả 36/40 và 38/40 chỉ áp dụng cho bộ câu nhỏ này. Chưa đánh giá lại F1 toàn bộ 13 nhãn hoặc Gemini.
