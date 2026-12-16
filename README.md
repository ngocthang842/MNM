# Hệ thống Điểm danh Thông minh

> Bài tập lớn môn **Xử lý ngôn ngữ tự nhiên** — xây dựng phần mềm **Điểm danh thông minh** cho lớp học từ một tấm ảnh chụp, kết hợp nhận diện khuôn mặt hỗ trợ tự chọn trên điện thoại, theo dõi ngưỡng cấm thi 20%, điểm danh nhanh qua Telegram và trợ lý hỏi đáp tiếng Việt lai (Hybrid RAG).

**Website Demo trực tuyến:** https://diemdanh-ai-mexa.onrender.com/
- Tài khoản Giảng viên (`/teacher`): `admin` / `admin123`
- Tài khoản Sinh viên (`/`): nhập MSSV trong danh sách lớp (mật khẩu mặc định trùng MSSV)
- *(Lưu ý: bản Demo chạy gói Render miễn phí nên lần truy cập đầu sau 15 phút không hoạt động có thể chờ khoảng 30–50 giây để máy chủ khởi động lại.)*

**Nhóm thực hiện:**
- Đặng Ngọc Thắng (`2421050184`)
- Nguyễn Thành Công (`2421050028`)
- Trịnh Hoài Đức (`2421050086`)

---

## 1. Ý tưởng bài toán

Gọi tên đầu giờ cho một lớp 60 sinh viên thường mất 5–10 phút mà vẫn khó tránh tình trạng điểm danh hộ. Thay vì bắt sinh viên quét mã QR (dễ nhờ bạn quét giúp) hay bắt giảng viên tự tìm từng mặt trên ảnh, hệ thống đi theo hướng **đảo ngược quy trình**:

1. **Giảng viên chụp một tấm ảnh cả lớp** và đưa lên hệ thống (từ máy tính hoặc gửi thẳng qua Telegram trên điện thoại).
2. **Hệ thống tự tách toàn bộ khuôn mặt** có trong ảnh và đánh số thứ tự.
3. **Sinh viên quét mã QR trên điện thoại**, đăng nhập bằng MSSV và tự bấm chọn đúng khuôn mặt của mình. Mỗi khung mặt được khoá giao dịch để không thể chọn trùng.
4. Từ **buổi học thứ 2 trở đi**, mô hình nhận diện khuôn mặt học được đặc trưng của từng bạn và tự động **gợi ý 3 khuôn mặt giống nhất**, giúp sinh viên chọn chỉ trong một chạm mà không phải phóng to tìm kiếm giữa hàng chục khuôn mặt nhỏ.
5. **Giảng viên rà soát trực quan, đánh dấu vắng có phép (nếu có) và chốt buổi học.** Mọi dữ liệu hình ảnh từng buổi được lưu lại trên máy giảng viên để đối chiếu khi cần.

Cách làm này giữ con người ở vị trí quyết định cuối cùng (AI chỉ gợi ý, không tự ý chốt điểm danh sai), đồng thời rút ngắn thời gian điểm danh cả lớp xuống còn **1–2 phút**.

---

## 2. Những điểm nổi bật của hệ thống

### Quản lý chuyên cần theo quy chế thực tế (ngưỡng 20%)
- **Phân biệt rõ vắng có phép và không phép:** vắng không phép tính `1,0` buổi, vắng có phép chỉ tính nhẹ `0,5` buổi.
- **Cảnh báo sớm trước khi bị cấm thi:** tỉ lệ vắng $\le 15\%$ là *Đủ điều kiện dự thi*, từ $15\% - 20\%$ chuyển sang mức *Cảnh báo*, vượt $20\%$ là *Bị cấm thi*.
- **Trang riêng cho sinh viên:** hiển thị trực quan số buổi có mặt, tỉ lệ vắng hiện tại và **số buổi quy đổi còn được nghỉ tối đa** để sinh viên tự chủ động điều chỉnh.

### Trợ lý hỏi đáp tiếng Việt hai chế độ
- **⚡ Chế độ Local (chạy hoàn toàn offline):** xử lý câu hỏi có dấu, không dấu và viết tắt của sinh viên (`ct`, `cp`, `kp`, `hq`...), nhớ ngữ cảnh qua nhiều lượt hỏi liên tục, dùng mô hình phân loại ý định tự huấn luyện (13 nhóm câu hỏi) và trích xuất số liệu trực tiếp từ cơ sở dữ liệu nên **không bao giờ bịa số**.
- **🧠 Chế độ Học sâu (Gemini, dành cho giảng viên):** nhận dữ liệu thật đã trích xuất để phân tích xu hướng chuyên cần, dự báo tình huống hoặc soạn tin nhắn nhắc nhở gửi lớp.
- **Kiểm soát chặt phạm vi & quyền riêng tư:** tài khoản sinh viên chỉ dùng chế độ Local, chỉ hỏi được dữ liệu của chính mình và bị chặn khi hỏi thông tin của bạn khác hoặc các nội dung ngoài lề (lịch thi, học phí, điểm số...). Mọi câu trả lời đều kèm hộp **"Trích xuất dữ liệu đối chiếu"**.

### Điểm danh bằng điện thoại qua Telegram & đồng bộ tức thì
- Khi giảng viên quên mang máy tính, chỉ cần mở Telegram gửi ảnh lớp kèm chú thích ngắn (ví dụ: `MNM-01 buổi 5/12`).
- Bot tự động tách ngày, chọn đúng lớp, nhận diện khuôn mặt và trả về đường link cho lớp điểm danh.
- **Đồng bộ thời gian thực:** màn hình web đang mở trên máy chiếu tại lớp tự động nhảy sang đúng lớp, đúng ngày và hiển thị ảnh vừa gửi mà không cần bấm tải lại trang.

---

## 3. Các thành phần mã nguồn mở sử dụng

Dự án được ghép nối từ các công cụ và thư viện mã nguồn mở phổ biến, chạy nhẹ trên CPU của máy tính xách tay thông thường mà không cần card đồ hoạ rời:

- **Nền tảng web & dữ liệu:** Python, FastAPI, Uvicorn, SQLite (chế độ WAL).
- **Thị giác máy tính:** OpenCV DNN với hai mô hình mở từ OpenCV Zoo là **YuNet** (phát hiện khuôn mặt) và **SFace** (trích xuất vector đặc trưng 128 chiều để gợi ý nhận diện).
- **Xử lý ngôn ngữ & học máy:** NumPy, scikit-learn (TF-IDF kết hợp Logistic Regression cho bộ phân loại 13 ý định), Matplotlib (vẽ biểu đồ đánh giá).
- **Kết nối & mở rộng (tuỳ chọn):** Ngrok (tạo link HTTPS cố định cho sinh viên quét QR qua 4G/Wi-Fi), Telegram Bot API, Google Gemini API.

---

## 4. Hướng dẫn chạy nhanh

### Khởi động trên Windows
1. Cài đặt Python (3.10 trở lên) và các thư viện cần thiết:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Bấm đúp file `chay_online.bat` (hoặc chạy `python run_online.py`). Chương trình sẽ tự động bật máy chủ web, khởi động Bot Telegram (nếu đã cấu hình) và mở liên kết HTTPS kèm mã QR để chia sẻ cho lớp.
3. Mở trang giảng viên (`/teacher`), đăng nhập với tài khoản quản trị và đổi mật khẩu ở lần dùng đầu tiên.

### Quy trình sử dụng một buổi học
1. **Chuẩn bị lớp:** vào mục **Data** để tạo lớp và nhập danh sách sinh viên từ tệp Excel (`.xlsx`) hoặc `.csv`. Tài khoản sinh viên mặc định dùng chính MSSV làm tên đăng nhập và mật khẩu lần đầu.
2. **Lấy ảnh lớp:** tải ảnh lên ở tab **Điểm danh** hoặc gửi ảnh qua Bot Telegram kèm ngày học.
3. **Sinh viên tự chọn mặt:** bật **Link & QR Điểm danh** để sinh viên quét mã trên điện thoại, đăng nhập và bấm chọn khuôn mặt của mình.
4. **Chốt buổi:** rà soát nhanh các khung mặt, đánh dấu các trường hợp có phép và bấm **Lưu buổi điểm danh**.

### Huấn luyện lại bộ phân loại câu hỏi của Trợ lý (tuỳ chọn)
Nếu muốn dạy thêm các cách hỏi mới cho chế độ Local, chỉ cần bổ sung câu mẫu vào `data/intent_seed.csv`, cài thêm `scikit-learn` và `matplotlib` rồi chạy:
```powershell
.\.venv\Scripts\python.exe train_intent.py
```

---

## 5. Tài liệu báo cáo & trình bày
Toàn bộ phân tích bài toán, kiến trúc hệ thống, thiết kế trợ lý hỏi đáp tiếng Việt (13 nhóm ý định, Hybrid BM25 + TF-IDF), kết quả huấn luyện và kiểm thử thực tế được trình bày trong báo cáo Word và slide thuyết trình đi kèm gói nộp bài môn **Xử lý ngôn ngữ tự nhiên**.
