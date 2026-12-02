# ♻️ AI Waste Classification — Hệ thống Phân loại Rác thải Thông minh (16 Lớp + Gemini AI)

Ứng dụng web phân loại rác thải thông minh sử dụng **Deep Learning (MobileNetV2)** nhận diện **16 loại rác chuyên sâu** kết hợp **Google Gemini AI** tư vấn tái chế và bảo vệ môi trường.

## ✨ Tính năng nổi bật

- **Nhận diện 16 loại rác chuyên sâu** (Accuracy **88.87%** trên 2.398 ảnh test):
  - **Kim loại:** Nhôm (`aluminum`), Đồng thau (`brass`), Đồng (`copper`), Sắt (`iron`), Thép (`steel`)
  - **Nhựa:** Nhựa PET (`plastic_pet`), Nhựa HDPE (`plastic_hdpe`), Túi ni-lông (`plastic_bag`)
  - **Giấy & Bìa:** Giấy văn phòng (`paper_office`), Giấy báo (`paper_newspaper`), Bìa các-tông (`cardboard`)
  - **Thủy tinh:** Thủy tinh trong suốt (`glass_clear`), Thủy tinh màu (`glass_colored`)
  - **Khác:** Rác hữu cơ (`organic_food`), Rác điện tử (`e_waste`), Rác thải khác (`trash_other`)
- **Phân loại qua Tải ảnh (Kéo & Thả AJAX)** và **Camera AI trực tiếp** (hỗ trợ chế độ **Auto-Scan** mỗi 3 giây + hiệu ứng quét Laser).
- **Phản hồi giọng nói tiếng Việt** qua `gTTS` và hiển thị **Top-3 xác suất dự đoán**.
- **Hệ sinh thái Sidebar quản lý:**
  - **Thư viện 16 loại rác** kèm hướng dẫn xử lý & phân loại thùng rác.
  - **Lịch sử quét** có tìm kiếm, lọc theo nhóm và **xuất báo cáo CSV/Excel (UTF-8 BOM)**.
  - **Thống kê trực quan** bằng biểu đồ tròn **Chart.js**.
  - **Thước đo Tác động Môi trường** (quy đổi lượng $CO_2$ giảm thiểu, năng lượng điện và cây xanh).
  - **Trợ lý Hỏi đáp Gemini AI** chuyên về tái chế và an toàn rác thải.

## 🚀 Hướng dẫn cài đặt và chạy

1. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Cấu hình Gemini API Key (tùy chọn cho Chatbot):**
   ```powershell
   # Windows PowerShell
   $env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
   ```
   *(Hoặc nhập trực tiếp API Key trên giao diện web ở mục **Hỏi đáp Gemini AI**).*

3. **Chạy ứng dụng:**
   ```bash
   python app.py
   ```
   Mở trình duyệt và truy cập: `http://localhost:5000`
