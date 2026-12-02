# ♻️ KỊCH BẢN THUYẾT TRÌNH & BÁO CÁO CHI TIẾT ĐỒ ÁN AI
## ĐỀ TÀI: HỆ THỐNG PHÂN LOẠI RÁC THẢI THÔNG MINH ĐA PHƯƠNG THỨC TÍCH HỢP DEEP LEARNING (16 LỚP) & GOOGLE GEMINI AI

---

## 📌 PHẦN 1: TỔNG QUAN DỰ ÁN & ĐIỂM SÁNG CÔNG NGHỆ

### 1.1. Bối cảnh & Tính cấp thiết
- Ô nhiễm rác thải là một trong những thách thức môi trường hàng đầu. Việc phân loại rác tại nguồn ở Việt Nam hiện nay chủ yếu thực hiện thủ công, độ chính xác thấp và dễ gây nguy hiểm cho người lao động (đặc biệt là rác điện tử, kim loại sắc nhọn, hóa chất).
- **Hạn chế của các đề tài truyền thống:** Đa phần chỉ phân loại từ 4 – 6 nhóm rác rất thô sơ (nhựa, giấy, kim loại, rác khác), không thể ứng dụng trong nhà máy tái chế chuyên nghiệp vì lon nhôm, vỏ đồ hộp thép, dây đồng, hay nhựa PET và nhựa HDPE đòi hỏi quy trình tái chế hoàn toàn khác nhau.
- **Giải pháp của dự án:** Xây dựng **hệ thống phân loại rác thải chuyên sâu 16 lớp** kết hợp Transfer Learning trên nền kiến trúc MobileNetV2 siêu nhẹ, hệ thống Dashboard thống kê thời gian thực và **Trợ lý Môi trường Generative AI (Google Gemini)** hướng dẫn tái chế thông minh.

---

### 1.2. Các Thông Số Kỹ Thuật Đạt Được
- **Kiến trúc mô hình:** MobileNetV2 (Fine-tuning 2 giai đoạn: Giai đoạn 1 huấn luyện Top-layers, Giai đoạn 2 mở khóa 50 lớp sâu nhất với tỷ lệ học $10^{-5}$).
- **Số lớp phân loại chuyên sâu:** **16 lớp** thuộc 7 nhóm rác chính:
  1. *Kim loại:* Nhôm (`aluminum`), Đồng thau (`brass`), Đồng (`copper`), Sắt (`iron`), Thép (`steel`).
  2. *Nhựa:* Nhựa chai nước (`plastic_pet`), Nhựa cứng hóa mỹ phẩm (`plastic_hdpe`), Túi nilon (`plastic_bag`).
  3. *Giấy & Bìa:* Giấy văn phòng (`paper_office`), Giấy báo/tạp chí (`paper_newspaper`), Bìa các-tông (`cardboard`).
  4. *Thủy tinh:* Thủy tinh trong suốt (`glass_clear`), Thủy tinh màu (`glass_colored`).
  5. *Rác hữu cơ:* Thực phẩm thừa (`organic_food`).
  6. *Rác điện tử:* Pin, bo mạch, vi mạch (`e_waste`).
  7. *Rác khác:* Đồ khó tái chế (`trash_other`).
- **Kết quả kiểm thử trên 2.398 ảnh test thực tế:**
  - **Độ chính xác tổng thể (Accuracy):** **88.87%**
  - **Hàm mất mát (Test Loss):** **0.3493**
  - **Macro F1-score:** **89.18%** (Đặc biệt: Sắt đạt **99.1%**, Bìa carton đạt **95.6%**, Rác điện tử đạt **95.0%**, Túi nilon đạt **95.3%**).
- **Hệ thống điều khiển:** Flask Backend kết nối Google Gemini Multimodal REST API, phản hồi giọng nói tiếng Việt tự nhiên qua `gTTS`.

---

## 🎤 PHẦN 2: KỊCH BẢN THUYẾT TRÌNH (SPEECH SCRIPT)
*(Thời lượng gợi ý: 5 – 7 phút cho buổi bảo vệ đồ án/thuyết trình)*

### [00:00 - 01:00] MỞ ĐẦU & ĐẶT VẤN ĐỀ
> *"Kính thưa Thầy/Cô trong Hội đồng chấm đồ án và các bạn sinh viên!*
> 
> *Trong bối cảnh nền kinh tế tuần hoàn và xu hướng phát triển bền vững (ESG) đang trở thành tiêu chuẩn toàn cầu, việc phân loại rác thải tại nguồn là bước quan trọng nhất quyết định hiệu quả của ngành công nghiệp tái chế. Tuy nhiên, các giải pháp AI hiện nay phần lớn dừng lại ở việc nhận diện 4 đến 6 nhóm rác rất chung chung.*
> 
> *Chính vì vậy, đề tài của em tập trung phát triển một giải pháp hoàn chỉnh: **'Hệ thống phân loại rác thải thông minh 16 lớp chuyên sâu, kết hợp thị giác máy tính và Trợ lý Môi trường Generative AI'**."*

---

### [01:00 - 02:30] ĐẶC TẢ DỮ LIỆU & HUẤN LUYỆN MÔ HÌNH (DEEP LEARNING)
> *"Để giải quyết bài toán phân biệt những chất liệu dễ gây nhầm lẫn như vỏ lon nhôm với đồ hộp thép, hay nhựa PET với nhựa HDPE, em đã xây dựng một bộ dữ liệu lớn với hơn 10.000 hình ảnh đa dạng từ Roboflow, Kaggle và tập E-Waste Net.*
> 
> *Về mặt kỹ thuật AI:*
> - *Em lựa chọn kiến trúc **MobileNetV2** vì ưu điểm gọn nhẹ, số lượng tham số chỉ khoảng 2.2 triệu, tốc độ suy luận dưới 50ms trên CPU – hoàn toàn phù hợp để nhúng vào các thiết bị IoT hoặc camera công nghiệp.*
> - *Mô hình được tối ưu bằng **kỹ thuật Fine-tuning 2 pha**, kết hợp **Class Weight** để cân bằng dữ liệu giữa các lớp hiếm và lớp phổ biến.*
> - *Kết quả thực nghiệm trên tập kiểm thử độc lập gồm **2.398 ảnh** đạt độ chính xác ấn tượng: **88.87%**, với F1-score của nhiều lớp đạt trên 95%."*

---

### [02:30 - 04:30] DEMO HỆ THỐNG & 6 TÍNH NĂNG ĐỘNG ĐỘT PHÁ
> *(Bắt đầu mở màn hình web http://localhost:5000 và thao tác trực tiếp)*
> 
> *"Hệ thống được thiết kế theo chuẩn giao diện Dashboard hiện đại, chia làm 2 khu vực rõ ràng:*
> 
> 1. *Tại trung tâm là **2 chức năng phân loại lõi**:*
>    - *Người dùng có thể **Kéo & Thả ảnh (Drag & Drop)** – hệ thống áp dụng AJAX để nhận diện ngay lập tức với **tia quét Laser Neon động**, đưa ra Top-3 dự đoán kèm giọng đọc tiếng Việt.*
>    - *Ở chế độ **Camera AI**, hệ thống có tính năng **Tự động quét liên tục (Auto-Scan mỗi 3 giây)**, người dùng chỉ cần giơ đồ vật trước ống kính mà không cần chạm tay vào máy tính.*
> 
> 2. *Ở Sidebar bên trái là **4 chức năng quản trị và hỗ trợ người dùng**:*
>    - *Thứ nhất là **Thư viện rác 16 loại**: Tra cứu nhanh cách phân loại thùng rác tương ứng.*
>    - *Thứ hai là **Lịch sử quét**: Có bộ lọc và ô tìm kiếm tức thời, cho phép **Xuất báo cáo định dạng Excel/CSV UTF-8**.*
>    - *Thứ ba là **Dashboard Thống kê**: Vẽ biểu đồ tròn Chart.js thể hiện tỷ lệ các nhóm rác.*
>    - *Thứ tư là **Thước đo Tác động Môi trường**: Tự động quy đổi số rác đã phân loại ra lượng $CO_2$ giảm thiểu, lượng điện tiết kiệm và số ngày làm việc tương đương của cây xanh."*

---

### [04:30 - 06:00] ĐIỂM NHẤN: TRỢ LÝ TÁI CHẾ GOOGLE GEMINI AI
> *(Bấm vào nút '✨ Hỏi đáp Gemini AI' ở cuối Sidebar)*
> 
> *"Điểm nhấn đặc biệt nhất của đồ án chính là sự kết hợp giữa **Computer Vision truyền thống** và **Generative AI**.*
> 
> *Mô hình thị giác chỉ có thể cho biết đây là 'Nhựa PET', nhưng người dùng thường không biết: 'Chai này có đựng được nước sôi không?' hay 'Có nên tháo nắp chai trước khi bỏ thùng rác?'.*
> 
> *Lúc này, **Trợ lý Gemini AI** được tích hợp ở cuối Sidebar sẽ đóng vai trò như một chuyên gia môi trường thông minh. Khi em bấm vào câu hỏi gợi ý hoặc chat trực tiếp, Gemini sẽ giải thích cặn kẽ về tính chất hóa học, giới hạn nhiệt độ 70°C của nhựa PET và gợi ý các ý tưởng DIY sáng tạo ngay tại nhà."*

---

### [06:00 - 07:00] KẾT LUẬN & ĐỊNH HƯỚNG MỞ RỘNG
> *"Tóm lại, dự án đã đạt được các mục tiêu đề ra:*
> - *Mô hình nhận diện chính xác cao 16 lớp đạt **88.87%**.*
> - *Ứng dụng web tương tác mượt mà, hỗ trợ Camera thời gian thực và xuất báo cáo hoàn chỉnh.*
> - *Tiên phong tích hợp Gemini AI để gia tăng giá trị giáo dục môi trường.*
> 
> *Hướng phát triển tiếp theo của đề tài là tích hợp vi điều khiển ESP32/Arduino điều khiển cơ cấu servo mở nắp thùng rác tự động, hoặc nâng cấp lên kiến trúc YOLO để nhận diện nhiều vật thể cùng lúc trên băng chuyền công nghiệp.*
> 
> *Em xin chân thành cảm ơn Thầy/Cô đã lắng nghe. Em rất mong nhận được những góp ý quý báu từ Hội đồng!"*

---

## ❓ PHẦN 3: BỘ CÂU HỎI PHẢN BIỆN THƯỜNG GẶP (Q&A CHEAT-SHEET)

#### Câu hỏi 1: Tại sao bạn chọn MobileNetV2 mà không phải ResNet50 hay YOLO?
- **Trả lời:** ResNet50 có hơn 25 triệu tham số (gấp hơn 10 lần MobileNetV2), thời gian suy luận trên CPU lâu và tốn bộ nhớ. MobileNetV2 sử dụng khối *Inverted Residuals* và *Depthwise Separable Convolution*, giúp mô hình chỉ nặng ~28MB nhưng vẫn đạt độ chính xác xấp xỉ 89%. Với ứng dụng phân loại rác thông thường trên web/camera máy tính hoặc thiết bị biên, MobileNetV2 là sự lựa chọn tối ưu nhất giữa tốc độ và độ chính xác.

#### Câu hỏi 2: Mô hình có hay bị nhầm lẫn giữa các kim loại (nhôm, thép, đồng) không?
- **Trả lời:** Kim loại màu như đồng (copper) hay đồng thau (brass) có màu sắc đặc trưng nên mô hình nhận diện rất tốt (F1-score từ 76% – 81%). Thép và nhôm có màu bạc tương tự nhau, nhưng thông qua tập dữ liệu có texture vân xước và logo vỏ lon, nhôm đạt F1-score 81.7% và thép đạt 83.4%. Nếu hệ thống chưa đủ tự tin (< 55%), cơ chế `apply_strict_logic` sẽ tự động chuyển về nhãn rác khác và gợi ý Top-3 để đảm bảo an toàn.

#### Câu hỏi 3: Việc tích hợp Gemini AI có làm ứng dụng bị chậm không?
- **Trả lời:** Hoàn toàn không. Quá trình phân loại ảnh thời gian thực do mô hình MobileNetV2 cục bộ xử lý chỉ mất ~40-60ms. Module Gemini chỉ được kích hoạt không đồng bộ (Asynchronous AJAX) khi người dùng chủ động mở khung chat, sử dụng model `gemini-flash-latest` có tốc độ phản hồi dưới 1 giây.
