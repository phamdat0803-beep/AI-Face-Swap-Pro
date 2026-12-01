========================================================================
       AI FACE SWAP PRO - HƯỚNG DẪN TỰ ĐỘNG BUILD EXE TRÊN GITHUB
          (KHÔNG CẦN LẬP TRÌNH - KHÔNG CẦN MỞ VS CODE / TERMINAL)
========================================================================

I. CÁCH TẠO FILE AI_FaceSwap_Setup.exe TRỰC TIẾP TRÊN TRÌNH DUYỆT WEB

Bước 1: Giải nén file ZIP
- Nhấp chuột phải vào file AI_FACE_SWAP_PRO_GITHUB.zip -> chọn "Extract All..." (Giải nén).
- Mở thư mục AI_FACE_SWAP_PRO vừa giải nén. Bạn sẽ thấy các thư mục:
  .github, assets, core, installer, models, ui và các file app.py, config.yaml...

Bước 2: Tạo kho lưu trữ (Repository) trên GitHub
- Truy cập https://github.com và đăng nhập (hoặc đăng ký tài khoản miễn phí).
- Bấm biểu tượng dấu "+" ở góc trên bên phải -> chọn "New repository".
- Ở ô "Repository name", gõ: AI-Face-Swap-Pro
- Chọn chế độ "Private" (riêng tư) hoặc "Public" (công khai).
- Bấm nút màu xanh "Create repository".

Bước 3: Tải toàn bộ dự án lên GitHub bằng trình duyệt
- Ở màn hình vừa tạo, tìm và bấm vào dòng chữ xanh "uploading an existing file".
- Mở thư mục AI_FACE_SWAP_PRO trên máy tính của bạn.
- Bấm Ctrl + A để chọn TẤT CẢ các file và thư mục bên trong (LƯU Ý: PHẢI BAO GỒM CẢ THƯ MỤC ".github").
- Kéo thả toàn bộ vào khung "Drag files here to add them to your repository" trên trình duyệt.
- Đợi thanh tải lên chạy xong -> kéo xuống dưới -> bấm nút xanh "Commit changes".

Bước 4: Đợi máy chủ Windows của GitHub tự động đóng gói phần mềm
- Bấm vào thẻ "Actions" trên thanh menu phía trên của kho lưu trữ.
- Bạn sẽ thấy dòng "Build AI FACE SWAP PRO (Windows x64)" đang xoay màu vàng.
- Quá trình này mất khoảng 8 đến 15 phút để máy chủ Windows cài thư viện và đóng gói EXE.
- Khi chuyển sang dấu tích màu xanh (✓), nghĩa là đã build xong!

Bước 5: Tải phần mềm Windows về máy
- Bấm vào dòng "Build AI FACE SWAP PRO (Windows x64)" vừa hoàn thành.
- Kéo xuống cuối trang, mục "Artifacts", bạn sẽ thấy 2 file để tải:
  1. AI_FaceSwap_Setup_Windows_x64    -> Chứa bộ cài đặt AI_FaceSwap_Setup.exe
  2. AI_FaceSwap_Portable_Windows_x64 -> Chứa bản chạy ngay AI_FaceSwap_Portable.zip

------------------------------------------------------------------------
II. HƯỚNG DẪN CÀI ĐẶT & SỬ DỤNG TRÊN WINDOWS 10 / 11 (64-BIT)
------------------------------------------------------------------------
1. Giải nén file tải từ GitHub và chạy AI_FaceSwap_Setup.exe.
2. Nhấn Next -> Chọn thư mục cài đặt -> Tích chọn "Tạo biểu tượng trên Desktop" -> Install.
3. Mở phần mềm "AI FACE SWAP PRO" từ màn hình Desktop.
4. Lần đầu sử dụng (khi bấm "Quét khuôn mặt trong video"), phần mềm sẽ tự động mở
   cửa sổ tải các mô hình AI (~1.2 GB). Quá trình tải có thanh tiến trình và chỉ
   thực hiện duy nhất 1 lần.
5. Quy trình ghép mặt:
   - Mục 1: Tải 1 hoặc nhiều ảnh khuôn mặt nguồn (chính diện + góc nghiêng).
   - Mục 2: Tải video gốc (MP4/MOV/AVI/MKV).
   - Mục 3: Bấm "Quét khuôn mặt trong video" và chọn nhân vật cần thay mặt.
   - Mục 5: Bấm "Xem thử khung hình đầu tiên" và kéo thanh trượt Before/After để kiểm tra.
   - Mục 4 & 6: Chọn chế độ (High hoặc Ultra Quality) -> bấm "BẮT ĐẦU XỬ LÝ & XUẤT VIDEO".

Yêu cầu tối thiểu:
- Windows 10 hoặc Windows 11 (64-bit), RAM tối thiểu 8 GB (khuyến nghị 16 GB).
- Có GPU NVIDIA (hỗ trợ CUDA) sẽ xử lý nhanh gấp 5–10 lần; máy không có GPU rời
  vẫn tự động chạy được bằng CPU.
