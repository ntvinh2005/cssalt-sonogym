# Kết quả ảnh siêu âm thật V43

**Giữ đối chứng Wide.** SonoFormer F giảm F1 ở cả robot quét vuông góc và đầu dò cầm tay. Ước lượng ghép cặp đều thấp hơn 0, nhưng hai kiểm định dấu ghép cặp đều vượt ngưỡng Holm 5% của ba kết quả chính. Các giá trị dưới đây lấy trung bình theo người.

| Giao thức | Số người | Wide P / R / F1 @ 1 mm | F P / R / F1 @ 1 mm | Chênh F1 và KTC 95% | Mục tiêu và khoảng thiếu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robot vuông góc | 7 | 61,07% / 65,93% / 63,07% | 60,01% / 65,40% / 62,30% | −0,78 điểm [−1,24, −0,29] | 75%, thiếu 12,70 điểm |
| Cầm tay | 6 | 60,15% / 66,83% / 62,97% | 57,13% / 66,75% / 61,20% | −1,77 điểm [−3,27, −0,70] | 73%, thiếu 11,80 điểm |
| Robot giao thức khác, phân tích riêng | 4 | 74,33% / 68,31% / 70,90% | 71,46% / 66,28% / 68,38% | −2,51 điểm [−3,94, −1,09] | Riêng giao thức |

Chênh lệch thấp nhất ở một người là −1,68 điểm với robot và −5,29 điểm với đầu dò cầm tay. Điểm F1 lịch sử của hai đối chứng Wide dùng nhãn thật là 67,33% / 67,22% ở cấu hình 0,0003 và 70,25% / 66,22% ở cấu hình 0,001, theo thứ tự robot và cầm tay. Đối chứng V4 A chạy zero-shot trong cùng phạm vi so sánh lịch sử đạt 30,53% / 31,73%. Đối chứng Wide huấn luyện mới dùng checkpoint mô phỏng ban đầu giống F.

## Tác động riêng của ngữ cảnh 3D

So sánh dưới đây giữ nguyên checkpoint, ngưỡng và khung hình, chỉ thay việc dùng các ảnh kèm tư thế đã đo. “Điểm dự báo thiếu đối sánh” là dự báo cách đường chú giải hơn 1 mm trên dữ liệu đủ điều kiện.

| Giao thức | Khung hình có ngữ cảnh / 2D dự phòng | F1 của F khi tắt → bật ngữ cảnh | Tham chiếu tìm lại / mất | Chênh số điểm dự báo thiếu đối sánh |
| --- | ---: | ---: | ---: | ---: |
| Robot vuông góc | 1.304 / 1.049 | 61,69% → 61,40% | 116.704 / 36.742 | +3.944 |
| Cầm tay | 1.323 / 708 | 64,29% → 62,97% | 90.001 / 24.467 | +4.020 |
| Robot giao thức khác | 444 / 879 | 67,49% → 64,36% | 47.896 / 29.757 | +2.150 |

Ngữ cảnh làm recall của F tăng trên hai nhóm chính có tư thế và làm precision giảm mạnh hơn. Sau khi ghép theo người, thay đổi F1 là −0,28 điểm [−1,15, +0,59] với robot và −1,32 điểm [−3,70, +0,52] với cầm tay. Các số đếm khôi phục phản ánh điểm trên đường chú giải 2D. Tệp dự báo chỉ giữ lựa chọn cuối mỗi tia nên chưa xác định được thứ hạng ban đầu của từng điểm tìm lại. Đơn vị của khoảng tin cậy là người. Nhãn ở bộ này hỗ trợ đánh giá bề mặt.

## Thực thi và tái lập

Cả 18 lần huấn luyện và 18 lần đánh giá đã hoàn tất. Mỗi phương pháp dùng 3.456 lần cập nhật, 13.824 lượt ảnh thật và 221.184 lượt ảnh mô phỏng. F có 208.656 tham số, Wide có 46.382. Thời gian cộng dồn cho các lần fit khoảng 832 giây và 338 giây. Nhật ký gradient, đường cong hiệu chỉnh, các hàm băm checkpoint, điểm gộp và hệ số ghép cặp nằm trong [bảng kết quả ẩn danh](evidence.json). Ngưỡng chung lớn hơn 0,90 ở năm fold của F và bảy fold của Wide. Chọn ngưỡng riêng theo giao thức vẫn cho kết quả thấp hơn Wide ở cả hai giao thức chính.

| Slurm | Công việc | Thời gian cấp phát | Tài nguyên | Trạng thái |
| --- | --- | ---: | --- | --- |
| 56255023 | Pilot bốn cập nhật mỗi nhánh | 18 giây | 1 L4, 2 CPU | COMPLETED 0:0 |
| 56278222 | 18 fit và đánh giá giữ riêng 9 người | 1.229 giây | 1 L4, 2 CPU | COMPLETED 0:0 |
| 56278753 | Chấm lại từ dự báo đã lưu | 25 giây | 2 CPU | COMPLETED 0:0 |

Tổng cấp phát của làn ảnh thật là 0,346 giờ L4 và 0,707 giờ CPU. Job chấm lại chạy sau khi job 56278222 hoàn tất. Sau khi Slurm từ chối phụ thuộc đã hết hạn của bộ chuẩn bị mô phỏng 56252910, chúng tôi xác nhận bộ chuẩn bị đã hoàn tất với mã 0:0 và đọc biên nhận trước khi nộp pilot. Các kết quả ghép cặp giữ nguyên 17 lượt quét, 5.707 khung hình, 9 vai trò LOSO và 10.000 mẫu bootstrap theo người.
