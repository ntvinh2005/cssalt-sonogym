# Kết quả kiểm tra kỹ thuật sau khi đóng phép so sánh chính

Các lượt sửa dùng cùng ảnh, tư thế, phân chia, ngưỡng, bộ chấm và tiêu chí giữ kết quả. Đây là phân tích phát triển có đối chứng trên các tập đã biết. [Quy trình đã khóa cho bản sửa](PROTOCOL.md)

## Mô phỏng

| Chạy trên 44 ca, seed 43043 | Số fit | Có điểm đối sánh | Đúng phần giải phẫu | Đúng phần và bên | Đúng đồng thời | Đúng miền đầy đủ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F sửa riêng mục tiêu kề L5 | 5 | 23.730 | 0 | 0 | 0/28.138 | 11.011/82.788 |
| F sửa L5 và cân bằng lớp | 5 | 23.824 | 9.398 | 9.099 | 1.007/28.138 | 47.387/82.788 |
| G sửa L5 và cân bằng lớp, chặn gradient | 5 | 24.041 | 9.017 | 8.827 | 905/28.138 | 47.652/82.788 |

Đối chứng sửa riêng neo vẫn không phân loại được phần thắt lưng. Cân bằng lớp khôi phục 9.398 bin đúng phần ở F. Phần lớn các lỗi còn lại của F gồm 14.426 bin sai phần, 5.376 bin sai số đốt sau khi đã đúng phần và bên, 2.716 bin đúng phần và bên nhưng không có số đốt, và 4.314 bin thiếu điểm đo tương ứng. Còn 41/44 ca dưới 20%.

F cân bằng lớp mang lại 107 bin mới đúng và làm mất 22.372 bin đúng so với V34. Nó giữ 900/23.272 bin đúng của V34, tương đương 3,87%. So với A, nó làm mất 11.651 bin và thu hồi 315 bin, giảm ròng 11.336 bin. Bản sửa vẫn không đạt 85%, bảo toàn 99% hay điều kiện R2/G0.

F cân bằng lớp hơn G cân bằng lớp 102 bin thắt lưng. Chênh lệch trung bình theo ca là +0,33 điểm với KTC 95% từ −1,84 đến +2,86. Trong miền đầy đủ, F thấp hơn G 265 bin. [Kết quả mô phỏng sửa neo](evidence/anchor_simulation.json), [kết quả cân bằng lớp](evidence/balanced_simulation.json), [đánh giá riêng CNN](evidence/cnn_feedback.json)

Khi tắt ngữ cảnh để chỉ chấm CNN ở mô hình cân bằng lớp, F đạt 85,42% và G đạt 86,04%. Chênh lệch là −0,62 điểm với KTC 95% từ −0,77 đến −0,44. Kết quả nhận dạng và bề mặt cho hai câu trả lời khác nhau. Mức tăng 102 bin thắt lưng có khoảng tin cậy rộng, còn chất lượng CNN đơn lẻ giảm trong so sánh đã chạy.

## Ảnh thật và cùng checkpoint trên P2

Chấm lại từ điểm dự báo xác nhận đủ chín lượt ghép cặp và 5.707 khung hợp lệ. Các lượt fit dùng cùng nguồn khởi tạo và luồng mẫu với Wide replay cũ. Các ngưỡng được chọn lại bằng người hiệu chuẩn đã khóa. Chín lượt Wide được dùng lại từ phép so sánh ban đầu.

| Giao thức | Wide F1 | F sửa F1 | Chênh lệch theo người và KTC 95% |
| --- | ---: | ---: | ---: |
| Robot vuông góc | 63,07% | 61,67% | −1,40 điểm [−2,22; −0,62] |
| Cầm tay | 62,97% | 60,25% | −2,72 điểm [−4,83; −1,32] |

So với F ban đầu, F sửa giảm thêm 0,62 điểm ở robot và 0,95 điểm ở cầm tay theo các trung bình đã ghép. [Chấm lại ảnh thật](evidence/balanced_real.json)

Trên cùng bảy ca P2 với ngưỡng 0,45, F sửa đạt 1.493/4.827 và Wide replay đạt 2.149/4.827, giảm ròng 656 bin. Chênh lệch trung bình theo ca là −15,94 điểm [−38,34; −0,49]. Ngưỡng hiệu chuẩn trên người cho F sửa 1.268/4.827 và Wide 683/4.827. Ngưỡng này để thiếu đối sánh 2.151 bin ở F sửa. V4 A giữ 3.146/4.827 ở quy trình đối chứng, còn F ban đầu đạt 2.258/4.827 tại 0,45. F sửa đạt F1 bề mặt mô phỏng 84,91% tại ngưỡng cố định trên 22 cặp ca và vai trò đủ điều kiện. [Chấm P2](evidence/balanced_p2.json), [phân rã P2](evidence/balanced_p2_breakdown.json)

Đã thực hiện 15 lượt huấn luyện sửa mô phỏng và chín lượt huấn luyện sửa ảnh thật. Mã, mô hình gốc, dự báo và bộ chấm đã khóa vẫn có thể tái lập. Bản sửa xác nhận nguyên nhân suy biến có thể can thiệp nhưng còn quá xa ngưỡng thay thế. [Tài nguyên và mã thoát](../coordinator/evidence/slurm.json)
