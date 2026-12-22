# V44 · Quyết định sau huấn luyện SonoFormer-MT

**Giữ V34 và Wide.** Đã chấm đủ 44 ca mô phỏng và 9 người có ảnh siêu âm thật. V44 cải thiện so với V43.1 trên mô phỏng nhưng chưa vượt đối chứng A và làm mất quá nhiều vị trí V34 từng xác định đúng. Không có bằng chứng cải thiện phát hiện xương trên hai nhóm ảnh thật.

| Tiêu chí | Đối chứng → V44 | Chênh lệch và khoảng 95%, điểm % | Mục tiêu | Còn thiếu |
|---|---:|---:|---:|---:|
| Robot vuông góc, F1 ở 1 mm | Wide 63,07% → 62,29% | −0,78 [−2,49, +0,92] | 75% | 12,71 điểm |
| Cầm tay, F1 ở 1 mm | Wide 62,97% → 60,34% | −2,63 [−4,94, −0,25] | 73% | 12,66 điểm |
| Đúng phần, bên và tầng ở 2 mm | V43.1 28,61% → 43,59% | +14,98 [+7,98, +22,61] | 23.918/28.138 | 11.653 vị trí |

Điểm ảnh thật là trung bình theo người. Điểm giải phẫu gộp theo số vị trí cố định. Khoảng tin cậy dùng 10.000 lần lấy mẫu lại theo cặp cùng người hoặc cùng ca. Trên nhóm cầm tay, phép thử đổi dấu chính xác cho p = 0,156 với sáu người. Mẫu nhỏ chưa đủ để khẳng định chắc chắn mức suy giảm. Đây là đánh giá nội bộ trên các nhóm đã dùng trong nghiên cứu. Không có nhãn tầng đốt sống đủ điều kiện trên người thật.

## Sai ở đâu

| Đối chứng trên 44 ca | Đúng ban đầu | Sửa đúng | Mất đúng | Chênh lệch gộp, điểm % [95%] | Ca giảm mạnh nhất, điểm % |
|---|---:|---:|---:|---:|---:|
| V43.1 F, seed 43043 | 8.050 | 7.008 | 2.793 | +14,98 [+7,98, +22,61] | −27,13 |
| A, cùng họ dữ liệu đầu vào | 12.343 | 5.843 | 5.921 | −0,28 [−10,68, +10,36] | −57,48 |
| V34 lịch sử | 23.272 | 1.095 | 12.102 | −39,12 [−45,36, −32,56] | −89,25 |

V44 đo được 26.021/28.138 vị trí, đúng phần ở 22.419, đúng thêm bên ở 22.356 và đúng cả tầng ở **12.265**. Mất 2.117 vì thiếu điểm đo, 3.602 sai phần, 63 sai bên, 3.281 chưa đánh số và 6.810 sai tầng. Riêng hai lỗi đánh số chiếm 63,6% tổng lỗi. Dù sửa đúng toàn bộ số tầng ở các vị trí đúng phần và bên, vẫn thiếu 1.562 vị trí so với mục tiêu. Nên tập trung vào ghép nhóm và gắn chuỗi đốt sống với xương cùng, đồng thời mở rộng số vị trí được đo và phân loại đúng.

Trung bình theo ca là 42,51%, tăng 15,84 điểm so với V43.1 [9,15, 22,97]. Có 33 ca tăng, 9 giảm và 2 bằng điểm. Năm ca dưới 20%, thấp nhất 0%. V44 chỉ giữ 11.170/23.272 vị trí V34 từng đúng (48,00%). Ngưỡng cho phép mất 232. Kiểm tra R2/G0 không đạt, 0/44 ca bảo toàn chính xác cả đám mây và mốc theo quy tắc lịch sử. Trên toàn miền 82.788 vị trí, V44 đúng 64.018 (77,33%), so với V43.1 là 57.208, A là 60.032 và V34 là 75.975. Các đối chứng có nguồn huấn luyện khác nhau.

## Ảnh thật và vai trò của theo dõi đầu dò

| Nhóm | Người / khung | Khung có ngữ cảnh | Precision / Recall V44 | F1 V43.1 → V44 | Mức giảm lớn nhất so với Wide |
|---|---:|---:|---:|---:|---:|
| Robot vuông góc | 7 / 2.353 | 1.304 | 61,69% / 64,77% | 62,02% → 62,29% | −4,09 điểm |
| Cầm tay | 6 / 2.031 | 1.323 | 56,27% / 68,00% | 60,75% → 60,34% | −6,36 điểm |
| Robot khác, báo riêng | 4 / 1.323 | 444 | 69,43% / 69,81% | 68,92% → 68,76% | −5,01 điểm |

Trong 17 lượt quét, 10 có ảnh và tư thế đồng bộ, 5 chưa xác nhận khớp ảnh với tư thế và 2 thiếu dữ liệu gốc. Mô hình dùng ngữ cảnh cho 3.071/5.707 khung (53,81%) và dùng CNN 2D cho 2.636 khung còn lại. Cùng checkpoint, khung và ngưỡng, bật ngữ cảnh thay đổi F1 robot +1,57 điểm [−1,60, +3,57] và cầm tay −0,85 điểm [−4,27, +2,56], mỗi nhóm có bốn người. Ở nhóm cầm tay đầy đủ, recall tăng 1,17 điểm so với Wide nhưng precision giảm 3,89 điểm. Ở robot, recall giảm 1,16 điểm.

## Dữ liệu và thực thi

- Đã thêm 33 ca có sẵn với 27.668 khung, nâng số ca huấn luyện theo fold từ 26/26/26/27/27 lên **59/59/59/60/60**. Trong 36 ca ngoài đủ vai trò học, hai ca không qua đồng bộ trước quét, một ca có mặt nạ L5 chồng lấn quá 1%. Không lấy bù từ tập kiểm tra hoặc 12 ca dự trữ. Đã đối chiếu mã nghiên cứu, CT và dấu vân tay hình học. Thiếu bảng đối chiếu danh tính liên nghiên cứu. 28/33 đã từng dùng để huấn luyện bộ nhận diện. 33 ca có đủ năm tầng, 32 ca có đủ bốn phần, một ca thiếu nhãn SP. Các nhãn thiếu bị che.
- Tái sử dụng lượt quét có tư thế, tạo nhãn mới trên cùng tia và kiểm tra 28 bản gốc. Đã ghi nhận 2.501.787 tia dương, 1.171.737 tia không có phản hồi và 476.676 tia chưa rõ. Không thu thêm người tham gia.
- Một mô hình ngoại tuyến 331.372 tham số, 3 ứng viên độ sâu, ô 2 mm, cửa sổ 32 khung, trung bình 15,28 nhóm cục bộ. Bộ nhớ nhận thống kê ảnh của toàn lượt quét, trung bình 406,05/512 ô có dữ liệu khi học mô phỏng. Bộ mã hóa và bốn nhánh dùng chung thông tin. Chỉ lưu thống kê ảnh cố định để tái sử dụng. Không thể tách riêng đóng góp của kiến trúc, dữ liệu mở rộng và khởi tạo trong lần chạy này.
- Năm fold mô phỏng đã học 6.400/3.200/3.200/3.200/5.600 bước, chọn 4.800/1.600/2.400/3.200/4.000 theo kiểm tra nội bộ. Chín fold ảnh thật, mỗi fold giữ riêng một người chấm và một người hiệu chỉnh, học 384 bước trên 7 người. Tổng 13.824 lượt ảnh trung tâm, 228.470 ảnh lân cận và 221.184 ảnh mô phỏng học xen kẽ. Tín hiệu học từ ảnh thật đến bộ hiệu chỉnh và chú ý đều hữu hạn, khác 0 ở các bước kiểm tra. Các dự đoán được chấm lại trên cùng khung và nhãn vật lý.
- Slurm chạy từ 01:37:21 đến 03:06:30 giờ miền Đông Hoa Kỳ ngày 22/12/2026. Tổng cấp phát kể cả lần lỗi là 1,83 giờ GPU và 3,81 giờ lõi CPU. Đỉnh đồng thời tính cả V43.1 là 2 L4 và 4 lõi. Lỗi trục CT được xử lý qua lấy mẫu lại rồi đưa nhãn về lưới gốc. Lỗi ghi thông tin checkpoint được sửa và chạy lại phần chấm điểm. Không còn job V44 đang chạy.

[Xem lệnh và mã job](README.md) · [Quy tắc đã khóa](protocol.json) · [Bảng tổng hợp, đường học, SHA-256, phiên bản mã chạy và thời gian Slurm](results.json)
