# V45 SonoFormer-Mask

1. **F7 đúng miền có cải thiện J-Long/E2?** Có tăng điểm gộp, chưa có bằng chứng cải thiện nhất quán theo ca. Từ 15.553 lên 16.161/28.138 ô. Chênh lệch ghép cặp +2,16 điểm [-7,17, +11,37]. Phép thử đồng thời sửa nguồn F7 ngoài mẫu cho các tầng học kế tiếp.
2. **Mask trực tiếp có vượt baseline A?** Chưa. Mask tốt nhất là B, đạt 12.517 ô, so với 16.161 của A. Chênh lệch -12,95 điểm [-27,37, +1,82].
3. **Object-query attention có vượt mask MLP?** Chưa có bằng chứng vượt. C đạt 12.458, B đạt 12.517. Chênh lệch -0,21 điểm [-3,93, +3,79]. C có 699.014 tham số, B có 218.118.
4. **Có vượt V34?** Chưa. Quy trình cao nhất là A, đạt 57,43%, so với 82,71% của V34. Còn thiếu 7.757 ô để đạt mục tiêu tối thiểu 85%.

| Nhánh | Đúng thắt lưng | KTC 95% | Macro | Ca dưới 20% | Ô đúng V34 bị mất |
|---|---:|---:|---:|---:|---:|
| A | 16.161/28.138 (57,43%) | 46,84%–67,78% | 56,05% | 12 | 8.385 |
| B | 12.517/28.138 (44,48%) | 35,60%–53,68% | 43,39% | 13 | 12.383 |
| C | 12.458/28.138 (44,27%) | 35,00%–53,98% | 44,67% | 13 | 12.396 |

5. **Sai số nào còn lớn nhất?** Ở nhánh A, sai số sau khi đúng phần và bên chiếm 5.562 ô. Các nhóm lỗi này loại trừ nhau và cộng với số ô đúng thành đúng 28.138.
6. **Nên dừng hướng nào?** Loại B/C ở cấu hình hiện tại khỏi phương án thay thế V34. Không mở rộng cùng cấu hình C chỉ bằng tăng tham số hoặc thêm query: C dùng 3,2 lần tham số B, không tăng điểm joint và có IoU thấp hơn. Giữ A làm đối chứng đúng miền. Kết luận giới hạn ở cấu hình và họ seed đã chạy.

## Điểm phục hồi và tổn thất

A so với V44,1 phục hồi 3.498 ô và làm mất 2.890 ô, tăng ròng 608. Có 24 ca tăng, 19 ca giảm và một ca ngang. Khi bỏ lần lượt một ca, chênh lệch gộp dao động từ −0,12 đến +4,32 điểm phần trăm. Khoảng tin cậy 95% ghép cặp gồm cả mức giảm.

B so với A phục hồi 5.710 ô nhưng làm mất 9.354 ô. C so với A phục hồi 5.701 ô nhưng làm mất 9.404 ô. C so với B phục hồi 2.519 ô, làm mất 2.578 ô. Các hiệu đều thỏa tăng ròng = phục hồi − tổn thất.

C có 6.573 ô sai số và 4.150 ô chưa có số sau khi đã đúng phần và bên. Ngoài ra có 4.569 ô sai phần, 216 ô sai bên sau khi đúng phần và 172 ô thiếu tương ứng. Chỉ 23.181 ô hiện đúng cả phần và bên, thấp hơn mốc 23.918; sửa riêng đánh số sẽ chưa đủ để đạt 85%.

C giữ 46,73% ô V34 từng đúng; A giữ 63,97%. Cả ba nhánh đều trượt yêu cầu giữ 99% với tối đa 232 tổn thất. Số ca dưới 20% là 12 ở A và 13 ở B/C, so với hai ca của V34 lịch sử. Giữ V34 làm mốc. Các kiểm tra thăng cấp R2/G0 sâu hơn chưa thực hiện sau khi cả ba trượt các ngưỡng tối thiểu này.

## Ví dụ đã kiểm tra

Ở ví dụ tăng tốt nhất của C so với A, số ô đúng tăng từ 54 lên 693/722: phục hồi 642 ô, làm mất ba ô. C khớp đủ 5/5 instance ở IoU ≥0,75.

Ở ví dụ giảm mạnh nhất, A đúng 906/938 ô, C đúng một ô: mất 905 ô và không phục hồi ô nào. C vẫn khớp 4/5 instance ở IoU ≥0,50, nhưng có 665 ô sai số và 92 ô chưa có số sau khi đã đúng phần và bên. Liên kết đầu ra Sacrum/L5 ở ca này sai. Đây là ví dụ cho thấy chất lượng mask chưa bảo đảm đúng danh tính.

## Phạm vi và chất lượng đo

A là F7 + J-Long/E2 đúng miền, gồm cross-fit lồng ở F7 và J-Long. B là mask MLP trực tiếp. C là mask object-query attention. Cả ba dùng đúng cùng đỉnh F7 ở mỗi fold. Không thêm điểm hay điền hình học ẩn. F7 gốc của năm fold được giữ nguyên; các checkpoint F7 phụ chỉ tạo quan sát fitting ngoài mẫu.
F7 là bộ dò mô phỏng, Wide trên siêu âm thật giữ nguyên. Không huấn luyện ảnh thật, không thực hiện robot hay thu nhận mới. Mười hai ca dự trữ giữ kín. Đây là 44 ca phát triển đã từng được dự án khảo sát. Các alias người giữa nguồn CT bổ sung còn chưa đầy đủ.
IoU/precision/recall instance chỉ dùng các đỉnh đo có nhãn hợp lệ. Query chỉ có hỗ trợ chưa xác minh được báo riêng. Nhóm whole-vertebra của A được lấy từ số đốt xuất ra, nên nhóm chưa đánh số vẫn làm giảm khả năng phục hồi. Liên kết Sacrum–L5 được chấm qua nhóm xuất L5, dùng đa số owner tham chiếu; đây là phép đo đầu ra, không phải nhãn cạnh liên kết độc lập.
Khoảng tin cậy dùng 10.000 bootstrap ghép cặp theo ca. Mỗi ca chỉ lấy dự đoán outer-test của fold tương ứng. Các điểm test được chấm sau khi chọn xong checkpoint trên validation. Không kết hợp các nhánh tốt nhất theo từng ca.

## Huấn luyện và thực thi

Đã hoàn tất 5 fold A và 10 fit mask chính, mỗi fit mask 60 epoch. Có 25 fit J-Long, 5 fit E2 và 50 fit F7 mới để loại ca khỏi mọi tầng học. Tái sử dụng 5 F7 đầy đủ. Đã dùng 5,96 giờ GPU phân bổ và 5,78 giờ CPU thực dùng; đỉnh 2 L4/4 CPU.
Kiểm tra nhỏ đã học đúng hai vùng rời của cùng đốt, tách đốt kề, không phát thêm mask, không đổi loss khi hoán vị query và cho đúng quy ước L5/Sacrum. Ở kiểm tra nhỏ đầu tiên, C co cụm. Sau khởi tạo trực giao và giảm ngữ cảnh chung ban đầu, C học được trên cùng mẫu fitting. Hai job chuẩn bị đầu thiếu dự đoán validation của F7 đã được khôi phục bằng suy luận checkpoint cố định.
Bộ mask giữ toàn bộ đỉnh đo. Mỗi đỉnh nhận tối đa một mask. Đánh số dựa trên Sacrum dự đoán và khoảng cách từ fitting; vị trí mơ hồ bị từ chối. Các ô chưa có số vẫn tính sai ở endpoint chính. Chỉ số trước mọi fallback được báo cáo. Không tự động thay thế V34.

## Bảng các giai đoạn

| Nhánh | Có điểm ≤2 mm | Đúng phần | Thêm đúng bên | Thêm đúng số | Đúng toàn miền | Điểm đo chưa có số |
|---|---:|---:|---:|---:|---:|---:|
| A | 27.966 | 26.822 | 22.290 | 16.161 | 68.363/82.788 | 1.312 |
| B | 27.966 | 23.467 | 23.350 | 12.517 | 65.376/82.788 | 7.605 |
| C | 27.966 | 23.397 | 23.181 | 12.458 | 65.024/82.788 | 5.408 |

[Bảng chỉ số chi tiết](METRICS.md) · [KTC từng giai đoạn](stage_intervals.csv) · [Số đếm, nhãn phần và IoU](aggregate.json) · [Phân rã lỗi](stages.csv) · [Epoch, checkpoint và Slurm](execution.json) · [Chi phí suy luận](timing.json) · [Đường học](learning-curves.png) · [Thay đổi tốt nhất](best-change.png) · [Thay đổi kém nhất](worst-change.png) · [Lệnh và quy tắc](README.md)


## Giới hạn

Chưa thực hiện minh họa trên người. Có cache tracking tương đối theo cửa sổ ảnh, nhưng chiến dịch chưa xác minh đầu vào thật tương thích với khung tọa độ giải phẫu V45. Không có kết quả mới về nhận dạng tầng đốt sống trên người.

Mỗi nhánh mask dùng một họ seed qua năm fold và 59/60 ca fitting mỗi fold. Kết quả là cross-validation nội bộ trên các ca phát triển đã được khảo sát, chưa phải xác nhận độc lập. B/C có các checkpoint được huấn luyện, đầu ra test đầy đủ và chấm điểm thực tế. Kết quả không đạt mục tiêu chính, dù đã qua kiểm tra học mẫu nhỏ.

[Sổ tiếp tục và lỗi đã phục hồi](PROGRESS.md) · [Quy trình cố định](protocol.json)
