# V44.1 · Đánh giá lại V34 trên dữ liệu mô phỏng mở rộng

## V34 đóng băng

| Quần thể | Ca | Ô thắt lưng đúng | Chính xác | Macro theo ca | Ca dưới 20% | F1 bề mặt 1 mm |
|---|---:|---:|---:|---:|---:|---:|
| Benchmark phát triển lịch sử | 44 | 23.272 / 28.138 | 82,71% | 81,44% | 2 | 96,14% |
| Các ca V44 bổ sung | 33 | 15.653 / 19.628 | 79,75% | 74,64% | 4 | 95,31% |

Ở 44 ca, việc tái tạo bản đồ từ các dự đoán nguồn đã lưu khớp từng phần tử. Trên 16 ca dùng nhánh suy luận cuối của V34, tái chạy từ hai đám mây đầu vào khớp toàn bộ số đốt xuất ra. Một điểm của một nguồn phụ khác nhãn phần và bên. Trên 33 ca mới, cả hai bộ dò chạy lại từ ảnh, sau đó mới dựng đám mây, phân loại và đánh số. Bước chấm điểm dùng riêng mặt xương tham chiếu.

Trên 33 ca bổ sung, khoảng tin cậy 95% của độ chính xác thắt lưng là 71,64–86,14% khi gộp ô, và 63,82–83,88% khi mỗi ca có trọng số ngang nhau. Có 5 ca dưới 50% và 13 ca dưới 80%. Toàn miền đúng 56.750/62.575 ô (90,69%). Tỷ lệ đúng toàn miền bao gồm cả Sacrum, nơi tiêu chí đúng khác với các ô thắt lưng.

Không tìm thấy mã nghiên cứu, mã băm CT hoặc dấu vân tay L5 trùng với nguồn đã kiểm tra. Có 0 ca xác nhận đã dùng để fit, 0 ca được chứng minh độc lập nghiêm ngặt ở mức người và 33 ca còn thiếu liên kết danh tính giữa các nguồn. Vì vậy toàn bộ điểm của nhóm này là kết quả mô tả. Các ca bổ sung từng được dùng để huấn luyện V44.

## Huấn luyện lại

Nhánh R2 chính thức của V34 cần các lượt quét nhắm đích trong bộ huấn luyện đồ thị. Cả 33 ca bổ sung có lượt kiểm tra và lượt quét raster. Việc chuyển trực tiếp bộ nguồn, các trọng số chọn bản đồ và tiên nghiệm lịch sử sang năm fold V44 cũng đưa vào các ca ngoài tập fitting. Vì vậy phép huấn luyện lại sáu nguồn đúng nguyên bản chưa có đủ đầu vào hợp lệ trên các quan sát cho phép.

Phép đối chiếu thay thế dùng bộ dò Dual cố định với J-Long/E2 học lại trên tập cũ và tập mở rộng. Một phép đối chiếu bổ sung dùng SurfaceUNet F7 học lại trên cùng phân hoạch. Hai nhánh được đặt tên riêng. Kiểm tra bằng phép chiếu lịch sử phát hiện bốn điểm thay đổi nhãn phần trên tập mở rộng. Các fit chính thức của phép đối chiếu dùng nhãn đã kiểm tra lại.

[Quy trình tái chạy](README.md) · [Kiểm tra nguồn](provenance.json)
