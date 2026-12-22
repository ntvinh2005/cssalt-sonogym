# V44.1 · Đánh giá lại V34 trên dữ liệu mô phỏng mở rộng

1. **Có tái lập được 82,71%?** Có. Tái chạy quyết định V34 và chấm lại bằng tham chiếu niêm phong cho đúng 23.272/28.138 ô trên 44 ca phát triển.
2. **Trên 33 ca bổ sung?** V34 đóng băng đúng 15.653/19.628 ô (79,75%, KTC 95% 71,64–86,14%). Có bốn ca dưới 20%. Chưa đủ thông tin để tuyên bố xác nhận độc lập theo người.
3. **Huấn luyện với dữ liệu mở rộng có giúp không?** Khi giữ cùng bộ dò Dual và quy tắc J-Long/E2, tỷ lệ đúng tăng từ 37,19% lên 43,00%, thêm 1.635 ô. Chênh lệch gộp +5,81 điểm phần trăm (KTC 95% +0,82 đến +11,12). Trung bình theo ca tăng 5,26 điểm (−0,19 đến +10,89). Kết quả áp dụng cho nhánh đã học lại. V34 đầy đủ còn thiếu dữ liệu fitting tương thích.
4. **Quy trình nào tốt hơn trên cùng phân hoạch mở rộng?** F7 học lại ghép J-Long/E2 đạt 55,27%, V44 đạt 43,59%. Chênh lệch +3.288 ô, tức +11,69 điểm (KTC 95% +0,57 đến +21,79). Tuy vậy, nhánh ghép có 12/44 ca dưới 20%, so với 5/44 của V44. Đây là so sánh hai quy trình trên cùng lượt quét và vai trò ca. Bộ dò, dữ liệu khởi tạo và cách học giữa các thành phần khác nhau.
5. **Điều gì giải thích ưu thế lịch sử?** So với V44, V34 đúng thêm 11.007 ô. Phân rã theo thứ tự chấm cho thấy 1.589 ô từ tương ứng hình học, 2.553 từ phân loại phần, −621 từ quyết định bên và 7.486 từ đánh số sau khi đã đúng phần và bên. Riêng bước sửa cuối của V34 chỉ thêm 52 ô trên một ca, không làm mất ô nào. Thí nghiệm xác định được giai đoạn tạo khoảng cách. Nó chưa tách được tác động riêng của thuật toán, trọng số và lịch sử chọn mô hình.

## So sánh ghép cặp trên 44 ca

| So sánh | Ô đúng thêm | Ô đang đúng bị mất | Chênh lệch ròng | Ca tốt hơn / kém hơn / ngang |
|---|---:|---:|---:|---:|
| Dual + J-Long/E2 mở rộng so với tập cũ | 3.222 | 1.587 | +1.635 | 29 / 14 / 1 |
| F7 + J-Long/E2 mở rộng so với V44 | 7.740 | 4.452 | +3.288 | 30 / 14 / 0 |
| V34 lịch sử so với V44 | 12.102 | 1.095 | +11.007 | 41 / 3 / 0 |

Trên toàn miền 82.788 ô, nhánh ghép F7 đúng 64.486 ô, V44 đúng 64.018 ô. Chênh lệch +0,57 điểm phần trăm (KTC 95% −3,76 đến +4,72). F1 bề mặt 1 mm của hai quy trình lần lượt là 98,97% và 91,59%. Các khoảng tin cậy lấy từ 10.000 lần lấy mẫu lại nguyên ca, ghép cặp trên cùng ca khi so hai quy trình.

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

## Thực thi và quyết định

Đã chấm đủ 44/44 ca ở năm fold V44, với 59/59/59/60/60 ca fitting. Bộ kết quả chính dùng 5 fit F7, 25 fit J-Long (gồm các fit bỏ khối) và 5 fit E2 với nhãn đã xác minh. Bộ 25+5 fit dùng nhãn chuẩn bị ban đầu được giữ riêng và loại khỏi bảng so sánh. Ba lượt kiểm tra chuyển nguồn dừng khi phát hiện khác bản lịch sử về nguồn J0, chế độ nhân ma trận và danh sách ứng viên V27/V28. Job 56324182 chạy lại nhánh đúng. Kết quả chẩn đoán dùng cửa sổ ±2 pixel cũng đã loại. Dùng cửa sổ ±3 pixel cho F7 lịch sử.

Các job chính đã kết thúc. Tổng phân bổ kể cả kiểm tra và chạy lại là **2,96 giờ GPU L4 và 6,36 giờ CPU**. Slurm ghi 2,90 giờ CPU thực dùng. Tối đa đồng thời 2 L4 và 4 CPU. Hai job học ngữ nghĩa chính là 56327808 và 56327809, job ghép 56323763, job chấm 56323776. Giữ V34 làm mốc lịch sử. Kết quả trên 44 ca phát triển và 33 ca bổ sung chưa đủ để thay thế mốc này.

[Bảng từng giai đoạn, hai quần thể](STAGES.md) · [Số đếm và mẫu số](stage_metrics.csv) · [KTC ghép cặp](paired_stages.csv) · [Kết quả tổng hợp](aggregate.json) · [Trọng số, mã băm và tài nguyên](execution.json)
