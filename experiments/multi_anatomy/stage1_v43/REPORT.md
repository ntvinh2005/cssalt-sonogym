# V43 SonoFormer

## Ba quyết định chính

| Kết quả đã khóa | Đối chứng → V43 F | Chênh lệch ghép cặp và KTC 95% | Đích | Quyết định |
| --- | ---: | ---: | ---: | --- |
| Robot vuông góc, F1 tại 1 mm | 63,07% → 62,30% | −0,78 điểm [−1,24; −0,29] | 75%, thiếu 12,70 điểm | Giữ Wide replay |
| Cầm tay, F1 tại 1 mm | 62,97% → 61,20% | −1,77 điểm [−3,27; −0,70] | 73%, thiếu 11,80 điểm | Giữ Wide replay |
| Giải phẫu thắt lưng, đúng đồng thời ở 2 mm | 12.343 → 0 / 28.138 bin | −12.343 bin, trung bình theo ca −41,26 điểm [−50,88; −31,64] | 23.918 bin và giữ 99% đúng của V34 | Giữ V34 |

Ảnh thật được chấm lại từ dự báo trên 17 lượt quét, 5.707 khung đủ điều kiện, bảy người ở nhóm robot vuông góc và sáu người ở nhóm cầm tay. Các kiểm định đổi dấu ghép cặp sau hiệu chỉnh Holm cho robot, cầm tay và giải phẫu lần lượt có p bằng 0,0625, 0,0625 và 0,00030. Các khoảng tin cậy dùng 10.000 mẫu bootstrap theo người hoặc ca, với các seed được lấy trung bình trong từng ca trước khi so sánh. [Kết quả chính](coordinator/evidence/primary.json)

Hiện không có chính sách V43 đạt cả ba mục tiêu. Các điểm ảnh thật là của F huấn luyện hỗn hợp. Điểm giải phẫu 44 ca dùng F huấn luyện thuần mô phỏng. Phép P2 trên cùng checkpoint hỗn hợp kiểm tra khả năng giữ kết quả mô phỏng ở phạm vi đủ nguồn gốc.

## Vì sao có thêm ứng viên đúng nhưng nhận dạng đốt sống thất bại

Trên 26 ca huấn luyện, lựa chọn một đỉnh bỏ lỡ phương án đúng trong 1 mm trên 9.506 tia có tham chiếu. Giữ ba đỉnh mở lại 7.495 phương án. Số ứng viên thuộc tia NONE hoặc sai độ sâu tăng từ 43.923 lên 257.800. Tính được một điểm trong số các ứng viên chỉ xác nhận mô hình có cơ hội chọn đúng. [Đo độ phủ ứng viên](simulation_data/CANDIDATE_REACH.md)

Trên 44 ca giữ lại ở seed đầu, F thực sự tìm lại 21.927 điểm tham chiếu bề mặt so với đầu CNN của chính nó khi tắt ngữ cảnh. Trong số đó có 2.734 điểm được chạm bởi một ứng viên xếp sau. Đồng thời F mất 48.212 điểm đã chạm và chấp nhận 2.454 ứng viên hạng thấp sai trong phạm vi chấm. Ở ví dụ tìm lại, đỉnh thứ hai cho độ sâu 69 mm với tham chiếu 68 mm, còn CNN đơn lẻ bỏ tia đó. Ở ví dụ mất, CNN cho đúng 75 mm, còn F bỏ tia. [Ví dụ mô phỏng](figures/illustrative_held_sim.png)

F giữ được điểm đo cho trung bình 23.775/28.138 bin, song không gán đúng TP, SAP hoặc SP cho bin nào. Mọi bin thắt lưng có điểm đo đều không có số đốt. 44/44 ca dưới 20%. Trong miền đầy đủ, F đạt trung bình 10.275/82.788, A đạt 60.032 và V34 đạt 75.975. F giữ 0/23.272 bin thắt lưng từng đúng của V34, vượt giới hạn 232 bin mất. Điều kiện khớp neo lịch sử và các điều kiện R2/G0 cũng không đạt.

Hai vấn đề được xác minh riêng. Đầu phân loại chỉ học nền và xương cùng khi nhãn TP/SAP/SP quá hiếm trong các ứng viên. Việc kiểm tra lại trên ảnh huấn luyện và các cặp điểm đã đăng ký loại trừ nhầm mã loại cấu trúc hoặc sai phép chiếu có hệ thống. Ngoài ra, hàm mất mát gán mục tiêu kề xương cùng cho mã 1. Mã đó là L1, còn cấu trúc đúng là L5, mã 5. Trong 26 ca huấn luyện, 0/1.540 điểm L1 và 3.369/3.506 điểm L5 nằm trong 40 mm quanh xương cùng. [Kiểm toán lỗi](simulation_data/FAILURE_AUDIT.md)

## So sánh các nhánh và giới hạn

| Nhánh | Lượt fit | Đúng thắt lưng trên 28.138 | F1 bề mặt 1 mm gộp ở seed đầu |
| --- | ---: | ---: | ---: |
| V34 lưu trữ | Đối chứng lịch sử | 23.272 | — |
| A cùng CNN, ảnh và tư thế | Tính lại từ dự báo | 12.343 | — |
| B, một đỉnh và attention | 15 | 0 | 86,68% |
| C, ba đỉnh và attention | 5 | 0 | 86,05% |
| D, chỉ hình học và độ tin cậy | 5 | 0 | 85,92% |
| E, gộp lân cận không attention | 5 | 0 | 85,94% |
| F, cập nhật CNN bằng hàm mất mát giải phẫu | 15 | 0 | 86,10% |
| G, chặn gradient giải phẫu tại CNN | 15 | 0 | 86,93% |

Giữ ba đỉnh làm tăng khả năng tiếp cận bề mặt, còn nhánh C chọn điểm kém hơn B trên cùng ảnh ở seed đầu. C và E đều suy biến trong nhận dạng đốt sống. Chấm riêng CNN trước khi thêm ngữ cảnh trên ba seed cho F 85,54% và G 86,10% F1 trung bình theo ca, chênh −0,56 điểm [−0,66; −0,47]. Khả năng truyền gradient từ hàm mất mát giải phẫu đã được kiểm tra bằng đạo hàm đến cả đặc trưng và logits của CNN. Số liệu trên xác nhận đường truyền hoạt động nhưng phiên bản gốc làm giảm chất lượng CNN. [Chi tiết F/G](figures/cnn_feedback.json)

Mốc A dùng bộ diễn giải đã dựng lại của V42. A và F có cùng nguồn ảnh, tư thế và CNN khởi tạo. V34 dùng dòng dữ liệu và neo lịch sử đã lưu. Chênh lệch giữa A và V34 không xác định nguyên nhân một cách nhân quả. Nhãn ảnh thật chỉ chấm được bề mặt. Các tập 44 ca và chín người đều đã được dùng trong phát triển. Bộ 12 giải phẫu dự trữ vẫn niêm phong.

## Kiểm tra cùng chính sách trên P2

Ở bảy ca đủ điều kiện về nguồn gốc, cùng checkpoint hỗn hợp F đạt 2.258/4.827 bin tại ngưỡng 0,45, so với 2.149 của Wide replay và 3.146 của V4 A. So với Wide, F khôi phục 738 bin và làm mất 629 bin đúng. Chênh lệch trung bình theo ca là −0,31 điểm [−32,49; +29,84], nên mức tăng 109 bin gộp có độ bất định lớn. So với V4 A, F mất 888 bin ròng. Có thêm 829 bin thiếu đối sánh, chiếm phần lớn mức giảm. Mốc V4 A lịch sử 4.956/7.548 được tái tính riêng trên 12 ca. [Bảng P2 và phạm vi](integration/RESULTS.md)

Trên ảnh thật có tư thế đủ điều kiện, dùng ngữ cảnh với cùng checkpoint F làm F1 giảm 0,28 điểm ở robot và 1,32 điểm ở cầm tay. Ngữ cảnh tìm lại điểm trên đường chú giải đồng thời làm tăng số dự báo thiếu đối sánh. 1.049/2.353 khung robot vuông góc và 708/2.031 khung cầm tay dùng nhánh 2D dự phòng. Hai đối chứng Wide lịch sử đã được tính lại trên dự báo lưu. Cấu hình 0,0003 đạt 67,33% và 67,22%, cấu hình 0,001 đạt 70,25% và 66,22% trên hai giao thức tương ứng. [Kết quả thực](real/RESULTS.md)
