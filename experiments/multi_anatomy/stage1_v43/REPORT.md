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

Giữ ba đỉnh làm tăng khả năng tiếp cận bề mặt, còn nhánh C giảm F1 trung bình theo ca so với B 0,71 điểm [−0,84; −0,58]. Đặc trưng ảnh đem lại mức tăng nhỏ so với D, +0,14 điểm [+0,07; +0,21]. Attention tăng F1 0,11 điểm [+0,02; +0,22] so với gộp lân cận, nhưng C và E đều nhận dạng đúng 0 bin thắt lưng. Các phép thử này dùng cùng 44 ca và seed đầu. [So sánh ghép cặp](coordinator/evidence/surface_ablations.json)

Chấm riêng CNN trước khi thêm ngữ cảnh trên ba seed cho F 85,54% và G 86,10% F1 trung bình theo ca, chênh −0,56 điểm [−0,66; −0,47]. Khả năng truyền gradient từ hàm mất mát giải phẫu đã được kiểm tra bằng đạo hàm đến cả đặc trưng và logits của CNN. Số liệu trên xác nhận đường truyền hoạt động nhưng phiên bản gốc làm giảm chất lượng CNN. [Chi tiết F/G](figures/cnn_feedback.json)

Mốc A dùng bộ diễn giải đã dựng lại của V42. A và F có cùng nguồn ảnh, tư thế và CNN khởi tạo. V34 dùng dòng dữ liệu và neo lịch sử đã lưu. Chênh lệch giữa A và V34 không xác định nguyên nhân một cách nhân quả. Nhãn ảnh thật chỉ chấm được bề mặt. Các tập 44 ca và chín người đều đã được dùng trong phát triển. Bộ 12 giải phẫu dự trữ vẫn niêm phong.

## Kiểm tra cùng chính sách trên P2

Ở bảy ca đủ điều kiện về nguồn gốc, cùng checkpoint hỗn hợp F đạt 2.258/4.827 bin tại ngưỡng 0,45, so với 2.149 của Wide replay và 3.146 của V4 A. So với Wide, F khôi phục 738 bin và làm mất 629 bin đúng. Chênh lệch trung bình theo ca là −0,31 điểm [−32,49; +29,84], nên mức tăng 109 bin gộp có độ bất định lớn. So với V4 A, F mất 888 bin ròng. Có thêm 829 bin thiếu đối sánh, chiếm phần lớn mức giảm. Mốc V4 A lịch sử 4.956/7.548 được tái tính riêng trên 12 ca. [Bảng P2 và phạm vi](integration/RESULTS.md)

Trên ảnh thật có tư thế đủ điều kiện, dùng ngữ cảnh với cùng checkpoint F làm F1 giảm 0,28 điểm ở robot và 1,32 điểm ở cầm tay. Ngữ cảnh tìm lại điểm trên đường chú giải đồng thời làm tăng số dự báo thiếu đối sánh. 1.049/2.353 khung robot vuông góc và 708/2.031 khung cầm tay dùng nhánh 2D dự phòng. Hai đối chứng Wide lịch sử đã được tính lại trên dự báo lưu. Cấu hình 0,0003 đạt 67,33% và 67,22%, cấu hình 0,001 đạt 70,25% và 66,22% trên hai giao thức tương ứng. [Kết quả thực](real/RESULTS.md)

## Xác minh sau khi sửa

Sửa riêng mục tiêu kề L5 vẫn cho 0 bin đúng ở 44 ca. Giữ bản sửa đó và cân bằng đóng góp theo lớp giúp F đúng phần ở 9.398 bin và đúng đồng thời ở 1.007/28.138 bin. F chỉ giữ 900/23.272 bin V34 từng đúng. F cân bằng lớp hơn G 102 bin, với KTC của chênh lệch trung bình theo ca từ −1,84 đến +2,86 điểm. Trên ảnh thật, F sửa đạt 61,67% ở robot và 60,25% ở cầm tay, đều thấp hơn Wide. P2 của bản sửa ở ngưỡng 0,45 cũng thấp hơn Wide. Các kết quả sửa được ghi riêng với cùng tiêu chí đánh giá. [Báo cáo sửa](repair/RESULTS.md)

## Thực thi và lưu vết

Đã hoàn tất 60 lượt fit mô phỏng B–G, 18 lượt fit ảnh thật ghép cặp, 15 lượt fit sửa mô phỏng và chín lượt fit sửa ảnh thật. A và V34 là phép tính lại dự báo lưu trữ. Sáu bộ dự báo gốc trên 44 ca và các seed đã khóa có đủ 528 lượt suy luận. Bản sửa mô phỏng có đủ 132 lượt suy luận ở ba nhánh kiểm tra. Tổng cộng 33 kiểm thử hồi quy đã đạt với môi trường của từng làn.

| Phần việc | Slurm và thứ tự |
| --- | --- |
| Dữ liệu và ứng viên mô phỏng | 56252910 → 56255011 |
| Pilot | 56255023 ở làn ảnh thật. 56256163 lỗi do biến đường dẫn bị ghi đè khi nạp môi trường. Bản sửa 56278208 kết thúc với mã 0:0. |
| B–G mô phỏng gốc | 56278260 huấn luyện → 56279087 suy luận → 56279088 chấm CPU |
| Hai mô hình ảnh thật và P2 gốc | 56278222 huấn luyện → 56278753 chấm CPU → 56279107 P2 |
| Bản sửa | 56283524 mô phỏng. 56283525 ảnh thật → 56283578 P2. |

Ngoài lần lỗi đường dẫn, toàn bộ job đã kết thúc với mã 0:0. Slurm đã cấp phát 1,834 giờ L4 và 4,037 giờ CPU. Đỉnh đồng thời là hai L4 và bốn CPU. Số giờ tính theo thời lượng cấp phát. [Nhật ký và giới hạn tài nguyên](coordinator/evidence/slurm.json), [hàm băm checkpoint gốc](coordinator/evidence/fit_receipts.json), [hàm băm checkpoint sửa](repair/evidence/balanced_fits.json)

Giữ V34 cho giải phẫu và giữ Wide làm đối chứng ảnh thật. Bằng chứng đã đủ để dừng việc tăng số đỉnh như một cách tự động cải thiện kết quả. Quyết định kế tiếp cần dựa trên chất lượng chọn điểm, nhận dạng phần và nối nhóm với xương cùng trên tập hiệu chuẩn. Giữ nguyên 12 giải phẫu dự trữ cho phép xác nhận sau khi một phiên bản đạt tiêu chí phát triển.
