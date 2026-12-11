# SonoGym · Hai bước cạnh nhau trong Isaac Sim

1. Giải nén gói. Trong Isaac Sim, mở **File → Open** và chọn `s1391.usd` hoặc mã ca khác. Nếu dùng ZIP đầy đủ, các scene nằm trong thư mục `isaac-sim/`.
2. Trong menu camera của viewport, chọn **/World/Scan_and_3D**. Camera đặt sẵn nhìn cả hai bên. Nhấn **Play** trong timeline để phát.
3. **Trái** là lần quét đã lưu, gồm đường quét, vị trí tiếp xúc của đầu dò, mặt phẳng ảnh tại pose hiện hành và các điểm Model A từ khung đó. **Phải** là điểm hợp nhất tích lũy, rồi cụm và số đốt sống. Hai bên dùng cùng một trục thời gian. `SCENES.csv` ghi khung quét cuối, khung bắt đầu cụm và khung bắt đầu đánh số.
4. Trong **Stage**, chọn `/World/Reconstruction`. Ở **Property → Variants**, mục **Numbering** có `V14_1_A1`, `R2_G0`, `R2_H0` và các lựa chọn thử nghiệm tùy ca. Ở s1391, chuyển sang `V15_2_C1_U3` để xem bản đồ đã lưu đạt 884/885 điểm đúng. Số đúng và số đủ điều kiện nằm trong **Custom Data** của prim `Numbered`.
5. Màu các mức ở bước đánh số: L1 xanh ngọc, L2 xanh lam, L3 tím, L4 cam nhạt, L5 đỏ cam. Vàng là xương cùng; xám là chưa gán. Ở bước phân cụm, màu biểu diễn mã cụm giải phẫu.

Các scene USD phát pose và điểm trả về ở từng khung. Đám mây điểm bên phải được cập nhật tại tối đa 18 mốc hợp nhất, rồi hiện đầu ra phân cụm và đánh số đã lưu. Các bước có thể xem lại bằng cách kéo timeline; scene không chạy lại thu nhận hay mạng neural. Phiên bản web trong ZIP đầy đủ có B-mode đồng bộ từng khung và hợp nhất theo vị trí hiện tại trên thanh thời gian.
