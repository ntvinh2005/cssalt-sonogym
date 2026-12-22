# V44.1 · Tái đánh giá V34

So sánh hai quần thể mô phỏng riêng. Bộ 44 ca giữ nguyên 28.138 ô thắt lưng và 82.788 ô toàn miền. Bộ 33 ca lấy nguyên 27.668 khung đã thu ở V44. Các ca này thuộc tập huấn luyện của V44, nên không dùng điểm V44 trên chúng để đối chiếu khả năng khái quát. Không mở 12 ca dự trữ. Không huấn luyện lại V44.

## Quy trình

- `shared.py` xác minh niêm phong V32/V34, tái tạo tất cả bản đồ ứng viên V34 trên 44 ca và kiểm tra bằng nhau từng phần tử. Chấm lại bề mặt từ hàng dự đoán, điểm giải phẫu từ đám mây, phần, bên và số đốt. Đây là tái chạy quyết định trên các quan sát lưu trữ.
- `clouds.py` chạy lại hai bộ dò F7 và A2 trên ảnh công khai của trình mô phỏng. F7 dùng xác suất trong ±3 pixel, ngưỡng 0,53 và phép chiếu của từng ảnh. A2 dùng bản chụp cấu hình V3 và ngưỡng đã niêm phong 0,45. Hai đường đều ghép điểm ở 1,5 mm. Bản thử `ma0.npz` với ±2 pixel của bước chuẩn bị không dùng để báo cáo.
- `transfer.py` dùng quy trình cho ca mới của nhánh final/retrospective. Trên lưới F7, nó tính E0 từ J-Long và Official từ J0 rồi áp dụng đầu đồ thị R2. Trên lưới A2, nó khôi phục Primary, JLong, E3 và B2. Primary dùng chế độ nhân ma trận của bản V17 trên GPU. JLong và Primary dùng các ứng viên V27 và quyết định D0 của V28. V34 chỉ bỏ phiếu từ bản đồ được xuất của mỗi nguồn. Nếu hai lưới khác nhau và không có phiếu đủ điều kiện trên lưới gốc cho nhóm chưa có số, kết quả chính xác là E0-S1. Phép rút gọn chỉ dùng dự đoán. Chương trình đối chiếu với bản lưu trên 16 ca đã chạy qua nhánh final trước khi xử lý các ca mới.
- `prepare.py` chuẩn bị quan sát Dual và nhãn huấn luyện riêng. `reference.py` tái dựng độc lập mặt vỏ xương đầu tiên trong thể tích hợp lệ, giữ các tia có hồi âm theo quy tắc cũ, loại biên/mẫu mơ hồ và ô 3 mm có nhãn lẫn, ghép gần nhất trong 2 mm. Quy trình này dùng CT ở phía chấm điểm. Nó cũng đối chiếu nhãn huấn luyện ở từng đỉnh. Tham chiếu trên 44 ca dùng nguyên hiện vật niêm phong của V17.
- `refit.py` giữ nguyên năm phân hoạch V44. Mỗi fold có một J-Long huấn luyện lại từ đầu và bốn J-Long bỏ lần lượt một khối để tạo đầu vào ngoài mẫu cho E2. Bộ dò Dual cố định đã được huấn luyện trên người, không có ca mô phỏng nào trong nguồn huấn luyện. Không dùng hồ sơ người cho huấn luyện mới. So sánh Dual nhỏ và Dual mở rộng giữ nguyên bộ dò, thuật toán và quy tắc tạo fold. Khi thêm ca, bốn khối trong tập huấn luyện và số cập nhật theo epoch cũng thay đổi.
- `surface_fit.py` huấn luyện lại SurfaceUNet lịch sử từ đầu với 18 epoch, AdamW, 16 ảnh/batch, LR 0,001, weight decay 0,01. Dữ liệu là ảnh chuẩn hóa lưu FP16 của V44 và V3, chuyển về FP32 khi chạy. Các làn chọn epoch và ngưỡng chỉ lấy từ ca fitting. Giữ khoảng đệm vật lý 6 mm và loại khung trùng. Các ca validation và test ngoài được loại khỏi toàn bộ các bước đó.
- `composed.py` ghép bộ dò đã học lại với J-Long/E2 đã học trên lưới Dual của cùng fold. Hình học được dựng lại từ dự đoán trên chính khung kiểm tra. Đây là phép chuyển bộ phân loại giữa hai loại quan sát. Không có bộ chọn V34 sáu nguồn trong nhánh này.
- `ancestry.py` so mã ca, CT và dấu vân tay L5. `reporting.py` và `tables.py` tạo số tổng hợp và 10.000 lần bootstrap ghép cặp theo ca. Ảnh, điểm, định danh ca, hồ sơ từng ca và trọng số chỉ lưu ở kho nội bộ.

## Tái chạy trên HiPerGator

Cần quyền đọc các kho niêm phong V3, V10–V34, V42, V43.1 và V44 tại HiPerGator và môi trường trong `stage1_v43/simulation_data/environment.sh`. Chạy trong worktree riêng. Kiểm tra các job hiện có trước khi chạy lại. Mỗi chuỗi dưới đây giữ tối đa hai CPU và một L4. Biến chứa job ID được tạo từ Slurm, không điền ID của lần chạy cũ. Các bước chuẩn bị và tái tạo dự đoán dùng thư mục hiện vật riêng của worktree.

```bash
set -eu
cd "$(git rev-parse --show-toplevel)"
mkdir -p artifacts/stage1-v44-1
export SLURM_SUBMIT_DIR="$PWD"
j=experiments/multi_anatomy/stage1_v44_1/job.sh
SLURM_JOB_ID=metadata bash "$j" ancestry
a=$(sbatch --parsable "$j" shared)
b=$(sbatch --parsable --gpus=l4:1 "$j" prepare)
c=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$a":"$b" "$j" clouds)
d=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$a":"$b" "$j" refit)
e=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$c" "$j" transfer)
f=$(sbatch --parsable --dependency=afterok:"$e" "$j" reference)
g=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$f" "$j" surface_fit)
g2=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$d" "$j" surface_fit reverse)
r1=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$f":"$g" "$j" refit exact 0 1 2)
r2=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$f":"$g2" "$j" refit exact 3 4)
h=$(sbatch --parsable --gpus=l4:1 --dependency=afterok:"$r1":"$r2" "$j" composed)
last=$(sbatch --parsable --dependency=afterok:"$h" "$j" reporting)
# Khi job cuối kết thúc thành công, tạo phụ lục và sổ tài nguyên.
python3 experiments/multi_anatomy/stage1_v44_1/appendix.py
SLURM_JOB_ID=metadata bash "$j" receipts "$a" "$b" "$c" "$d" "$e" "$f" "$g" "$g2" "$r1" "$r2" "$h" "$last"
```

## Đọc các chỉ số

- F1 bề mặt dùng khoảng cách có hướng trong ảnh ở 1 mm, chỉ trên các khung có tham chiếu dương. Tia chưa biết không tham gia mẫu số precision. Tổng hợp micro từ các số đếm rồi mới tính F1.
- Chỉ số phần giải phẫu dựa trên bốn lớp TP, SAP, SP, Sacrum trên miền tham chiếu cố định. Thiếu tương ứng được tính là bỏ sót. Precision ở đây chỉ xét các ô tham chiếu có thể chấm.
- Bảng phân giai đoạn tách độ đúng có điều kiện (trên ô đã đo hoặc đã đúng phần/bên) và độ đúng tích lũy trên toàn mẫu số. Bên hình học độc lập chỉ xét TP/SAP đã đo. Đúng số có điều kiện trên các ô đã được đánh số được tách khỏi số ô chưa được đánh số.
- Để so chất lượng gom đốt bằng cùng định nghĩa, mỗi cặp ô thuộc cùng đốt tham chiếu được tính là một cặp dương. Nhóm dự đoán dùng các ô đã được gán cùng số, bỏ qua tên số khi so cặp. Các ô chưa gán vẫn làm giảm recall. Các cụm phần giải phẫu trong V34 và các nhóm của SonoFormer khác nghĩa nên không so trực tiếp F1 cụm gốc.
- Đánh giá liên kết đầu chuỗi bằng đốt đầu được xuất là L5. Thành công nếu trong các ô thắt lưng đã đo và mang số L5, đốt tham chiếu L5 chiếm nhiều ô hơn từng đốt khác. Báo cả mẫu số có phát số và mẫu số có quan sát L5 tham chiếu. Đây là thước đo liên kết đầu ra, không phải nhãn độc lập cho cạnh nối Sacrum. Bộ ô lịch sử không lưu nhãn cạnh đó.
- Khoảng tin cậy là percentile 95% theo ca ghép cặp (seed 61). Chênh lệch pooled cho trọng số theo số ô, macro cho trọng số bằng nhau ở mỗi ca. Chỉ so hai mô hình trên cùng danh sách ca. Các kết quả lịch sử là trên mô phỏng đã dùng để phát triển.

### Phạm vi từng thành phần

| Thành phần lịch sử | Chạy V34 đóng băng | So sánh huấn luyện lại trên năm fold |
|---|---|---|
| F7 và phép dựng đám mây D0 | Dùng checkpoint và ngưỡng lưu trữ | Huấn luyện F7 từ đầu trong từng fold, dựng lại hình học trên ảnh kiểm tra. |
| Bộ dò A2 và đám mây D1 | Chạy checkpoint A2 gốc | Không huấn luyện thêm A2. Khi thiếu nguồn Official cùng lưới D0, chỉ các nguồn D1 khác lưới không đủ điều kiện để V34 sửa số. |
| J-Long và quan hệ E2 | Chạy bộ trọng số, đầu quan hệ và tiên nghiệm thích hợp với nhánh lịch sử | Học lại J-Long trên tập đầy đủ và bốn tập bỏ khối. Học E2 với dự đoán ngoài mẫu. So sánh hai cỡ tập giữ nguyên bộ dò Dual. |
| J0, đầu đồ thị R2 và bộ chọn Official/G0 | Khôi phục J0, đầu hard, bộ chọn và các nguồn dẫn xuất | Đầu hard lịch sử dùng năm lượt quét nhắm đích hợp lệ. V44 không có loại lượt quét này trên 33 ca bổ sung. Nhánh đối chiếu không sao chép đầu hard, J0 hoặc bộ chọn G0 cũ. |
| E3, Primary, JLong và B2 trên D1 | Khôi phục các biểu diễn, giải V27 và xếp hạng V28 cho hai nguồn cần chúng | Không học lại bộ nguồn D1 và bộ xếp hạng sáu nguồn. Không có phép thử đúng quy tắc cho khả năng chúng thay đổi đầu ra khi nhánh Official thiếu. |
| Tiên nghiệm P2, điều kiện H3, offset hai bên V29/V30 và S1 | Dùng các hiện vật niêm phong | Các hiện vật và lựa chọn lịch sử có ca thuộc vai trò giữ lại của V44. Nhánh J-Long/E2 dùng tiên nghiệm fitting đơn thuần, bên hình học và phép gán số bảo thủ của bộ giải V42. |
| Phép sửa cuối V34 | Tái chạy quy tắc bỏ phiếu đã niêm phong | Thiếu bộ nguồn hợp lệ sau khi phân fold. Không gán tên V34 đầy đủ cho kết quả này. |

Trong nhánh ghép F7, F7, J-Long và E2 đều loại toàn bộ ca test và validation của fold. J-Long/E2 học trên đám mây của Dual, rồi được áp dụng lên đám mây F7 khi chấm. Do đó nhánh ghép không đo hiệu ứng huấn luyện chung tất cả thành phần trên cùng lưới F7.
