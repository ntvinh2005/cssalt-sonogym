# V45 · Chỉ số trên cùng 44 ca và cùng hình học F7

| Chỉ số | A | B | C |
|---|---:|---:|---:|
| F1 bề mặt ≤1 mm | 98,97% | 98,97% | 98,97% |
| Tương ứng ≤2 mm | 99,39% | 99,39% | 99,39% |
| Đúng phần khi đã đo | 95,91% | 83,91% | 83,66% |
| Đúng phần và bên, toàn mẫu số | 79,22% | 82,98% | 82,38% |
| Đúng bên TP/SAP đã đo | 70,94% | 95,73% | 95,35% |
| IoU mask trung bình, gồm bỏ sót | 81,68% | 63,81% | 61,69% |
| Instance precision tại IoU 0,5 | 89,62% | 76,33% | 81,22% |
| Instance recall tại IoU 0,5 | 88,37% | 73,49% | 74,42% |
| Instance precision tại IoU 0,75 | 76,89% | 43,48% | 39,09% |
| Instance recall tại IoU 0,75 | 75,81% | 41,86% | 35,81% |
| Đúng số trên ô đã đánh số | 73,24% | 69,18% | 63,83% |
| Liên kết đầu ra Sacrum/L5 đúng / có phát / có tham chiếu | 39 / 39 / 44 | 27 / 33 / 44 | 29 / 37 / 44 |
| Điểm đo thắt lưng chưa có số | 1312 | 7605 | 5408 |
| Thiếu tương ứng | 172 | 172 | 172 |
| Đúng toàn miền | 82,58% | 78,97% | 78,54% |
| Anatomy macro thắt lưng | 56,05% | 43,39% | 44,67% |
| Ca dưới 20 / 50 / 80% | 12 / 17 / 27 | 13 / 25 / 37 | 13 / 23 / 39 |
| TP P / R / F1 | 93,12% / 97,08% / 95,06% | 86,87% / 78,14% / 82,27% | 85,67% / 78,08% / 81,70% |
| SAP P / R / F1 | 80,89% / 89,48% / 84,97% | 54,69% / 79,77% / 64,89% | 53,66% / 79,46% / 64,06% |
| SP P / R / F1 | 89,78% / 95,83% / 92,71% | 93,76% / 91,91% / 92,82% | 92,52% / 91,44% / 91,98% |
| Sacrum P / R / F1 | 99,33% / 95,52% / 97,39% | 98,59% / 96,72% / 97,65% | 98,68% / 96,19% / 97,42% |

IoU dùng mask trên các đỉnh đo đã có nhãn. Query chỉ chạm vùng chưa xác minh được báo riêng, không tự gán là sai. Bên và số được gán hình học sau mask. Liên kết đầu ra kết hợp nhóm phát L5 đúng đa số với phần Sacrum dự đoán đúng đa số trên đỉnh có nhãn. Đây là phép kiểm tra đầu ra, chưa có nhãn cạnh nối độc lập.

[KTC từng giai đoạn và chênh lệch ghép cặp](stage_intervals.csv) · [Số đếm đầy đủ](aggregate.json) · [Giờ tính toán và fit](execution.json)
