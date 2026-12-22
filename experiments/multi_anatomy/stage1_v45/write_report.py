"""Render only measured aggregate results into a concise Vietnamese decision report."""

from .common import *


def main():
    a = read(CODE / "aggregate.json")
    e = read(CODE / "execution.json")
    t = read(CODE / "timing.json")

    def pct(v):
        return f"{100 * v:.2f}%"

    def diff(key):
        r = a["contrasts"][key]["lumbar"]
        lo, hi = r["CI"]
        return f"{100 * r['difference']:+.2f} điểm [{100 * lo:+.2f}, {100 * hi:+.2f}]"

    def count(k):
        return a["arms"][k]["lumbar"]["counts"]["joint"]

    winner = max(["A", "B", "C"], key=count)
    best_mask = max(["B", "C"], key=count)
    lines = [
        "# V45 SonoFormer-Mask",
        "",
        f"1. **F7 đúng miền có cải thiện J-Long/E2?** {'Có tăng điểm gộp' if count('A') > 15553 else 'Không tăng điểm gộp'}. Từ 15.553 lên {count('A'):,}/28.138 ô. Chênh lệch ghép cặp {diff('A minus V441')}. Phép thử đồng thời sửa nguồn F7 ngoài mẫu cho các tầng học kế tiếp.",
        f"2. **Mask trực tiếp có vượt baseline A?** Mask tốt nhất là {best_mask}, đạt {count(best_mask):,} ô, so với {count('A'):,} của A. Chênh lệch {diff(best_mask + ' minus A')}.",
        f"3. **Object-query attention có vượt mask MLP?** C đạt {count('C'):,}, B đạt {count('B'):,}. Chênh lệch {diff('C minus B')}. C có {t['parameters']['C']:,} tham số, B có {t['parameters']['B']:,}.",
        f"4. **Có vượt V34?** {'Có về điểm gộp' if count(winner) > 23272 else 'Chưa'}. Quy trình cao nhất là {winner}, đạt {pct(count(winner) / 28138)}, so với 82,71% của V34. Còn thiếu {max(0, 23918 - count(winner)):,} ô để đạt mục tiêu tối thiểu 85%.",
        "",
        "| Nhánh | Đúng thắt lưng | KTC 95% | Macro | Ca dưới 20% | Ô đúng V34 bị mất |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in a["arms"].items():
        lo, hi = r["lumbar"]["CI"]
        damage = a["contrasts"][k + " minus V34"]["lumbar"]["damage"]
        lines.append(
            f"| {k} | {count(k):,}/28.138 ({pct(count(k) / 28138)}) | {pct(lo)}–{pct(hi)} | {pct(r['lumbar']['macro'])} | {r['lumbar']['below'][0]} | {damage:,} |"
        )
    r = a["arms"][winner]["lumbar"]["counts"]
    fields = {
        "missing": "thiếu điểm tương ứng",
        "part_error": "sai phần giải phẫu",
        "side_error": "sai bên sau khi đúng phần",
        "wrong_level": "sai số sau khi đúng phần và bên",
        "unnumbered_after_part_side": "chưa có số sau khi đúng phần và bên",
    }
    worst = max(fields, key=lambda k: r[k])
    lines += [
        "",
        f"5. **Sai số nào còn lớn nhất?** Ở nhánh {winner}, {fields[worst]} chiếm {r[worst]:,} ô. Các nhóm lỗi này loại trừ nhau và cộng với số ô đúng thành đúng 28.138.",
        "6. **Nên dừng hướng nào?** Các nhánh không cải thiện điểm joint và không giữ được 99% ô đúng cũ không đủ điều kiện thay thế V34. Kết quả một cấu hình và một họ seed giới hạn kết luận về toàn bộ lớp kiến trúc. Không tăng kích thước mạng hay mở rộng bộ chọn ứng viên chỉ dựa trên IoU/độ thuần nhóm.",
        "",
        "## Phạm vi và chất lượng đo",
        "",
        "A là F7 + J-Long/E2 đúng miền, gồm cross-fit lồng ở F7 và J-Long. B là mask MLP trực tiếp. C là mask object-query attention. Cả ba dùng đúng cùng đỉnh F7 ở mỗi fold. Không thêm điểm hay điền hình học ẩn. F7 gốc của năm fold được giữ nguyên; các checkpoint F7 phụ chỉ tạo quan sát fitting ngoài mẫu.",
        "F7 là bộ dò mô phỏng, Wide trên siêu âm thật giữ nguyên. Không huấn luyện ảnh thật, không thực hiện robot hay thu nhận mới. Mười hai ca dự trữ giữ kín. Đây là 44 ca phát triển đã từng được dự án khảo sát. Các alias người giữa nguồn CT bổ sung còn chưa đầy đủ.",
        "IoU/precision/recall instance chỉ dùng các đỉnh đo có nhãn hợp lệ. Query chỉ có hỗ trợ chưa xác minh được báo riêng. Nhóm whole-vertebra của A được lấy từ số đốt xuất ra, nên nhóm chưa đánh số vẫn làm giảm khả năng phục hồi. Liên kết Sacrum–L5 được chấm qua nhóm xuất L5, dùng đa số owner tham chiếu; đây là phép đo đầu ra, không phải nhãn cạnh liên kết độc lập.",
        "Khoảng tin cậy dùng 10.000 bootstrap ghép cặp theo ca. Mỗi ca chỉ lấy dự đoán outer-test của fold tương ứng. Các điểm test được chấm sau khi chọn xong checkpoint trên validation. Không kết hợp các nhánh tốt nhất theo từng ca.",
        "",
        "## Huấn luyện và thực thi",
        "",
        f"Đã hoàn tất 5 fold A và 10 fit mask chính, mỗi fit mask 60 epoch. Có 25 fit J-Long, {sum(int(f['E2']['trained']) for f in e['folds'])} fit E2 và 50 fit F7 mới để loại ca khỏi mọi tầng học. Tái sử dụng 5 F7 đầy đủ. Đã dùng {e['slurm']['gpu_hours']:.2f} giờ GPU phân bổ và {e['slurm']['used_cpu_hours']:.2f} giờ CPU thực dùng; đỉnh {e['slurm']['peak_l4']} L4/{e['slurm']['peak_cpu']} CPU.",
        "Kiểm tra nhỏ đã học đúng hai vùng rời của cùng đốt, tách đốt kề, không phát thêm mask, không đổi loss khi hoán vị query và cho đúng quy ước L5/Sacrum. Khởi tạo query ban đầu làm C co cụm trên kiểm tra nhỏ. Khởi tạo trực giao sửa được trên cùng dữ liệu fitting. Hai job chuẩn bị đầu thiếu dự đoán validation của F7 đã được khôi phục bằng suy luận checkpoint cố định.",
        "Bộ mask giữ toàn bộ đỉnh đo. Mỗi đỉnh nhận tối đa một mask. Đánh số dựa trên Sacrum dự đoán và khoảng cách từ fitting; vị trí mơ hồ bị từ chối. Các ô chưa có số vẫn tính sai ở endpoint chính. Chỉ số trước mọi fallback được báo cáo. Không tự động thay thế V34.",
        "",
        "## Bảng các giai đoạn",
        "",
        "| Nhánh | Có điểm ≤2 mm | Đúng phần | Thêm đúng bên | Thêm đúng số | Đúng toàn miền | Điểm đo chưa có số |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in a["arms"].items():
        d = v["lumbar"]["counts"]
        full = v["full"]["counts"]
        lines.append(
            f"| {k} | {d['measured']:,} | {d['part_correct']:,} | {d['side_correct_after_part']:,} | {d['joint']:,} | {full['joint']:,}/82.788 | {d['measured_unnumbered']:,} |"
        )
    lines += [
        "",
        "[Số đếm, nhãn phần và IoU](aggregate.json) · [Phân rã lỗi](stages.csv) · [Epoch, checkpoint và Slurm](execution.json) · [Chi phí suy luận](timing.json) · [Đường học](learning-curves.png) · [Thay đổi tốt nhất](best-change.png) · [Thay đổi kém nhất](worst-change.png) · [Lệnh và quy tắc](README.md)",
        "",
    ]
    (CODE / "REPORT.md").write_text("\n".join(lines))
    detail = [
        "# V45 · Chỉ số trên cùng 44 ca và cùng hình học F7",
        "",
        "| Chỉ số | A | B | C |",
        "|---|---:|---:|---:|",
    ]

    def cells(name, fn):
        detail.append(
            "| "
            + name
            + " | "
            + " | ".join(str(fn(k, a["arms"][k])) for k in ["A", "B", "C"])
            + " |"
        )

    cells("F1 bề mặt ≤1 mm", lambda k, r: pct(r["surface_F1"]))
    cells(
        "Tương ứng ≤2 mm", lambda k, r: pct(r["lumbar"]["counts"]["measured"] / 28138)
    )
    cells(
        "Đúng phần khi đã đo",
        lambda k, r: pct(
            r["lumbar"]["counts"]["part_correct"] / r["lumbar"]["counts"]["measured"]
        ),
    )
    cells(
        "Đúng phần và bên, toàn mẫu số",
        lambda k, r: pct(r["lumbar"]["counts"]["side_correct_after_part"] / 28138),
    )
    cells(
        "Đúng bên TP/SAP đã đo",
        lambda k, r: pct(r["side_correct"] / max(1, r["lateral_support"])),
    )
    cells(
        "IoU mask trung bình, gồm bỏ sót", lambda k, r: pct(r["instances"]["mean_IoU"])
    )
    for threshold in [50, 75]:
        cells(
            "Instance precision tại IoU " + str(threshold / 100),
            lambda k, r: pct(
                r["instances"]["at" + str(threshold)]
                / max(1, r["instances"]["predicted"])
            ),
        )
        cells(
            "Instance recall tại IoU " + str(threshold / 100),
            lambda k, r: pct(
                r["instances"]["at" + str(threshold)]
                / max(1, r["instances"]["reference"])
            ),
        )
    cells(
        "Đúng số trên ô đã đánh số",
        lambda k, r: pct(r["level_correct"] / max(1, r["numbered"])),
    )
    cells(
        "Liên kết đầu ra Sacrum/L5 đúng / có phát / có tham chiếu",
        lambda k, r: " / ".join(map(str, r["qualified_Sacrum_L5_output"])),
    )
    cells(
        "Điểm đo thắt lưng chưa có số",
        lambda k, r: r["lumbar"]["counts"]["measured_unnumbered"],
    )
    cells("Thiếu tương ứng", lambda k, r: r["lumbar"]["counts"]["missing"])
    cells("Đúng toàn miền", lambda k, r: pct(r["full"]["counts"]["joint"] / 82788))
    cells("Anatomy macro thắt lưng", lambda k, r: pct(r["lumbar"]["macro"]))
    cells(
        "Ca dưới 20 / 50 / 80%", lambda k, r: " / ".join(map(str, r["lumbar"]["below"]))
    )
    for i, name in enumerate(["TP", "SAP", "SP", "Sacrum"]):
        cells(
            name + " P / R / F1",
            lambda k, r: " / ".join(pct(v) for v in r["classes"][i]),
        )
    detail += [
        "",
        "IoU dùng mask trên các đỉnh đo đã có nhãn. Query chỉ chạm vùng chưa xác minh được báo riêng, không tự gán là sai. Bên và số được gán hình học sau mask. Liên kết đầu ra kết hợp nhóm phát L5 đúng đa số với phần Sacrum dự đoán đúng đa số trên đỉnh có nhãn. Đây là phép kiểm tra đầu ra, chưa có nhãn cạnh nối độc lập.",
        "",
        "[KTC từng giai đoạn và chênh lệch ghép cặp](stage_intervals.csv) · [Số đếm đầy đủ](aggregate.json) · [Giờ tính toán và fit](execution.json)",
    ]
    (CODE / "METRICS.md").write_text("\n".join(detail) + "\n")


if __name__ == "__main__":
    main()
