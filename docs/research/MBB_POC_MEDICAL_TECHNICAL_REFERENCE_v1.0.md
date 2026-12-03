Metadata
document_id
CSSALT-MBB-POC-MEDICAL-TECHNICAL-REFERENCE
version
1.0
effective_date
2026-12-03
language
vi
status
ACTIVE_FOR_SIMULATION_RESEARCH
researcher_approval
APPROVED_IN_CHAT
approval_scope
literature_grounded_simulation_POC_requirements
clinical_expert_review
NOT_PERFORMED

MBB trong SonoGym — Tài liệu tham chiếu y khoa và kỹ thuật cho POC
Phiên bản 1.0 · 03/12/2026 · CSSALT / SonoGym

Mục đích: chốt các định nghĩa và quy tắc nghiên cứu để agent có thể tiếp tục phát triển, rà soát nhãn và đánh giá mô phỏng bằng một bộ yêu cầu nhất quán.

Quyết định của người phụ trách: đã duyệt hướng nghiên cứu và cho phép dùng tài liệu khoa học để giải quyết các câu hỏi trước đây dự kiến hỏi clinician. Vì vậy, thiếu bác sĩ không còn là điều kiện mặc định buộc dừng công việc POC. Tài liệu này thay thế phần yêu cầu nghiên cứu và danh sách câu hỏi còn mở trong bản v0.1; bản cũ được giữ làm lịch sử.

Ý nghĩa của việc chốt: các câu C01–C11 đã có cách xử lý cụ thể trong mô phỏng. Việc chốt quy ước không tạo ra xác nhận lâm sàng cho một nhãn cá thể, dây thần kinh hay thủ thuật trên người.

Cách dùng nhanh
Đọc mục 1–3 để hiểu đúng đích nghiên cứu.
Dùng mục 5–7 khi tạo nhãn, chọn ảnh và phân tích lỗi.
Dùng mục 8–10 khi thiết kế candidate, xác nhận đa góc và đánh giá.
Dùng mục 11–13 để kiểm tra phạm vi kết luận, ghi báo cáo và giao việc cho agent.
Các ký hiệu MED, POC và PROJECT phân biệt kiến thức từ nguồn y khoa, lựa chọn kỹ thuật của dự án và hiện trạng được báo cáo.
Các mã như REF-03, MET-04 là quy tắc có thể trích dẫn trong kế hoạch, báo cáo và bình luận mã nguồn.
Dẫn chứng R1–R12 là y văn; P0–P4 là hồ sơ dự án. Các nguồn đầy đủ nằm ở cuối tài liệu.
1. Quyết định chung đã chốt
1.1. Phạm vi công việc
SCOPE-01 — Đích POC hiện tại. Hệ thống nghiên cứu việc tìm và xác nhận một vùng bề mặt xương liên quan đến đích MBB bằng ảnh siêu âm, pose đầu dò thực thi và hiệu chuẩn. Đầu ra là vùng 3D cùng bằng chứng, độ bất định và quyết định trả kết quả hoặc từ chối.

SCOPE-02 — Những kết quả phải tách biệt.

Kết quả	Điều được chứng minh khi đánh giá đạt
Phát hiện	Ảnh được nhận là có biểu hiện của đích nghiên cứu.
Định vị	Vùng được chọn khớp tham chiếu xương và bằng chứng ảnh theo giao thức.
Xác nhận đa góc	Các lượt quan sát thực thi khác nhau hỗ trợ cùng một vùng.
Tổng quát hóa	Kết quả duy trì trên giải phẫu chưa dùng để phát triển, theo phân hoạch đã khóa.
Thực hiện MBB	Cần thêm các endpoint về can thiệp; không được suy ra từ bốn hàng phía trên.
SCOPE-03 — Không còn cổng “phải có clinician” cho mô phỏng. Agent được dùng quy trình tham chiếu tạm thời trong tài liệu này để hoàn thành tác vụ nghiên cứu đã giao. Không yêu cầu người dùng tìm bác sĩ trước mỗi lượt rà soát nhãn, thu dữ liệu, huấn luyện hoặc đánh giá mô phỏng.

SCOPE-04 — Phạm vi quyền hạn. Tài liệu chốt yêu cầu nghiên cứu, không tự cấp quyền mở tập test dự trữ, thay toàn bộ nhãn, đổi nhánh triển khai hoặc chạy chiến dịch mới ngoài yêu cầu đang được giao. Tác vụ cụ thể và chỉ dẫn cập nhật của người dùng quyết định phạm vi thực thi.

SCOPE-05 — Cách diễn đạt kết quả. Dùng “định vị vùng xương tham chiếu trong mô phỏng phục vụ nghiên cứu MBB”. Khi đạt trên nhiều anatomy, bổ sung chính xác số ca, phân hoạch và điều kiện. Không đổi tên thành “đã tìm chính xác dây thần kinh”, “đã thực hiện MBB” hoặc “đã xác nhận an toàn lâm sàng”.

1.2. Ba loại căn cứ
Nhãn	Ý nghĩa	Ví dụ
MED	Quan hệ giải phẫu hoặc kết quả nghiên cứu có nguồn.	Tên nhánh thần kinh khác tên đốt sống mang mốc.
POC	Lựa chọn kỹ thuật được áp dụng trong mô phỏng.	Báo cáo khoảng cách 2 mm và 5 mm; giữ riêng vùng bất định.
PROJECT	Thông tin từ một phiên bản hoặc thí nghiệm dự án.	Ngưỡng M1 hoặc kết quả S2 tại commit đã dẫn.
Không biến một lựa chọn POC thành khuyến cáo y khoa chỉ vì nó xuất hiện cùng bảng với nguồn MED. Các giá trị PROJECT là ảnh chụp trạng thái ở phiên bản được dẫn, không phải khẳng định về mọi commit tương lai.

2. Cơ sở giải phẫu và đối tượng dự đoán
2.1. Từ vựng cần dùng thống nhất
Thuật ngữ	Nghĩa trong tài liệu
MBB — medial branch block	Phong bế nhánh trong của nhánh sau thần kinh sống.
TP — transverse process	Mỏm ngang.
SAP — superior articular process	Mỏm khớp trên.
IAP — inferior articular process	Mỏm khớp dưới.
Cổ bên SAP	Phần cổ ở mặt bên của SAP; không đồng nghĩa toàn bộ mỏm khớp.
Gốc TP	Phần TP nối với các thành phần phía sau đốt sống; khác phần mỏm nhô xa ra ngoài.
Lamina	Bản sống.
Facet joint	Khớp liên mỏm khớp giữa hai đốt sống.
Dorsal ramus / medial branch	Nhánh sau / nhánh trong của nhánh sau.
Echo	Hồi âm, tức tín hiệu phản xạ thể hiện trên ảnh siêu âm.
B-mode	Ảnh siêu âm độ sáng đang dùng trong dự án.
Core	Lõi vùng tham chiếu được giữ để giám sát và chấm hình học.
Uncertainty	Phần rìa hoặc diễn giải chưa đủ chắc chắn.
Candidate	Vùng ứng viên do mô hình hoặc thuật toán đề xuất.
MED — MBB và RFA khác nhiệm vụ. MBB được dùng trong đánh giá đau liên quan khớp facet và lựa chọn điều trị; RFA tạo tổn thương nhiệt ở nhánh thần kinh. Quy tắc về hướng điện cực RFA không tự trở thành quy tắc định vị bề mặt cho MBB. [R4, R6]

2.2. Tên đích của dự án
MED. Greher mô tả các đích xương trên L1–L5 tương ứng các nhánh trong T12–L4. Tran mô tả đường đi của nhánh trong dọc mặt bên cổ SAP và sự đổi hướng gần rãnh mammillary–accessory. Các nguồn hỗ trợ quan hệ vùng; không xác định mask CT của từng ca SonoGym. [R2, R6]

TARGET-01 — Bộ định danh bắt buộc cho tác vụ hiện tại:

target_id: RIGHT_L4_MB_RELATED_L5_BONY_REGION
body_side: RIGHT
supporting_vertebra: L5
neural_structure_of_interest: L4_DORSAL_RAMUS_MEDIAL_BRANCH
reference_object: PROVISIONAL_EXTERNAL_CORTICAL_SURFACE_REGION
region_description: superior_TP_root_to_lateral_SAP_neck_transition
direct_nerve_ground_truth: ABSENT
Tên mã là quy ước nghiên cứu. Không rút gọn thành “L5 nerve target”, vì có thể gây nhầm mức xương với mức thần kinh.

TARGET-02 — Định nghĩa vùng thao tác cho POC. Chọn vùng vỏ xương ngoài ở gốc phía trên TP L5 phải, tiếp giáp mặt bên cổ SAP L5, được nhận diện trên CT từng ca theo quy trình mục 5. Vùng này phải là một phần bề mặt có căn cứ giải phẫu; không phải toàn bộ TP, toàn bộ SAP hay mọi điểm giữa hai mask.

TARGET-03 — Không đồng nhất các đích.

Đối tượng được gọi tên	Quan hệ cần ghi nhớ
Vùng nghiên cứu hiện tại	Vùng xương trên L5 phải, liên quan nhánh trong L4 phải.
Khớp L4–L5	Thường xét các nhánh trong L3 và L4. R11
Khớp L5–S1	Thường xét nhánh trong L4 và nhánh sau L5. R12
Nhánh sau L5	Đi ở rãnh giữa SAP của S1 và cánh xương cùng; không thay bằng vùng TP–SAP L5 hiện tại. [R11, R12]
Một nhánh trong tham gia chi phối hai khớp lân cận theo mô tả giải phẫu kinh điển. Vì vậy, một vùng xương tìm được không đại diện cho toàn bộ các vị trí của một thủ thuật nhắm một khớp. R10

2.3. Vùng, điểm đại diện và bề mặt chưa quan sát
TARGET-04. Đầu ra chính được lưu như vùng hoặc tập điểm bề mặt có nguồn gốc. Có thể tính tâm, trung vị hoặc điểm đại diện để đo khoảng cách, nhưng đó là phép tóm tắt vùng.

Không bắt buộc ép mọi phần khác nhau của cùng một cấu trúc về một điểm 3D duy nhất. Nếu một phương án chỉ trả một điểm, phải công khai đó là biểu diễn điểm và giữ vùng ảnh đã tạo ra điểm ấy.

TARGET-05. Bề mặt được nội suy hoặc hoàn thiện từ prior phải mang nhãn “suy ra”. Không trộn nó với bề mặt được ảnh trực tiếp hỗ trợ. Trung điểm của hai mask, đường ngắn nhất giữa mask hoặc vùng nằm trên mesh không tự chứng minh đúng tiểu vùng giải phẫu.

TARGET-06. Bên phải là bên phải của cơ thể trong hệ tọa độ đã kiểm tra. Không suy bên cơ thể từ phía phải trên màn hình, dấu của một trục robot hoặc một ảnh đã lật.

3. Sai số: y văn nói gì và POC quyết định gì?
3.1. Các số liệu có thể dùng làm căn cứ
Đây là số liệu của nghiên cứu gốc, không phải ngưỡng triển khai robot.

Nguồn	Thiết kế và kết quả liên quan	Cách sử dụng
Greher 2004a R1	Phần bệnh nhân: 28 block ở 5 người; 25 vị trí đúng. Ba vị trí lệch trong 5 mm đã được chỉnh lại sau kiểm tra fluoroscopy.	Không diễn giải 5 mm là sai số được chấp nhận nguyên trạng.
Greher 2004b R2	50 tiếp cận ở 5 thi thể: 45 đầu kim đúng, 5 trong 5 mm; cản quang tới vùng đích ở 47/50.	Gần đích và có phân bố tới đích là hai endpoint khác nhau.
Shim 2006 R3	101 block ở 20 người: 101 đúng mức, 96 đúng vị trí; hai trường hợp có cản quang vào mạch.	Đúng mức, đúng vị trí và xác minh can thiệp phải tách riêng.
Rauch 2009 R5	84 block ở 20 người béo phì; 52/84 đạt tiêu chí đặt kim. Độ sâu trung bình 76 ± 15 mm.	Khả năng quan sát phụ thuộc điều kiện; không dùng 76 mm làm cutoff.
Trong R2, ba lần cản quang không tới vùng đích được tác giả quy cho vị trí kim không chính xác. Kết quả này không xác lập bán kính chấp nhận chung cho định vị bằng AI.

MED — Kết luận của rà soát có mục tiêu. Trong các nguồn đã kiểm tra, chưa tìm thấy tiêu chuẩn phổ quát quy định mô hình định vị landmark MBB được phép sai 2 mm hoặc 5 mm. Các nghiên cứu đầu kim không xác lập độ đúng của nhãn bề mặt CT trong dự án.

3.2. Chốt các mức đo kỹ thuật
TOL-01 — Đã chốt cho POC:

Đại lượng	Quyết định v1.0	Ý nghĩa
Khoảng cách tới core ≤ 2 mm	Mức báo cáo kỹ thuật chính.	Giữ tính so sánh với lịch sử.
Khoảng cách tới core ≤ 5 mm	Mức báo cáo bổ sung.	Cho thấy độ nhạy khi nới khoảng cách.
Đường cong khoảng cách	Nên báo ở 1, 2, 3 và 5 mm khi dữ liệu cho phép.	Tránh kết luận chỉ từ một cutoff.
Dung sai lâm sàng	Chưa xác lập trong phạm vi POC.	Không suy ra từ ba hàng trên.
Hai mức 2/5 mm không thay cho điều kiện đúng mức, đúng bên, đúng tiểu vùng và có bằng chứng. Không tạo vùng “đúng” bằng cách giãn core tới khi chứa dự đoán đang sai.

TOL-02 — Bốn phép đo không hoán đổi được:

Candidate tới vùng xương tham chiếu.
Candidate tới echo đúng vùng trong ảnh.
Đầu kim tới vị trí được hoạch định hoặc xác minh.
Sự phân bố thuốc và tác động lên cấu trúc thần kinh.
POC hiện tập trung vào hai phép đo đầu.

3.3. Không suy dung sai từ thuốc hoặc độ phân giải
MED. Nghiên cứu Tran 2026 dùng 20 lượt tiêm trên hai thi thể, phân tích được 19; 18/19 nhuộm nhiều nhánh thần kinh. Quy trình nghiên cứu dùng 0,25 mL cản quang rồi 0,25 mL chất nhuộm. Nhuộm màu không tương đương phong bế chức năng trên người sống. R8

TOL-03. Không đổi thể tích thành bán kính hình cầu rồi gọi đó là khoảng được phép sai. Tài liệu này không đặt liều thuốc hay thông số kim.

TOL-04. Bước mẫu CT, kích thước pixel siêu âm, sai số phép chiếu và bất định của nhãn là những đại lượng khác nhau. Phép chiếu tái lập tới 0,00004 mm không làm một nhãn CT lấy mẫu thưa trở nên chính xác tới mức đó.

Các số 0,191 mm hoặc 0,423 mm trong báo cáo dự án được hiểu là khoảng cách tính toán tới tham chiếu cụ thể; chúng không chứng minh độ chính xác thần kinh dưới milimét. P4

3.4. Hướng sai lệch
TOL-05. Báo cáo các thành phần trái–phải, trước–sau, đầu–chân trong hệ tọa độ giải phẫu chỉ ở evaluator. Nếu bề mặt đủ tin cậy, có thể tách thành phần vuông góc và dọc bề mặt.

Không chọn một hướng làm “an toàn hơn” hoặc cho phép sai nhiều hơn khi chưa có nghiên cứu xác minh. Nếu điểm gần nhất không duy nhất, pháp tuyến không ổn định hoặc hệ trục chưa kiểm tra, ghi rõ giới hạn thay vì tạo một vectơ chính xác giả.

4. Đóng 11 câu hỏi từng dự kiến hỏi clinician
Tất cả các câu dưới đây có trạng thái POC_DECISION: CLOSED_FOR_SIMULATION. “Đã đóng” nghĩa là agent có quy tắc để làm việc; không có nghĩa mọi giả thuyết sinh học đã được chứng minh.

ID	Câu hỏi	Quyết định áp dụng cho POC	Căn cứ / quy tắc
C01	Vùng xương chọn có phù hợp không?	Dùng vùng chuyển tiếp theo TARGET-02. Từng ca phải qua rà soát CT; tài liệu không tự duyệt từng voxel.	MED [R2, R6]; TARGET-01–05, REF-01–06.
C02	Gọi tên mức như thế nào?	Ghi riêng L4 medial branch, xương L5 và bên phải. Không suy cả ba từ tên “L5 target”.	MED [R2, R10–R12]; TARGET-01–03.
C03	Chấp nhận sai số bao nhiêu?	Dùng 2/5 mm như thước đo kỹ thuật. Không đặt dung sai lâm sàng giả định.	TOL-01–04; [R1–R3].
C04	Các hướng sai có khác nhau không?	Đo hướng và phân loại cấu trúc bị nhầm; chưa gán giới hạn an toàn theo hướng.	TOL-05; MED R6, POC.
C05	Core và uncertainty định nghĩa ra sao?	Chú giải vỏ xương trên lát gốc, giữ lõi bảo thủ có đồng thuận; rìa chưa rõ giữ riêng.	REF-01–06, POC có căn cứ giải phẫu.
C06	Dấu hiệu B-mode nào đủ?	Xét riêng ngữ cảnh mức/bên, vùng bề mặt, echo tương ứng và tính nhất quán. Một vệt sáng hoặc peak cao chưa đủ.	OBS-01–06, CAND-01–04; R1.
C07	Cần góc nhìn nào?	Phối hợp ngữ cảnh dọc với quan hệ ngang/chếch và xác minh cục bộ. Không áp một chuỗi góc cố định từ tài liệu lên mọi anatomy.	VIEW-01–04; R1.
C08	Khi nào không đánh giá được?	Tách lỗi dữ liệu, thiếu tham chiếu, chưa rõ khả năng quan sát, model bỏ sót và model từ chối.	OBS-01–06, MET-01–08.
C09	Dễ nhầm với cấu trúc nào?	Chấm sai mức, sai bên, sai tiểu vùng, lệch bề mặt và thiếu echo mục tiêu; có mục UNKNOWN.	ERR-01; [R6, R10, R11], hồ sơ P1.
C10	Bao nhiêu ảnh là đủ?	Đủ khi có gói bằng chứng truy vết được theo nhiệm vụ. Số frame lớn không tự thay cho ngữ cảnh hoặc góc nhìn có thông tin.	VIEW-01–04, PACK-01, POC.
C11	Cần gì để đi ra ngoài mô phỏng?	Tiếp tục mô phỏng bằng tham chiếu tạm thời; đánh giá dữ liệu thật, giải phẫu thần kinh và can thiệp là các bước riêng trong nghiên cứu sau.	EXT-01–03; [R3, R4, R7].
Thay đổi so với v0.1: yêu cầu D10 chờ clinician được thay bằng quy trình rà soát POC dưới đây. Nguyên tắc D11 vẫn giữ: định nghĩa và giả thuyết của thí nghiệm phải rõ trước triển khai; tài liệu này đã chốt phần yêu cầu chung, không tự chứng minh một công thức xếp hạng chưa được thử.

5. Tham chiếu CT và nhãn khi không có clinician
5.1. Cấp độ tham chiếu được phép dùng
REF-01. Nhãn đã rà soát theo tài liệu này mang tên:

AI_REVIEWED_PROVISIONAL_BONY_REFERENCE
CLINICAL_EXPERT_REVIEW = NOT_PERFORMED
CLINICAL_TARGET_VALIDATION = NOT_ESTABLISHED
Có thể dùng nhãn ấy cho huấn luyện, hiệu chỉnh và đánh giá mô phỏng trong phân hoạch phù hợp. Không cần đổi thành “clinician-approved” để được làm tiếp.

5.2. Quy trình rà soát POC
REF-02 — Các bước cần hoàn thành:

Kiểm tra định danh ca, nhãn L5, bên, đơn vị, affine và quan hệ ảnh gốc–ảnh cắt. Nếu chỉ có crop, ghi nguồn xác định mức đốt sống.
Xem CT không chú thích trước; đối chiếu các lát liên tiếp ở ít nhất hai mặt phẳng, thêm mặt phẳng thứ ba và mesh để làm rõ khi cần.
Xác định gốc TP và cổ bên SAP trên vỏ xương ngoài; kiểm tra vùng được chọn có liên hệ với định nghĩa TARGET-02.
Thực hiện hai lượt chú giải riêng trước khi đối chiếu. Khi dùng hai agent, giữ riêng kết quả ban đầu và ghi rõ đều là AI.
Đối chiếu vùng, điểm nguồn và lý do ranh giới. Giữ phần đồng thuận có căn cứ thành core; phần bất đồng hoặc ảnh không hỗ trợ đủ thành uncertainty.
Kiểm tra sai lệch tọa độ, điểm nằm sâu trong xương/ngoài bề mặt và vùng nằm trên cấu trúc khác.
Niêm phong phiên bản, tệp điểm/mask, manifest, hash và biên bản quyết định trước khi chấm mô hình.
Hai agent có thể có cùng thiên lệch. “Hai lượt độc lập” chỉ mô tả cách làm việc không nhìn kết quả của nhau; không đồng nghĩa hai chuyên gia lâm sàng độc lập.

5.3. Quy tắc biên và đồng thuận
REF-03. Tạo hoặc sửa nhãn không được dựa vào candidate của mô hình đang cần đánh giá. Không xem dự đoán trước rồi dịch core để nó trở thành đúng.

REF-04. Không có mask, diện tích, số điểm hoặc dải giãn tính bằng milimét nào trong tài liệu y khoa được áp đặt như chuẩn cho mọi anatomy. Ranh giới theo CT của từng ca; mọi phép co/giãn là thao tác kỹ thuật phải ghi tham số và kiểm tra.

REF-05. Nếu đã khóa cổng P95 hai bộ nhãn ≤ 3,00 mm, phải giữ giá trị thật khi chấm cổng đó. Cổng này đo đồng thuận kỹ thuật, không phải sai số được y khoa cho phép. Không làm tròn 3,0301 thành 3,00 để đổi verdict. Có thể nghiên cứu tiêu chí khác trong phiên bản mới, với lý do và đối chứng được khai báo trước.

REF-06. Đồng thuận không cứu được nhãn đặt sai cấu trúc. Một core nằm trên mesh L5 vẫn có thể ở sai tiểu vùng. Nếu không phân giải được ranh giới, có thể giữ ca cho chẩn đoán hoặc phần dữ liệu đủ chắc chắn; không ép toàn bộ ca thành nhãn đúng hoặc sai.

5.4. Áp dụng cho các ca đang chờ
Thông tin sau lấy từ hồ sơ người dùng và bản v0.1, không phải một lượt đọc lại CT mới trong tài liệu này. P0

Ca	Cách xử lý từ thời điểm v1.0
s0629	Có thể hoàn thành rà soát POC theo REF-02 và khóa nhãn validation mô phỏng; không tiếp tục chờ clinician chỉ vì thiếu người. Đạt đồng thuận hình học chưa tự thay cho lượt rà soát đó.
s0461	Vẫn cần giải quyết bất đồng ranh giới. P95 khoảng 3,0301 mm chưa đạt cổng 3,00 mm cũ. Không tự duyệt sau khi đọc tài liệu này.
s1371	Cần giải quyết khác biệt cổ SAP so với phần thấp/ngoài ở gốc TP. Giữ vùng chưa rõ ở trạng thái bất định.
Các ca đã duyệt POC	Giữ phiên bản cũ để tái lập. Chỉ tạo phiên bản sửa khi có bằng chứng cụ thể, kèm bảng thay đổi từng điểm/vùng.
5.5. Hồ sơ bắt buộc của một nhãn
reference_record:
  anatomy_id: "<case>"
  reference_id: "<stable_id>"
  reference_version: "<version>"
  supporting_vertebra: L5
  body_side: RIGHT
  core_file: "<path>"
  uncertainty_file: "<path>"
  coordinate_frame: "<frame_name>"
  units: mm
  native_image_spacing_mm: "<actual_values>"
  source_image_hash: "<sha256>"
  annotation_method: "<manual_or_AI_assisted>"
  reviewers_and_model_versions: "<actual_records>"
  review_status: "<ACCEPTED_POC | REVISION_REQUIRED | UNRESOLVED>"
  model_predictions_hidden_during_review: true
  clinical_validation: NOT_ESTABLISHED
Nếu dữ liệu thực tế không đáp ứng một trường, ghi thiếu; không điền true hoặc tên reviewer giả cho đủ biểu mẫu.

6. Khả năng quan sát trên siêu âm
6.1. Chuỗi kiểm tra đúng
OBS-01. Evaluator kiểm tra các tầng khác nhau:

Tầng	Câu hỏi
Hình học	Vùng tham chiếu có giao mặt phẳng ảnh không?
Trường nhìn	Phần giao có nằm trong vùng ảnh thực sự lấy mẫu không?
Che khuất	Có xương gần đầu dò hơn che phần cần quan sát không?
Tín hiệu	Có hồi âm tương ứng với phần tham chiếu theo labeler đã khóa không?
Ngữ cảnh	Có căn cứ phân biệt với mức hoặc bề mặt cạnh tranh không?
Mặt phẳng đi qua core không tự biến ảnh thành positive. Pixel có echo từ xương khác cũng không chứng minh target đang hiện.

6.2. Nhãn và cách dùng
OBS-02. Giữ taxonomy hiện hành và phiên bản labeler. Tên bên dưới là ý nghĩa chuẩn; nếu code dùng tên khác, ghi bảng ánh xạ thay vì âm thầm đổi dữ liệu.

Trạng thái	Supervision đích	Cách báo cáo
TARGET_VISIBLE	Dương khi echo đạt chuẩn.	Nhóm trực tiếp.
TARGET_PARTIALLY_VISIBLE	Dương ở phần thực sự được hỗ trợ; vùng không biết được mask riêng.	Nhóm một phần, tách với trực tiếp.
TARGET_OCCLUDED	Không ép làm nhãn âm đích.	Chẩn đoán; ghi các lần model vẫn nhận.
VISIBILITY_UNCERTAIN	Loại khỏi target loss và mẫu số nhãn chắc chắn.	Bất định, báo số lượng.
TARGET_OUT_OF_PLANE	Có thể là âm cho nhiệm vụ “đích được biểu hiện trong ảnh”, nếu labeler và calibration hợp lệ.	Không có tọa độ đích quan sát được để chấm định vị ảnh.
TARGET_OUT_OF_FOV	Tương tự ngoài mặt phẳng.	Không đồng nghĩa đích không tồn tại trong cơ thể.
Không tự đổi một ảnh âm đã khóa thành occluded chỉ vì model đoán dương; cũng không đổi occluded thành âm để thuận tiện huấn luyện.

OBS-03. “Echo đạt chuẩn” là định nghĩa của evaluator mô phỏng, không phải kết quả khám của bác sĩ. Lưu cả echo được xác định bằng tham chiếu offline và đặc trưng mà actor thực sự quan sát; không gọi chúng là cùng một phép kiểm chứng.

OBS-04. Bằng chứng hồi âm liên tục toàn bộ đường TP–SAP trong một ảnh không phải yêu cầu y khoa được thiết lập bởi các nguồn đã rà soát. Có thể nghiên cứu độ liên tục như đặc trưng; không áp nó như điều kiện bắt buộc cho mọi phương pháp POC. Bỏ điều kiện này cũng không tự làm ứng viên đúng.

OBS-05. Không thấy target trong những pose đã thử chỉ chứng minh thiếu bằng chứng trong phạm vi khảo sát. Phải phân biệt: không tới được pose, chưa vào trường nhìn, bị che, không đủ tín hiệu, và model bỏ sót tín hiệu có sẵn.

OBS-06. Hash mới, speckle khác và ảnh trông khác không tự tạo thêm bằng chứng giải phẫu. Ngược lại, lặp đúng dữ liệu có thể cần để kiểm tra tái lập nhưng không được tính như một góc nhìn mới.

6.3. Bằng chứng từ mặt cắt
MED. Nghiên cứu Greher phối hợp mặt cắt dọc để nhận diện mức và mặt cắt ngang để quan sát quan hệ xương cục bộ. Nghiên cứu không định nghĩa số frame xác nhận hoặc dung sai đồng thuận của robot. R1

VIEW-01 — Thiết kế cho POC:

Vai trò của ảnh	Thông tin mong muốn	Điều không được suy ra
Chuỗi ngữ cảnh dọc	Quan hệ các mức, mốc tham chiếu, cấu trúc lặp lại.	Nhìn thấy một mỏm khớp chưa xác nhận riêng cổ SAP đích.
Ảnh ngang/chếch cục bộ	Quan hệ gốc TP, SAP và bề mặt cạnh tranh.	Hai vùng sáng gần nhau chưa đủ đặt tên giải phẫu.
Ảnh xác minh cục bộ	Bằng chứng mới hỗ trợ cùng một vùng 3D.	Hai dự đoán đồng thuận chưa chứng minh đúng thần kinh.
VIEW-02. Ghi riêng hướng mặt phẳng, hướng dịch chuyển và cấu trúc muốn quan sát. “Transverse process” là tên mỏm ngang; không có nghĩa đầu dò đang tạo mặt cắt ngang.

VIEW-03. Chọn bước quét để giải quyết một thiếu hụt cụ thể: vào trường nhìn, phân biệt mức, quan sát vùng cạnh tranh hoặc lấy góc xác minh. Không tăng số frame một cách không có giả thuyết.

VIEW-04. Số lượng ảnh tối thiểu, góc quay và độ dịch là tham số của giao thức thử nghiệm. Không có nguồn y khoa được kiểm tra nào quy định 2 ảnh, 1°, 2 mm hoặc 3 cột echo là chuẩn chung cho MBB.

7. Ranh giới thông tin và các lỗi cần phân loại
7.1. Actor được nhận gì?
Actor là thành phần đang suy luận hoặc điều khiển tìm đích. Evaluator là thành phần chấm sau khi dự đoán đã khóa.

Dữ liệu	Actor	Tạo dataset / evaluator offline
B-mode hiện tại và lịch sử hợp lệ	Được	Được
Đầu ra model đã huấn luyện	Được	Được
Pose robot thực thi, timestamp, hiệu chuẩn hợp lệ	Được	Được
Stage 1 do actor hợp lệ tạo	Được, phải ghi nguồn	Được
CT cá thể, mesh và mask giải phẫu thật	Không	Được theo mục đích nghiên cứu
Tọa độ core của ca đang đánh giá	Không	Được
Nhãn visible/occluded sinh từ simulator	Không dùng làm bằng chứng online	Được
Vùng được evaluator xác nhận là đúng L5/đúng target	Không	Được để chẩn đoán/chấm
Prior học trên ca huấn luyện	Có thể, nếu công khai và tách ca	Được
INFO-01. Một trường đổi tên thành “pose tương đối”, “L5 context” hoặc “public reference” vẫn không hợp lệ nếu bên trong sử dụng tọa độ target/CT đặc quyền của ca.

INFO-02. CT được phép hướng dẫn thu dataset offline. Lượt thu đó phải gọi là thu có hướng dẫn từ tham chiếu; không dùng nó làm bằng chứng robot tự tìm đích.

INFO-03. Việc simulator nạp được anatomy mới không chứng minh Stage 1 đã tìm được mức trên anatomy ấy. Nếu dùng lại tham chiếu Stage 1 hoặc cung cấp một vùng khởi đầu, báo kết quả Stage 2 là có điều kiện trên đầu vào đó.

INFO-04. Các đối chứng Oracle hoặc tọa độ cố định B0 là công cụ phân tích giới hạn thông tin. Không yêu cầu một actor không được biết target phải đánh bại đối chứng được biết tọa độ target để đủ tư cách nghiên cứu. Chúng cũng không được coi là baseline triển khai hợp lệ.

INFO-05. Niêm phong dự đoán trước khi ghép với tham chiếu để chấm. Sau khi xem kết quả để sửa phương pháp, dữ liệu đó thuộc phát triển ở vòng tiếp theo; niêm phong không biến nó trở lại tập test mới.

7.2. Phân loại lỗi
ERR-01. Lưu các cờ riêng, cho phép nhiều cờ cùng đúng. Không buộc một nguyên nhân duy nhất nếu chưa tách được.

Mã	Ý nghĩa
WRONG_LEVEL	Bề mặt hoặc cấu trúc thuộc mức khác.
WRONG_SIDE	Sai bên cơ thể.
WRONG_SUBREGION	Đúng đốt sống nhưng ở phần không phải vùng tham chiếu.
OFF_SURFACE	Dự đoán không khớp bề mặt mà ảnh thực sự hỗ trợ.
NO_TARGET_ECHO	Gần core nhưng thiếu hồi âm của target theo evaluator.
CANDIDATE_MISSING	Không có ứng viên hợp lệ gần target trong tập được xét.
RANKING_ERROR	Có ứng viên đúng nhưng chọn ứng viên khác.
CONFIDENCE_REJECTED	Ứng viên phù hợp bị ngưỡng confidence loại.
EXTENT_REJECTED	Bị tiêu chí kích thước/phạm vi vùng loại.
CONFIRMATION_FAILED	Chưa đủ đồng thuận hoặc có giả thuyết cạnh tranh.
ACQUISITION_FAILED	Không có ảnh hợp lệ do không thực hiện được pose, lỗi đồng bộ/hiệu chuẩn hoặc dữ liệu hỏng.
TARGET_NOT_COVERED	Ảnh hợp lệ nhưng lượt quét chưa đưa được vùng đích vào mặt phẳng hoặc trường nhìn; giữ vai trò âm/quan sát theo OBS-02.
REFERENCE_UNRESOLVED	Tham chiếu/tiểu vùng chưa đủ căn cứ để chấm.
UNKNOWN	Dữ liệu không đủ để gán nguyên nhân.
Các lớp xương cạnh tranh hữu ích gồm đốt trên/dưới, TP xa gốc, SAP ngoài vùng cổ mục tiêu, IAP, lamina và cấu trúc xương khác xuất hiện trong ảnh. Không gán “lamina luôn là âm” chỉ theo tên nhãn: taxonomy cũ có thể chia đoạn chuyển tiếp thành một nhãn khác. Vị trí và tham chiếu bề mặt quyết định việc chấm. [P0, P1]

8. Candidate: sinh vùng, xếp hạng, nhận và xác minh
8.1. Đường cơ sở hiện tại
PROJECT. Theo phiên bản kỹ thuật đã đối chiếu trong bản v0.1, M1/S2 sinh heatmap bằng sigmoid; chọn peak lớn nhất; lấy thành phần liên thông quanh peak ở mức 60% giá trị peak; tính tâm có trọng số và extent. Confidence là giá trị peak. Ngưỡng M1 lịch sử là 0.6232048869132996; giới hạn extent là 6 mm. [P0, P2]

Đây là mô tả đường cơ sở, không yêu cầu mọi mô hình tương lai phải dùng cùng cách tạo candidate. Khi dùng, agent phải kiểm tra commit/config thực tế.

CAND-01. Confidence của heatmap là điểm do mô hình học. Nó không tự là xác suất ứng viên đúng giải phẫu hoặc xác suất MBB thành công.

CAND-02. Tách bốn bước trong báo cáo:

Sinh ứng viên có thể chứa đích.
Xếp hạng để chọn ứng viên.
Quyết định nhận theo ngưỡng đã hiệu chỉnh.
Xác minh bằng các lượt quan sát khác.
Chỉ hạ ngưỡng không chứng minh bước 1 hoặc 2 đã tốt hơn.

CAND-03. Nếu bổ sung tín hiệu nhận diện L5 để xếp hạng, tín hiệu ấy phải liên quan đến từng candidate và có nguồn actor được phép dùng. Nhân mọi candidate với cùng một hệ số “đang ở L5” không thay đổi thứ hạng.

CAND-04. Top-k chứa ứng viên gần tham chiếu chỉ là khả năng sẵn có của bộ sinh ứng viên. Actor không được dùng nhãn đúng để chọn phần tử trong top-k. Nếu thay thuật toán lấy top-k, phải ghi đó là một cấu hình khác.

8.2. Thí nghiệm tiếp theo nên cô lập vấn đề nào?
POC — Định hướng đã có căn cứ, chưa phải kết quả: giữ bộ sinh candidate làm đối chứng, kiểm tra xem bằng chứng quan sát được về mức và bề mặt có cải thiện thứ hạng ở cùng mức báo sai hay không. Nếu candidate đúng không tồn tại, cần điều tra nhận diện/dữ liệu trước; một bộ xếp hạng không tạo được ứng viên bị thiếu.

Không áp ngay một tổng trọng số của confidence, “L5 score” và echo rồi coi đó là y khoa. Công thức, cách chuẩn hóa và hiệu chỉnh phải được xác định trong thí nghiệm cụ thể. CT chỉ được dùng để đo giới hạn Oracle offline.

8.3. Xác nhận đa góc và A4
CONF-01. Với đối chứng A4 hiện hành, ảnh phát hiện chỉ tạo đề xuất và dẫn robot đến vùng khảo sát. Chỉ các ảnh xác minh cục bộ đủ điều kiện mới góp vào vùng cuối. P4

CONF-02. Giữ các quan sát gắn đúng ứng viên nguồn, lượt xác minh và giả thuyết. Không gom hỗ trợ của nhiều vùng không tương thích thành một vùng “đủ số ảnh”.

CONF-03. Sự đồng thuận 3D đo tính nhất quán. Các dự đoán cùng sai có thể đồng thuận; vì vậy phải chấm tính đúng giải phẫu offline riêng.

CONF-04. Gọi các pose thỏa tiêu chí khác nhau là “góc nhìn phân biệt”. Không gọi chúng là các mẫu thống kê độc lập chỉ từ hash mới hoặc một ngưỡng dịch/xoay.

CONF-05. Mức đồng thuận 2 mm, giới hạn vùng 6 mm và các điều kiện A4 đã khóa là tham số kỹ thuật. Giữ chúng cho đối chứng lịch sử. Khi sửa, tạo cấu hình và kết quả mới; không cập nhật ngầm để làm lượt cũ thành công.

CONF-06. Một đặc trưng echo có thể dùng để xếp hạng hoặc loại dữ liệu kém, nhưng echo xương bất kỳ gần heatmap không đủ làm chứng cứ đúng target. Không phục hồi một cổng TP dọc cũ chỉ vì tên nó nghe hợp giải phẫu; phải chứng minh nó hoạt động trên dữ liệu và mục tiêu hiện tại.

9. Định nghĩa đánh giá bắt buộc
Các công thức dưới đây là quy ước kỹ thuật v1.0. Khi tái lập lịch sử, giữ metric cũ song song và ghi khác biệt; không thay kết quả lịch sử bằng metric mới.

9.1. Khoảng cách và tính đúng
Cho một ảnh i:

c_i: điểm đại diện candidate sau phép chiếu hợp lệ.
R_i: core tham chiếu đúng ca, đúng phiên bản.
E_i: tập echo mục tiêu đạt chuẩn của ảnh i, được evaluator xác định.
A_i: actor có chấp nhận dự đoán hay không.
I_i: danh tính mức, bên và tiểu vùng đã được xác minh đúng.
Khoảng cách hình học:

d_core(i) = min distance(c_i, R_i)
d_echo(i) = min distance(c_i, E_i)
MET-01. Phải nêu R/E là điểm lấy mẫu hay bề mặt liên tục, mật độ lấy mẫu và đơn vị. Nếu E chỉ có tọa độ ảnh, đo bằng hiệu chuẩn ảnh và ghi rõ đó là khoảng cách trong mặt phẳng; không lẫn với khoảng cách 3D. Không suy độ chính xác tăng chỉ vì nội suy dày tham chiếu.

MET-02. Bằng chứng tương ứng echo gồm danh tính echo và tiêu chí khoảng cách đã khóa. Dùng cùng mức 2/5 mm cho một phân tích mới chỉ khi khai báo trước. Nếu lịch sử dùng cổng 3 pixel, giữ một cột metric lịch sử; không âm thầm chuyển nó thành 3 mm hoặc thay bằng 2 mm.

Một dự đoán “có đủ bằng chứng ở mức tau” cần:

accepted
AND correct supporting vertebra
AND correct body side
AND correct reference subregion
AND d_core <= tau
AND target_echo_correspondence passes its frozen rule
Nếu một thành phần chưa biết, kết quả đầy đủ là NOT_ESTABLISHED, không tự điền true.

9.2. Các mẫu số
Gọi:

P: ảnh positive có hồi âm mục tiêu được labeler hỗ trợ, gồm trực tiếp và một phần.
N: ảnh âm có giám sát hợp lệ.
U: ảnh occluded/uncertain hoặc chưa đủ điều kiện chấm.
n_accept: số dự đoán được nhận trên P hợp N, ở cấu hình mỗi ảnh tối đa một đầu ra.
n_correct, n_incorrect, n_unresolved: số đầu ra đã nhận được xác minh đúng, xác minh sai hoặc chưa phân giải theo tiêu chí định vị; tổng bằng n_accept.
MET-03 — Báo đủ các chỉ số sau:

Chỉ số	Định nghĩa	Lỗi nó tránh
Detection recall	Ảnh trong P được báo dương / số ảnh P.	Không bỏ mất các ảnh model không phát hiện.
Negative-frame FPR	Ảnh trong N bị báo dương / số ảnh N.	Theo dõi báo sai trên ảnh âm.
Geometric coverage(tau)	Ảnh P có dự đoán được nhận và d_core ≤ tau / số ảnh P.	Tách mức gần hình học.
Supported localization coverage(tau)	Ảnh P có dự đoán được nhận và đủ mọi điều kiện MET-02 / số ảnh P.	Không tính gần core nhưng nhầm cấu trúc/echo là thành công đủ bằng chứng.
Adjudicated localization precision(tau)	n_correct / (n_correct + n_incorrect), theo mức tau.	Bao gồm sai vị trí trên ảnh dương; ghi rõ chỉ xét đầu ra đã chấm được.
Verified-correct fraction(tau)	n_correct / n_accept.	Cho biết phần mọi đầu ra đã thực sự được chứng minh đúng.
Unresolved fraction	n_unresolved / n_accept.	Không giấu đầu ra còn thiếu căn cứ dưới một mẫu số nhỏ hơn.
Abstention rate	Lượt không trả kết quả / tổng lượt hợp lệ của cohort đang báo.	Không che giấu một hệ thống từ chối gần hết.
Acceptance on U	Số lượt nhận trên từng nhóm U / số lượt nhóm đó.	Theo dõi hành vi khi bằng chứng bất định; không ép nó vào FPR chính.
Top-k opportunity	Ảnh P có ít nhất một ứng viên trong top-k đạt tiêu chí được nêu / số ảnh P.	Phân biệt thiếu ứng viên với sai thứ hạng.
Mọi chỉ số có mẫu số bằng 0 được ghi N/A, không ghi 100%. Nếu mọi đầu ra đã nhận đều chấm được, hai chỉ số precision và verified-correct fraction bằng nhau. Nếu còn UNKNOWN, phải báo cả ba chỉ số cùng số đếm đúng/sai/chưa phân giải. Verified-correct fraction là mức đã chứng minh trên mọi đầu ra; phần còn lại không tự được gọi là sai thật.

Nếu cấu hình trả nhiều dự đoán mỗi ảnh, phải khóa quy tắc ghép một-một và cách đếm trùng. Không dùng trực tiếp công thức một đầu ra rồi đếm nhiều lần cho cùng target.

9.3. Ví dụ quan trọng với S2
Một ảnh có echo L5 ở một vị trí, nhưng peak được chọn nằm gần xương L4:

Có thể tính là detection true positive vì ảnh thật sự có đích.
Là định vị sai mức, dù confidence cao.
Phải góp vào mẫu số của localization precision.
Không thể được sửa tên thành đúng bằng cách nới khoảng cách hoặc nói “ảnh này là positive”.
Đây là lý do FPR trên ảnh âm và PR-AUC theo ảnh chưa đủ để quyết định model đã giải quyết bài toán định vị.

9.4. Vùng 3D và số đo hai chiều
MET-04. Khi trả về vùng, ngoài tâm cần báo:

Số ảnh và pose thực sự đóng góp; diện tích/phạm vi hoặc số mẫu với mật độ rõ ràng.
Khoảng cách từ vùng dự đoán tới tham chiếu và chiều ngược lại, tối thiểu trung vị/P95.
Phần tham chiếu nào có thể quan sát trong lượt đó.
Vùng suy ra và vùng quan sát được tách riêng.
Các giả thuyết cạnh tranh chưa phân giải.
Không so chiều tham chiếu → dự đoán với toàn bộ bề mặt bị che rồi gọi mọi phần chưa quan sát là lỗi định vị. Nếu đo độ hoàn thiện bề mặt, đặt tên thành nhiệm vụ riêng. Ngược lại, khoảng cách tối thiểu của một điểm trong vùng rộng tới core không đủ xác nhận toàn bộ vùng đúng.

9.5. So sánh công bằng và đơn vị độc lập
MET-05. So mô hình tại:

Ngưỡng vận hành đã khóa của mỗi cấu hình.
Cùng ngân sách báo sai hoặc cùng FPR trên tập hiệu chỉnh/đánh giá phát triển hợp lệ.
Nhiều điểm trên đường cong, kèm tỷ lệ từ chối.
Một điểm trên đường cong chọn hồi cứu từ dữ liệu phát triển là phân tích, không phải ngưỡng triển khai đã được kiểm định.

MET-06. Báo riêng theo ảnh, lượt xác minh, phiên và anatomy. Tối thiểu có số ca, bảng từng ca và trung bình theo ca; không để một bệnh nhân nhiều ảnh chi phối kết luận gộp.

MET-07. Mới về hash, mới về seed, mới về pose và mới về bệnh nhân là bốn mức khác nhau. Bốn seed trên một anatomy không tương đương bốn bệnh nhân. Khi số bệnh nhân ít, ghi rõ cỡ mẫu; không dùng khoảng tin cậy theo frame để tuyên bố tổng quát hóa bệnh nhân.

MET-08. Phân biệt ba kết quả:

MODEL_ABSTAINED
PREDICTION_INCORRECT_OR_UNSUPPORTED
REFERENCE_OR_OBSERVATION_NOT_EVALUABLE
Nếu ảnh positive có tham chiếu đủ và model từ chối, đó là bỏ sót trong coverage. Không đổi thành “không đánh giá được”. Nếu target ngoài ảnh theo nhãn âm chắc chắn và model nhận, vẫn tính báo sai ở cấp phát hiện.

10. Dữ liệu, huấn luyện và độ bền
DATA-01. Chia theo ca/bệnh nhân trước khi quyết định vai trò ảnh. Lưu lịch sử train, calibration, development, validation, test và nguồn checkpoint. Một ảnh từng dùng phát triển không trở lại độc lập chỉ vì có tên dataset mới.

DATA-02. Nhãn validation mô phỏng được phép dùng quy trình AI-reviewed của mục 5. Phải khóa tham chiếu trước khi xem dự đoán mô hình. Những người/agent phát triển không được dùng kết quả test để điều chỉnh rồi tiếp tục gọi đó là test nguyên vẹn.

DATA-03. Giữ test và seed dành riêng theo kế hoạch hiện hành. Tài liệu này không tự mở chúng. Nếu có đánh giá trên anatomy khác nhưng nhãn chưa đủ, báo đó là giới hạn tham chiếu và hoàn thành bước nhãn trước; không bắt buộc phải có clinician để làm bước POC ấy.

DATA-04. Kiểm tra trùng ảnh, pose gần nhau, chia phiên/speckle và nguồn dữ liệu tiền huấn luyện. Hash khác không đủ chứng minh độc lập. Ghi cả điều chưa kiểm tra được, như nhiều ID có thể thuộc cùng bệnh nhân.

DATA-05. Khi bổ sung dữ liệu, ưu tiên thông tin còn thiếu theo failure analysis: số anatomy có positive, đa dạng hình thái, góc nhìn, nhóm trực tiếp/một phần và mẫu âm cạnh tranh. Không xem số ảnh tổng là bằng chứng tự động rằng đã đủ dữ liệu.

DATA-06. Phần bị che hoặc bất định giữ mask phù hợp. Có thể nghiên cứu bài toán dự đoán target bị che trong nhánh riêng, nhưng phải gọi đó là suy luận từ ngữ cảnh/prior và đánh giá riêng với định vị có echo.

DATA-07. Hiệu chỉnh threshold trên dữ liệu đại diện cho phạm vi định dùng. Nếu calibration chỉ đến từ s0010, phải báo đây là hạn chế khi đánh giá anatomy mới. Lấy mẫu cân bằng theo ca không tự chữa được domain shift hoặc tiêu chí chọn checkpoint lệch về một ca.

10.1. Các con số hiện có nên được hiểu thế nào?
PROJECT — Snapshot failure analysis, không phải đánh giá mới trong tài liệu này. P1

Chỉ số development	M1	S2_3
Top-1 trong 2 mm trước lọc	18/96	32/96
Top-10 trong 2 mm trước lọc	51/96	64/96
Top-10 gần cả core và echo theo tiêu chí phân tích	50/96	59/96
Định vị trong 2 mm ở ngưỡng đã lưu	1/96	9/96
Báo dương trên ảnh âm ở ngưỡng đã lưu	6/143	13/143
Định vị trong 2 mm khi cùng ngân sách 6/143 báo sai	1/96	1/96
Tất cả chín ca S2 nhận đúng nằm ở s1365. Những số này cho thấy có cải thiện ở tập ứng viên nhưng chưa xác lập cải thiện định vị ở cùng mức báo sai. Bộ 96 ảnh đã có lịch sử phát triển; không mô tả nó là kiểm định bệnh nhân mới chưa từng xem.

Đối chứng dùng nhãn Oracle L5 cải thiện thứ hạng trước lọc là bằng chứng về khả năng một tín hiệu phân biệt cấu trúc có ích. Nó không chứng minh một ranker hợp lệ đã tồn tại, và không chứng minh toàn bộ lỗi còn lại chỉ là sai mức. P1

11. Khi nào được nói POC thành công?
11.1. Không dùng một từ “PASS” cho mọi tầng
CLAIM-01. Báo cáo riêng các trạng thái:

Trường báo cáo	Nội dung
REFERENCE_STATUS	Nhãn có đủ điều kiện POC hay còn bất định?
ACQUISITION_INTEGRITY	Ảnh–pose–hiệu chuẩn có hợp lệ không?
CANDIDATE_LOCALIZATION	Candidate định vị đúng bao nhiêu, ở mức báo sai nào?
MULTIVIEW_CONFIRMATION	Có vùng cuối được xác nhận bằng ảnh cục bộ không?
PATIENT_GENERALIZATION	Đã đánh giá trên bao nhiêu anatomy chưa dùng?
CLINICAL_TARGET_VALIDATION	NOT_ESTABLISHED trong phạm vi hiện tại.
CLAIM-02. Có thể nói “chứng minh khả thi trong một phiên” khi có đúng một phiên đạt giao thức đã khóa. Phải kèm tổng số phiên đã thử. “Robust” hoặc “ổn định giữa bệnh nhân” cần số liệu phù hợp, không suy từ một demo.

CLAIM-03. Tài liệu v1.0 không đặt một tỷ lệ thành công lâm sàng giả làm chuẩn POC. Mỗi thí nghiệm phải khóa trước endpoint, cỡ mẫu và ngân sách lỗi có lý do. Nếu chưa có cỡ mẫu/tiêu chí đủ mạnh, báo kết quả định lượng và gọi là thăm dò; vẫn là công việc nghiên cứu hợp lệ.

11.2. Gói bằng chứng tối thiểu
PACK-01. Một kết quả cần đủ để người khác kiểm tra:

B-mode gốc; overlay, heatmap và CT đối chiếu lưu riêng.
Candidate, score, ngưỡng và lý do nhận/từ chối.
Pose thực thi, calibration, frame ID, timestamp và hash.
Danh sách ảnh thực sự góp vào vùng cuối; ảnh đề xuất được đánh dấu riêng.
Giả thuyết cạnh tranh và cách giải quyết hoặc giữ bất định.
Phiên bản tham chiếu và evaluator; dự đoán niêm phong trước chấm.
Bảng đúng/sai/từ chối/không đánh giá được với mẫu số.
Ca thất bại hoặc chưa phân giải, không chỉ video thành công.
Commit, checkpoint hash, manifest phân hoạch và lệnh tái lập.
Phiên bản tài liệu này và các mã quy tắc được áp dụng.
Không bắt buộc dựng video cho mọi lượt phân tích offline nếu ảnh và log đủ kiểm tra. Không để việc dựng hiện vật phụ làm thay đổi quyết định khoa học hoặc kéo dài tác vụ không cần thiết.

12. Điều gì cần làm khi mở rộng ngoài mô phỏng?
MED. Hướng dẫn 2020 ưu tiên fluoroscopy hoặc CT cho lumbar MBB, có vai trò chọn lọc cho ultrasound. IPSIS 2025 khuyến nghị fluoroscopy để xác minh trong thực hành MBB. Đây là bối cảnh của nghiên cứu thủ thuật, không phải yêu cầu thêm CT vào actor SonoGym. [R4, R7]

EXT-01. Mục tiêu actor chỉ dùng siêu âm vẫn giữ nguyên. CT dùng để dựng simulator, tạo nhãn hoặc chấm offline không đồng nghĩa hệ thống suy luận cần chụp CT của người sử dụng; phải công bố đúng ranh giới đó.

EXT-02. Lộ trình kiểm chứng gồm các câu hỏi riêng:

Phạm vi sau này	Câu hỏi mới phải được kiểm chứng
Siêu âm thật / phantom phù hợp	Hiệu chuẩn, tín hiệu ảnh và mô hình có chuyển giao được không?
Giải phẫu độc lập	Vùng tham chiếu có quan hệ đúng với thần kinh/mô mềm trên mẫu được kiểm chứng không?
Đầu kim	Có thể đưa và theo dõi đầu kim đến vị trí hoạch định với sai số được đo độc lập không?
Thủ thuật trên người	Xác minh can thiệp, phân bố thuốc, kết quả lâm sàng và các yêu cầu nghiên cứu trên người.
EXT-03. Thiếu chuyên gia hiện tại không chặn các bước trong simulator. Khi đổi sang nghiên cứu can thiệp thật, đó là phạm vi khác cần năng lực và phê duyệt tương ứng; tài liệu này không thay thế phần đó.

13. Chỉ dẫn áp dụng cho agent
Có thể đưa đoạn sau vào đầu tác vụ nghiên cứu:

Đọc MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md trước khi làm.
Áp dụng CSSALT-MBB-POC-MEDICAL-TECHNICAL-REFERENCE phiên bản 1.0.

Các câu C01–C11 đã được chốt cho nghiên cứu mô phỏng.
Không dừng tác vụ chỉ vì chưa có clinician.
Dùng tham chiếu AI-reviewed tạm thời theo quy trình REF, không giả lập
xác nhận chuyên môn hay đổi nhãn đang bất đồng thành đúng.

Đích hiện tại: vùng xương L5 phải liên quan nhánh trong L4 phải.
Giữ riêng bằng chứng y văn, quy ước POC và dữ liệu đo được.
CT/Oracle được dùng offline; actor tuân thủ INFO.
Dùng MET để tách detection, localization, echo, FPR và abstention.
2/5 mm là mức đo kỹ thuật, không phải dung sai lâm sàng.

Trong kế hoạch và báo cáo, dẫn version cùng mã quy tắc liên quan.
Giữ lịch sử dữ liệu, nhãn, threshold, checkpoint và kết quả đối chứng.
Nếu cần thay giả định, nêu mâu thuẫn và tạo phiên bản/giao thức mới;
không sửa ngầm lịch sử để đạt PASS.
Tiếp tục hoàn thành tác vụ nằm trong phạm vi người dùng đã giao.
13.1. Biểu mẫu đầu mỗi báo cáo mới
medical_technical_reference:
  document_id: CSSALT-MBB-POC-MEDICAL-TECHNICAL-REFERENCE
  version: "1.0"
  file_sha256: "<hash_of_used_file>"
  applied_rules: ["TARGET-01", "REF-03", "INFO-01", "MET-03"]
  deviations: []
experiment:
  question: "<one_concrete_question>"
  scope: SIMULATION_RESEARCH
  target_reference_version: "<actual_version>"
  actor_inputs: ["<actual_inputs>"]
  development_cohort: "<manifest>"
  calibration_cohort: "<manifest>"
  evaluation_cohort: "<manifest_and_prior_use>"
  frozen_operating_point: "<config_or_NOT_APPLICABLE>"
  primary_endpoints: ["<metrics_with_denominators>"]
  clinical_validation: NOT_ESTABLISHED
Các giá trị trong dấu ngoặc là chỗ điền, không phải dữ liệu thật.

13.2. Quy tắc sửa tài liệu
GOV-01. Chỉ sửa khi có nguồn mới, bằng chứng dự án mới hoặc thay đổi mục tiêu. Nêu điều thay đổi, lý do và tác động tới so sánh lịch sử.

GOV-02. Thay định nghĩa target, nhãn chính, mẫu số metric hoặc ranh giới thông tin phải tăng phiên bản và giữ bản cũ. Sửa lỗi diễn đạt/đường dẫn không đổi nghĩa có thể là phiên bản vá.

GOV-03. Khi chỉ dẫn tác vụ mới và tài liệu có xung đột, ghi rõ để xử lý theo chỉ dẫn hiện hành; tài liệu không có quyền vượt chỉ dẫn của người phụ trách hay các giới hạn truy cập. Không dùng nó như lý do phát sinh vòng xin phép không cần thiết cho công việc đã được giao.

14. Sổ căn cứ và tài liệu tham khảo
14.1. Phạm vi rà soát
Rà soát có mục tiêu, chốt ngày 03/12/2026; không phải systematic review mới. Ưu tiên nghiên cứu giải phẫu nguyên bản, nghiên cứu siêu âm có đối chiếu và văn bản hội chuyên ngành. Phần MED là tổng hợp có dẫn nguồn; các quy tắc POC là thiết kế nghiên cứu, không được mô tả như trích nguyên văn guideline.

Chưa thực hiện lượt đọc lại toàn bộ ảnh CT, kiểm toán repository hiện hành hoặc thí nghiệm mới khi viết tài liệu này. Các thông số PROJECT dựa trên hồ sơ đã có. Agent phải đối chiếu đúng commit khi áp dụng.

14.2. Nguồn y khoa
R1 Greher M và cộng sự. 2004. Ultrasound-guided lumbar facet nerve block: a sonoanatomic study of a new methodologic approach. Anesthesiology 100:1242–1248. DOI 10.1097/00000542-200405000-00028. PubMed · Toàn văn. Đã đối chiếu toàn văn, đặc biệt Methods, Results và các hình mặt cắt. Dùng cho phối hợp mặt cắt và cách hiểu các sai lệch được chỉnh lại.

R2 Greher M và cộng sự. 2004. Ultrasound-guided lumbar facet nerve block: accuracy of a new technique confirmed by computed tomography. Anesthesiology 101:1195–1200. DOI 10.1097/00000542-200411000-00020. PubMed · Toàn văn. Đã đối chiếu toàn văn. Dùng cho ánh xạ mức xương–nhánh thần kinh và phân biệt đầu kim với phân bố cản quang.

R3 Shim JK và cộng sự. 2006. Ultrasound-guided lumbar medial-branch block: a clinical study with fluoroscopy control. Reg Anesth Pain Med 31:451–454. DOI 10.1016/j.rapm.2006.06.246. PubMed. Đã đối chiếu abstract nghiên cứu gốc; không tuyên bố đọc toàn văn.

R4 Cohen SP và cộng sự. 2020. Consensus practice guidelines on interventions for lumbar facet joint pain from a multispecialty, international working group. DOI 10.1136/rapm-2019-101243. Toàn văn. Đã đọc các mục liên quan về phương thức hình ảnh, mục đích block, thể tích và giải phẫu. Không dùng hướng dẫn RFA để đặt tiêu chí MBB.

R5 Rauch S và cộng sự. 2009. Ultrasound-guided lumbar medial branch block in obese patients: a fluoroscopically confirmed clinical feasibility study. Reg Anesth Pain Med 34:340–342. DOI 10.1097/AAP.0b013e3181ada563. PubMed. Đã đối chiếu abstract; kết quả gắn với quần thể và thiết lập của nghiên cứu.

R6 Tran J, Peng P, Loh E. 2022. Anatomical study of the medial branches of the lumbar dorsal rami: implications for image-guided intervention. Regional Anesthesia & Pain Medicine. DOI 10.1136/rapm-2022-103653. PubMed. Đã đối chiếu abstract nguyên bản; không tuyên bố đọc đầy đủ PDF. Dùng quan hệ giải phẫu; không chuyển đề xuất điện cực RFA thành quy tắc MBB.

R7 Klessinger S và cộng sự; IPSIS. 2025. Safety practices for interventional pain procedures: Facet interventions. Interventional Pain Medicine 4:100549. DOI 10.1016/j.inpm.2025.100549. Toàn văn. Đã đối chiếu mục 3 về MBB, nhất là hình ảnh và phạm vi thực hành; không lẫn với mục RFA.

R8 Tran J, Chau E, Calleja M, Loh E. 2026. Evaluation of fluoroscopic-guided lumbar medial branch block: A cadaveric study. Interventional Pain Medicine 5:100762. DOI 10.1016/j.inpm.2026.100762. Toàn văn. Đã đối chiếu Methods, Results và giới hạn. Ghi đúng hai lần đưa contrast/dye, tránh diễn giải sai tổng thể tích.

R9 Ashmore ZM và cộng sự. 2022. Ultrasound-guided lumbar medial branch blocks and intra-articular facet joint injections: a systematic review and meta-analysis. Pain Reports 7:e1008. DOI 10.1097/PR9.0000000000001008. PubMed · Toàn văn. Nguồn đọc thêm từ v0.1; không lấy tỷ lệ gộp làm ngân sách lỗi AI hoặc làm căn cứ duy nhất cho quy tắc v1.0.

R10 Bogduk N, Wilson AS, Tynan W. 1982. The human lumbar dorsal rami. Journal of Anatomy 134:383–397. PMID 7076562. PMC. Đã đối chiếu abstract; dùng để phân biệt nhánh và quan hệ với các khớp lân cận.

R11 Shuang F và cộng sự. 2015. Clinical Anatomy and Measurement of the Medial Branch of the Spinal Dorsal Ramus. Medicine 94:e2367. DOI 10.1097/MD.0000000000002367. PubMed · PMC. Đã đối chiếu abstract và đoạn Discussion được lập chỉ mục từ nguồn gốc, bao gồm quan hệ khớp L4–L5 với L3/L4. Không dùng khoảng cách trung bình của mẫu thi thể làm tọa độ cho từng ca.

R12 Greher M và cộng sự. 2015. Ultrasound-Guided Approach for L5 Dorsal Ramus Block and Fluoroscopic Evaluation in Unpreselected Cadavers. Reg Anesth Pain Med 40:713–717. DOI 10.1097/AAP.0000000000000314. PubMed. Đã đối chiếu abstract. Dùng để phân biệt nhánh sau L5 và mục tiêu khớp L5–S1; không mở rộng scope hiện tại sang đích đó.

14.3. Nguồn dự án và nguồn gốc quyết định
P0 Bản mbb_clinical_requirements_review.md, v0.1, đã được người dùng duyệt hướng và cho phép hoàn thiện bằng rà soát y văn. Cùng các báo cáo nghiên cứu được người dùng cung cấp trong hội thoại. Đây là nguồn các quyết định POC và tình trạng ca, không phải tài liệu y khoa.

P1 Failure analysis, commit 58cc67baa054c9a02e4f249264cee89695d2ead2. Báo cáo.

P2 Candidate extraction và mô hình, cùng commit 58cc67b. models.py.

P3 Dataset expansion, commit 263de39118ca624e788ebd427773cad56e199f50. Báo cáo.

P4 A4 independent local confirmation, commit 1e2886235e46a68137b6a716c52d0460d6580307. Báo cáo.

14.4. Thay đổi chính từ bản review v0.1
Đóng C01–C11 thành quyết định dùng được trong mô phỏng.
Thay cổng chờ clinician bằng quy trình tham chiếu POC có nguồn gốc và bất định.
Chốt cách đặt tên đích L4 thần kinh / L5 xương / bên phải.
Làm rõ ba sai lệch trong nghiên cứu Greher 2004a đã được chỉnh lại.
Tách geometric coverage với supported localization coverage.
Bắt buộc đếm dự đoán nhầm vị trí trên ảnh positive khi báo localization precision.
Tách góc nhìn khác nhau, seed khác nhau và bệnh nhân độc lập.
Tạo mã quy tắc, biểu mẫu nguồn gốc và chỉ dẫn sử dụng cho các agent sau này.
Giữ nguyên ý nghĩa lịch sử của nhãn, checkpoint, threshold và kết quả dự án.
Trạng thái cuối: ACTIVE_FOR_SIMULATION_RESEARCH. C01–C11 đã chốt về cách xử lý POC. Xác nhận lâm sàng chưa được thiết lập và không phải cổng chặn phạm vi nghiên cứu mô phỏng hiện tại.

Dùng MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md làm tài liệu
tham chiếu chung cho các tác vụ POC tiếp theo.

Đọc tài liệu trước khi lập kế hoạch. Trong báo cáo, ghi phiên bản
tài liệu và mã quy tắc liên quan đến những quyết định của bạn.

Các câu C01–C11 đã được chốt cho nghiên cứu mô phỏng.
Không dừng công việc chỉ vì chưa có clinician.

Rà soát nhãn theo quy trình tham chiếu POC; giữ phần bất định và
nguồn gốc quyết định. Không tự coi nhãn đang bất đồng là đã đạt.

Phân biệt phát hiện, định vị, xác nhận đa góc và tổng quát hóa.
Áp dụng đúng ranh giới thông tin giữa actor và evaluator.
Giữ lịch sử nhãn, dữ liệu, checkpoint, ngưỡng và kết quả đối chứng.

Hoàn thành tác vụ được giao theo những quy tắc này.
