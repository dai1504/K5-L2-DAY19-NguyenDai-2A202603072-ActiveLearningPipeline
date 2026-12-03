# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (YOLO26n pretrained trên COCO). Baseline và cả ba vòng đều dùng cùng weight khởi tạo. Cấu hình train giữ cố định: 50 epoch, ảnh 640 px, batch 8, `freeze=23`, AdamW, seed train 19.
- **Bộ test:** 30 ảnh cố định, gồm 10 ảnh từ mỗi đoạn R04, R05 và R06. Sau khi duyệt toàn bộ ảnh, bộ test có 121 box: 97 `car`, 9 `truck`, 15 `pedestrian`. Bộ test được chốt ở commit `34888c0` trước mọi lần đánh giá, và SHA-256 được giữ nguyên trong tất cả các phase.
- **Cách chọn 20 ảnh vòng 0:** dùng `python3 tools/al.py init --seed 42` để lấy tập khởi đầu đa dạng, không dựa vào kết quả test. Danh sách phủ cả bảy đoạn của pool: R01/R02/R03/R07/R08/R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh; các ảnh cùng đoạn cách nhau ít nhất 3 giây. Mục tiêu là giảm trùng khung hình và bao quát nhiều mật độ vật thể, khoảng cách, ánh sáng và góc nhìn trước khi model có điểm bất định.
- **Nhãn train:** round0 có 20 ảnh/65 box (45 car, 7 truck, 13 pedestrian); round1 thêm 15 ảnh/66 box (53 car, 8 truck, 5 pedestrian); round2 thêm 15 ảnh/44 box (41 car, 0 truck, 3 pedestrian). Tổng cộng model cuối dùng 50 ảnh đã gán nhãn.
- **Quy ước khi gán nhãn:** không thêm lớp hoặc thay đổi ngưỡng ngoài `docs/GUIDELINE.md`. Tôi chỉ gán vật cao tối thiểu 16 px, box ôm phần nhìn thấy, pickup được tính là `car`, còn bus và trailer đứng riêng bị loại. Ví dụ, pickup ở `d19_037.jpg` được giữ là car; bus ở `d19_168.jpg` và trailer ở `d19_220.jpg` không được gán nhãn. Nắp capo xe ghi hình, phản chiếu và vật quá nhỏ cũng bị loại nhất quán.

Repo có 288 ảnh kích thước 480 × 300 từ Udacity Annotated Driving Dataset: 30 ảnh test và 258 ảnh pool. Các recording dùng cho test không xuất hiện trong tập train.

## 2. Kết quả từng phase

Các số dưới đây được tạo trên cùng bộ test đã khóa, với IoU = 0,50. Bảng cũng được lưu ở `results/summary.md`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.624 | 0.823 | 0.653 | 0.728 | 0.827 | 0.214 | 0.830 |
| round0 | 20 | 0.664 | 0.825 | 0.702 | 0.759 | 0.859 | 0.298 | 0.834 |
| round1 | 35 | 0.650 | 0.854 | 0.727 | 0.786 | 0.885 | 0.289 | 0.775 |
| round2 | 50 | 0.617 | 0.781 | 0.736 | 0.757 | 0.879 | 0.234 | 0.738 |

Round0 là phase có mAP50 cao nhất (0.664), tăng 0.040 so với baseline. Round1 giảm nhẹ 0.014 so với round0 nhưng có precision và F1 tốt nhất (0.854 và 0.786). Round2 đạt recall cao nhất (0.736) nhưng precision giảm xuống 0.781, làm mAP50 còn 0.617. Tôi giữ nguyên và báo cáo kết quả giảm này thay vì chọn phase theo điểm test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 65 / 0 / 1 / 0 / 4 | `d19_238.jpg`: uncertainty 0.9448, cao nhất trong các ảnh được chọn; model tạo 11 dự đoán ở ngưỡng confidence 0.05 trong cảnh có xe gần, xe nhỏ phía xa và các vật dễ lẫn ở mép phải. Sau duyệt chỉ còn 5 box hợp lệ. |
| round2 | 15 / 15 | 44 / 0 / 0 / 0 / 3 | `d19_207.jpg`: uncertainty 0.7620, cao nhất trong các ảnh được chọn; có một xe chỉ lộ một phần ở mép trái và nhiều xe nhỏ phía xa, khiến confidence dao động. Model có 8 dự đoán ở ngưỡng 0.05, sau duyệt giữ 4 car. |

Ở round1, việc đổi lớp và xóa box chủ yếu đến từ nhầm lẫn giữa car/truck và các box không thuộc ba lớp hợp lệ. Ở round2, ba box bị xóa là các hộp trùng hoặc hộp `truck` phủ lên cùng một xe con/pickup. Hai ảnh `d19_057.jpg` và `d19_110.jpg` được chọn với uncertainty 0.5 vì model không có box; sau khi xem toàn ảnh, cả hai vẫn không có vật đạt tiêu chí nên được duyệt với 0 box.

## 4. Phân tích

### So sánh với baseline

Sau 20 ảnh vòng 0, cả ba lớp đều tăng AP50 và mAP50 tăng từ 0.624 lên 0.664. Thêm dữ liệu active learning không làm mAP tăng đều: round1 còn 0.650 và round2 còn 0.617. Dù vậy, recall tăng liên tục từ 0.653 lên 0.736, tức model cuối bắt được nhiều vật hơn nhưng đồng thời sinh thêm false positive; precision cuối giảm 0.042 so với baseline.

`car` là lớp cải thiện nhiều nhất từ baseline đến model cuối: AP50 tăng 0.052 (0.827 → 0.879), và đạt đỉnh 0.885 ở round1. `truck` là lớp yếu nhất theo giá trị tuyệt đối: AP50 cuối chỉ 0.234, với 2 TP, 7 FP và 7 FN trên 9 ground-truth. `pedestrian` giảm nhiều nhất so với baseline, từ 0.830 xuống 0.738. Nguyên nhân hợp lý là dữ liệu ít và mất cân bằng: round2 bổ sung 41 car nhưng không có truck và chỉ có 3 pedestrian; vì vậy vòng cuối tăng độ phủ car nhưng không củng cố đủ hai lớp hiếm.

### Ví dụ lỗi cụ thể

- **Bỏ sót:** ở `d19_253.jpg`, model bỏ sót hai pedestrian đã gán nhãn: một người nhỏ gần giữa ảnh và một người bị cắt ở mép phải. Các box này hẹp, nằm trên nền vỉa hè nhiều chi tiết và một box bị cắt biên, nên đặc trưng yếu. Tổng cộng model cuối có 6 FN pedestrian; recall của lớp này là 0.600.
- **Nhận nhầm:** ở `d19_168.jpg`, model dự đoán chiếc bus bên trái thành `truck` với confidence 0.4541. Theo guideline, bus không thuộc lớp cần gán nên đây là false positive. Hình dáng đầu xe lớn và góc nhìn trực diện gần giống truck là giả thuyết chính. Model cuối có 7 FP truck và precision truck chỉ 0.222.
- **Nhầm lớp bổ sung:** ở `d19_272.jpg`, hai truck trong ground-truth bị model dự đoán thành car (confidence 0.7300 và 0.6189). Các xe bị che một phần trong hàng xe đỗ, làm phần thùng/kiểu dáng truck khó quan sát.

### Ảnh active learning khác vòng 0

Vòng 0 được lấy gần cân bằng theo recording và ưu tiên độ đa dạng toàn pool. Ngược lại, các vòng sau tập trung vào nơi model thiếu chắc chắn: vật ở mép ảnh, vật nhỏ phía xa, che khuất, nhiều giả thuyết lớp chồng nhau và cả ảnh không có dự đoán. Phân bố recording vì thế không còn cân bằng: round1 có 6/15 ảnh từ R07 và không có R02/R09/R10; round2 có 4/15 ảnh từ R03, đồng thời chọn hai ảnh không có box dự đoán.

Kết quả cho thấy uncertainty sampling đã tăng recall, nhưng không bảo đảm tăng mAP. Điểm bất định dựa trên các box model đã tạo nên khó ưu tiên vật bị bỏ sót hoàn toàn; confidence cũng chưa chắc được hiệu chỉnh tốt. Hơn nữa, cách chọn không cân bằng lớp, dẫn đến round2 gần như chỉ bổ sung car. Vì vậy người gán vẫn phải rà toàn ảnh và một pipeline thực tế nên kết hợp uncertainty với diversity, class balance và kiểm soát tỷ lệ ảnh rỗng.

## 5. Giới hạn

- **Bộ test nhỏ:** 30 ảnh và 121 box chỉ đến từ ba recording. Các khung hình cùng recording có tương quan về camera, ánh sáng và bối cảnh, nên không phải 30 quan sát độc lập hoàn toàn. Đặc biệt, chỉ 9 truck khiến một vài TP/FP/FN có thể làm AP thay đổi mạnh.
- **Miền dữ liệu hẹp:** ảnh đều là cảnh đường phố ban ngày từ cùng nguồn và độ phân giải 480 × 300. Kết quả chưa chứng minh khả năng tổng quát sang đêm, mưa, camera khác hoặc quốc gia khác.
- **Không dùng validation riêng để chọn phase:** mọi vòng dùng cấu hình cố định và báo cáo trên test đã khóa. Vì test nhỏ, không nên xem round0 là “model tốt nhất để triển khai” chỉ vì có mAP cao nhất; lựa chọn như vậy sẽ dùng test để tối ưu.
- **Điểm dừng:** tôi dừng sau round2 vì đây là số vòng bắt buộc và toàn bộ 50 ảnh đã được duyệt, train, đánh giá. Round3 đã được công cụ gợi ý nhưng là phần tự chọn; tiếp tục chỉ để đuổi điểm trên cùng bộ test có nguy cơ làm sai mục đích đánh giá.
- **Nếu có thêm hai giờ:** tôi sẽ audit lại chất lượng các box nhỏ và bị cắt biên trên dữ liệu train (không thay test sau khi đã xem kết quả), sau đó gán round3 với quota ưu tiên truck/pedestrian hoặc bổ sung diversity sampling. Tôi cũng sẽ tạo một validation split theo recording từ pool để chọn checkpoint/cấu hình mà không dựa vào test, rồi đánh giá đúng một lần trên một test lớn hơn và đa dạng hơn.
