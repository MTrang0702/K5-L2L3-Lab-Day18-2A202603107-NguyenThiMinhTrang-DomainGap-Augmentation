# Báo cáo Day 18

Mã số: 2A202603107
Link fork GitHub: https://github.com/MTrang0702/K5-L2L3-Lab-Day18-2A202603107-NguyenThiMinhTrang-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `python scripts/lab.py labels` cho tập `test_real` (24 ảnh) là **100 `car`, 25 `person`** (so với gán sẵn: **giữ nguyên 117, chỉnh 6, thêm 2, xóa 20**); tập `real_train` (30 ảnh) là **135 `car`, 14 `person`** (so với gán sẵn: **giữ nguyên 145, chỉnh 0, thêm 4, xóa 32**). Tập train thật có tới 135 xe nhưng chỉ có 14 người đi bộ, khiến mô hình dễ thiếu dữ liệu cho lớp `person`.

Khi soi từng ảnh trên bộ gán sẵn, các lỗi phổ biến là: (1) gán nhầm người đi xe đạp thành `person` (`r014`, `r029`, `r030`, `r031`, `r033`, `r034`), (2) đóng khung nhầm phần phản chiếu bảng điều khiển trên kính lái, biển báo hoặc cột đèn (`r029`, `r031`, `r032`, `r056`, `r062`), (3) box trùng lặp trên cùng một xe (`r020`, `r028`, `r032`, `r058`) hoặc box quá nhỏ dưới 12×12 px, và (4) bỏ sót xe tải thùng/ô tô cỡ vừa và người đi bộ (`r016`, `r053`, `r058`). Ca khó quyết định là các xe đỗ sát nhau và bị che khuất một phần như `r028` và `r032` hoặc `r018`, cần zoom kỹ để tách riêng từng xe đủ rõ và loại bỏ box chồng lặp lên cùng một thân xe.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.8 | 61.6 | 34.0 | 91.2 |
| synth_only | 31.8 | 41.8 | 21.7 | 95.5 |

`synth_only` đạt **95.5** AP50 trên tập kiểm tra mô phỏng nhưng tụt xuống **31.8** AP50 trên ảnh thật (Recall chỉ đạt **26.4%**), chênh lệch **63.7 điểm AP50**. Quan sát `results/synth_only_misses.jpg` cho thấy mô hình bỏ sót hàng loạt xe đỗ gần và xe tải ngay giữa khung hình như chiếc bán tải trắng ở `r028`, xe tải Penske ở `r011`, hàng xe đỗ sát nhau ở `r018`, xe tại ngã tư `r020`, cũng như phần lớn người đi bộ trên vỉa hè ở `r026` và góc phải `r032`. Trong khi đó `real_only` nhận diện được các xe gần nhưng vẫn sót hai người đi bộ rất lớn ở tiền cảnh `r024` vì `real_train` quá ít mẫu `person`.

Nguyên nhân chính gây domain gap gồm hai phần: về hình ảnh, dữ liệu CARLA ban đầu chứa nhiều khung cảnh tối/mưa/sương mù và bề mặt render mịn, độ tương phản thấp, ngược hẳn ánh nắng gắt, bóng cây và độ nhiễu cảm biến của dashcam thật ban ngày; về nhãn, kiểm tra 448 ảnh mô phỏng cho thấy 249 ảnh bị lỗi xe bus trắng CARLA chắn ngang đường không được gán nhãn (hoặc xe phía sau chỉ còn vệt box nhỏ xíu bên dưới gầm bus như `m045`, `train-s-03-0075`), làm mô hình học sai biên vật thể và giảm Recall mạnh trên ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trước khi trộn dữ liệu, toàn bộ 448 ảnh CARLA được kiểm tra theo bảng `data/synth.csv` và đối chiếu trực quan từng khung hình để ghi danh sách loại bỏ vào `experiments/synth_exclude.txt` gồm **249 ảnh lỗi** (217 ảnh `n_car = 0` phần lớn do xe bus CARLA không gán nhãn/hầm trống và 32 ảnh `n_car >= 1` nhưng vẫn bị xe bus CARLA chắn ngang). Từ **199 ảnh mô phỏng sạch** còn lại (99 ảnh ban ngày `night=0` và 100 ảnh đêm/mưa/sương mù), quá trình thử nghiệm tiến hành qua 6 lượt:

- **`thu1` (`60+90+0`, ban ngày sạch, 400 bước)**: Giả thuyết rằng chỉ dùng 90 ảnh mô phỏng ban ngày đã lọc bus (lặp ảnh thật `real=2`) sẽ hợp ánh sáng với `test_real` hơn so với 448 ảnh thô. Kết quả AP50 thật tăng từ **47.8** (`real_only`) lên **52.2** (`car` 65.5, `person` 38.9). Quyết định lượt sau thử mở rộng toàn bộ 190 ảnh sạch xem nhiều bối cảnh hơn có lợi thêm không.
- **`thu2` (`60+190+0`, đủ ngày/đêm sạch, 400 bước)**: Giả thuyết tăng số lượng ảnh mô phỏng sạch từ 90 lên 190 (thêm ảnh đêm/mưa/sương mù) giúp tăng độ đa dạng. Kết quả tổng AP50 giữ ở **52.2**: `car` tăng lên **69.2** (+3.7) nhưng `person` giảm xuống **35.3** (-3.6) do người đi bộ trong ảnh đêm/mù làm lệch phân bố so với ảnh thật ban ngày. Vì vậy từ `thu3` quay lại cố định 90 ảnh ban ngày sạch với `real=3`.
- **`thu3` (`90+90+0`, chỉ augment đơn giản, 600 bước)**: Giả thuyết thêm `fliplr`, biến đổi màu HSV (`hsv_h`, `hsv_s`, `hsv_v`), `scale`, `translate` giúp chống overfit trên 30 ảnh thật. Thực tế `car` lên **70.6** nhưng `person` tụt mạnh còn **21.4**, kéo AP50 tổng xuống **46.0**, do chỉnh màu HSV mạnh trên tập có quá ít người (`14` `person`) làm mất đặc trưng màu sắc người đi bộ. Quyết định thêm augment cấu trúc ở lượt sau.
- **`thu4` (`90+90+0`, thêm mosaic 0.6 và mixup 0.1, 600 bước)**: Giả thuyết ghép mosaic và trộn ảnh sẽ đa dạng hóa kích thước và bối cảnh xung quanh vật thể. Kết quả `person` hồi phục lên **33.5**, `car` đạt **71.4**, Recall lên **60.0%**, AP50 thật tăng từ **46.0** lên **52.5** (AP50 synth đạt 100.0). Để kéo vượt ngưỡng 52.5, lượt tiếp cần xử lý trực tiếp khoảng cách phong cách màu và thiếu mẫu `person`.
- **`thu5` (`90+90+90`, offline `style="fda"` + `paste_car=1`, `paste_person=2`, 600 bước)**: Giả thuyết chuyển phổ tần số thấp từ `real_train` bằng FDA và dán thêm người/xe từ `data/objects` lên ảnh mô phỏng sẽ vừa kéo màu về ảnh thật vừa bù thiếu hụt lớp `person`. Kết quả AP50 thật bứt phá từ **52.5** lên **56.3**, riêng `person` nhảy vọt từ **33.5** lên **42.0** (+8.5). Trên `results/thu5_augmented.jpg`, các cặp ảnh trước–sau cho thấy FDA chuyển tông ánh sáng/mặt đường tương phản gần với dashcam thật (dù nền sương mù nhẹ xuất hiện quầng xanh nhạt ở vùng trời), còn xe và người dán mới đặt đúng phối cảnh đường và không che khuất box gốc; trên `results/thu6_batch.jpg`, các tile `r066.jpg`, `train-s-03-0051_c1.jpg`, `train-s-04-0072_c1.jpg` đều giữ box sát viền vật thể sau mosaic và transform. Quyết định giữ công thức FDA + copy-paste này và nâng độ phân giải ở lượt cuối.
- **`thu6` (`90+90+90`, `imgsz=640`, `freeze=5`, 700 bước)**: Giả thuyết tăng kích thước ảnh lên 640px và mở khóa nhiều lớp backbone hơn (`freeze=5`) giúp model tận dụng thêm dữ liệu đã thích nghi miền để bắt xe/người kích thước nhỏ ở xa. Kết quả AP50 thật tăng mạnh lên **61.2** (`car` **77.1**, `person` **45.4**, Precision **83.7%**, Recall **61.6%**). So sánh trên `results/thu6_misses.jpg`, phần lớn xe gần/vừa ở `r018`, `r020`, `r011` và người đi bộ bên phải `r011` đã được bắt đúng, chỉ còn sót một số xe bị che khuất nặng ở góc bãi đỗ `r028`, người trong bóng tối sâu `r026` và một ca dương tính giả ở biển báo mũi tên trong `r020`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.8 | 61.6 | 34.0 | 54.4 | 71.6 | 91.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.8 | 41.8 | 21.7 | 26.4 | 78.6 | 95.5 |
| thu6 | 90+90+90 | 700 | 640 | 5 | 61.2 | 77.1 | 45.4 | 61.6 | 83.7 | 99.2 |
| thu5 | 90+90+90 | 600 | 480 | 10 | 56.3 | 70.6 | 42.0 | 58.4 | 67.6 | 99.7 |
| thu4 | 90+90+0 | 600 | 480 | 10 | 52.5 | 71.4 | 33.5 | 60.0 | 72.1 | 100.0 |
| thu1 | 60+90+0 | 400 | 480 | 10 | 52.2 | 65.5 | 38.9 | 50.4 | 74.1 | 98.7 |
| thu2 | 60+190+0 | 400 | 480 | 10 | 52.2 | 69.2 | 35.3 | 54.4 | 75.6 | 99.2 |
| thu3 | 90+90+0 | 600 | 480 | 10 | 46.0 | 70.6 | 21.4 | 56.0 | 68.0 | 97.5 |

Cấu hình được chọn cuối cùng là **`thu6`**, đạt **61.2 AP50** trên tập test thật, cao hơn **`real_only` +13.4 điểm AP50** (và cao hơn `synth_only` **+29.4 điểm**). Kết quả cho thấy kết hợp lọc dữ liệu mô phỏng lỗi (`synth_exclude.txt` + lọc `night=0`), thích nghi phong cách từ ảnh train thật (`style="fda"`), dán thêm vật thể (`paste_car`, `paste_person`), `mosaic` và tăng độ phân giải `imgsz=640` với `freeze=5` giải quyết đồng thời domain gap và tình trạng thiếu mẫu `person`.

Giới hạn lớn nhất của kết luận này là toàn bộ các vòng thử nghiệm từ `thu1` đến `thu6` đều chọn siêu tham số và chiến lược lọc theo điểm trên cùng một tập **24 ảnh `test_real`** (chỉ có 100 `car` và 25 `person`), do đó điểm 61.2 AP50 có rủi ro tối ưu quá mức (overfitting gián tiếp) vào phân bố ban ngày của 24 ảnh này. Khi đưa sang tập test ẩn hoặc điều kiện ban đêm, trời mưa ngoài thực tế, hiệu năng có thể biến động và chưa chắc vượt trội nếu thiếu thêm dữ liệu thật ở các điều kiện thời tiết khác.
