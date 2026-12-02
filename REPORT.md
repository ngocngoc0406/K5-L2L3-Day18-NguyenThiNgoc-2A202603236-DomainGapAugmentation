# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Họ tên: Nguyễn Thị Ngọc
Mã số: 2A202603236
Link fork GitHub: https://github.com/ngocngoc0406/K5-L2L3-Day18-NguyenThiNgoc-2A202603236-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, GPU NVIDIA GeForce RTX 3050 Laptop 4 GB (CUDA, torch 2.7.1+cu118), mỗi lượt train khoảng 1–1,5 phút.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `python scripts/lab.py labels`:

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test (24 ảnh) | 112 | 28 | 131 | 0 | 9 | 12 |
| train (30 ảnh) | 142 | 13 | 147 | 0 | 8 | 30 |

Tôi tự rà từng ảnh bằng mắt ở độ phóng 2×, vùng khó xem thì phóng 4× và tăng sáng. Lỗi nhiều nhất của YOLO26x là gán `car` cho nắp capo xe mình ở đáy ảnh (dải y ≈ 268–300 px): gặp ở r019, r030 trong tập test và ở 16/30 ảnh train (ví dụ r045, r047, r053, r061, r069), có ảnh bị gán hai box chồng nhau. Lỗi thứ hai là gán `person` cho người đang đi xe đạp (r011 hai người trên xe đạp vàng, r025, r031, r033, r034), tôi xóa theo quy tắc. Model cũng gán nhầm vật khác thành `car`: biển hiệu xanh bên phải r031, rơ-moóc chở hàng ở r063, và một box thừa trùng với box khác ở r032. Box tôi thêm là vật bị sót: xe đầu kéo trắng sau bụi cây ở r053, SUV đỗ sau bụi ở r050 và r064, người đi bộ trong bóng tối ở r021, hai người qua đường ở r058 (box người thứ ba ở r058 tôi sửa lại cho sát cả đầu, IoU với box cũ < 0,5 nên lệnh đếm là một xóa và một thêm). Trường hợp khó nhất là r029: một người đứng chống chân trên xe đạp trên vỉa hè, không đạp. Tôi xóa vì người này đang điều khiển xe đạp chứ không đi bộ. Ca khó thứ hai là r014: vật trắng sau bụi cây trông giống người nhưng quá mờ, tôi xóa vì không chắc là người.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 69.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 44.5 | 60.3 | 28.8 | 83.0 |
| synth_only | 28.5 | 36.7 | 20.3 | 97.5 |

Model chỉ học từ 448 ảnh CARLA đạt 97,5 AP50 trên ảnh mô phỏng nhưng chỉ 28,5 trên ảnh thật, nên gap là 97,5 − 28,5 = 69,0 điểm. Recall trên ảnh thật chỉ 26,4% dù precision 82,2%: model ít báo nhầm nhưng bỏ sót rất nhiều. Trong `results/synth_only_misses.jpg`, ở r028 chiếc bán tải trắng ở sát camera, bị cắt mép phải khung hình, bị bỏ sót hoàn toàn (khung đỏ). Ở r015 hàng ô tô trắng đỗ sát lề phải cũng bị sót. Ở r011 model sót xe tải thùng và gần hết xe nhỏ ở xa, ở r026 sót hết người đi bộ hai bên đường. Khác biệt rõ nhất giữa hai miền: ảnh CARLA có bề mặt sạch, mỗi ảnh chỉ có 1–3 vật thể to, đứng riêng giữa đường (thường là một người cạnh chiếc xe buýt CARLA), một nửa là cảnh đêm, 1/4 có sương. Ảnh thật là dashcam ban ngày với rất nhiều xe nhỏ đỗ san sát, xe bị che hoặc cắt mép, vệt lóa trên kính chắn gió và nắp capo luôn nằm ở đáy ảnh. Model synth chưa từng thấy cảnh đông và vật bị cắt mép nên bỏ sót các trường hợp đó.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 400 bước, imgsz 480, freeze 10, seed 0 (trừ lượt kiểm tra seed). Mỗi lượt đổi một yếu tố so với lượt trước. AP50 là trên 24 ảnh `test_real`.

| Lượt | Thay đổi so với lượt trước | Ảnh train | AP50 thật | car | person |
|---|---|---|---:|---:|---:|
| thu1 | real_only + 200 synth ngẫu nhiên | 30+200 | 49.8 | 67.6 | 32.0 |
| thu2 | giảm synth còn 100 | 30+100 | 54.9 | 67.1 | 42.8 |
| thu3 | thu2 + `fliplr 0.5` | 30+100 | 49.3 | 65.1 | 33.5 |
| thu4 | thu3 + HSV, `translate 0.1`, `scale 0.4` | 30+100 | 54.9 | 70.1 | 39.7 |
| thu5 | thu4 + `mosaic 1.0` (nâng cao) | 30+100 | 54.8 | 69.3 | 40.4 |
| thu6 | thu4 + bản sao FDA cho synth (nâng cao) | 30+100+100 | 51.7 | 65.4 | 37.9 |
| thu7 | thu4, synth lọc `night 0`, `fog 0` | 30+100 | 59.1 | 72.6 | 45.7 |
| thu8 | thu4, ảnh thật lặp `real 3` | 90+100 | 61.1 | 73.6 | 48.7 |
| thu9 | kết hợp thu7 + thu8 | 90+100 | 61.1 | 74.8 | 47.4 |
| thu9_seed1 | thu9, seed 1 | 90+100 | 61.5 | 69.0 | 54.1 |

**Trộn synthetic (thu1, thu2).** Giả thuyết: thêm synth giúp model thấy nhiều người và xe hơn. Thêm 200 synth tăng AP50 từ 44,5 lên 49,8, chủ yếu nhờ car (+7,3). Giảm còn 100 synth (thu2) cho 54,9, person tăng mạnh (32,0 → 42,8). Như vậy khi synth lấn át 30 ảnh thật (200:30), model nghiêng về miền mô phỏng. Quyết định: giữ 100 synth làm nền cho các lượt augmentation.

**Augmentation đơn giản (thu3, thu4).** Riêng lật ngang (thu3) lại giảm còn 49,3, person giảm 9 điểm. Lật ngang không làm sai box, nên tôi cho rằng mức giảm này phần lớn là dao động huấn luyện trên tập test nhỏ (chỉ 28 person) chứ không phải lật ngang có hại. Thêm HSV, dịch và thu phóng (thu4) đưa AP50 về 54,9, car cao nhất đến lúc đó (70,1) và recall tăng lên 58,6. Trong `results/thu4_batch.jpg`, ảnh bị thu nhỏ và dịch, phần trống được đệm xám. Box vẫn bám đúng người và xe (r059, r046 vẫn đủ các xe nhỏ), xe buýt CARLA không có nhãn nên đúng là nền. Quyết định: giữ bộ augmentation của thu4.

**Augmentation nâng cao (thu5, thu6).** Mosaic (thu5) cho 54,8, gần như không đổi. Trong `results/thu5_batch.jpg`, mosaic ghép 4 ảnh nên các ảnh thật như r059 bị thu nhỏ còn 1/4, xe ở xa chỉ còn vài pixel, có người bị cắt ngang ở mép ô ghép (train-s-01-0056). Nhiều vật thể mất thông tin nên mosaic không giúp, tôi không giữ. FDA (thu6) giảm còn 51,7 và precision tụt còn 69,9. `results/thu6_augmented.jpg` cho thấy FDA mượn phổ tần thấp của ảnh thật nhưng tạo các mảng màu tím xanh loang lổ và quầng sáng chói trên đường (đặc biệt ở ảnh đêm có sương). Người và xe vẫn nhận ra được, box vẫn đúng, nhưng ảnh trông kém thật hơn cả ảnh gốc. Model học thêm nhiễu màu này nên báo nhầm nhiều hơn. Quyết định: bỏ FDA.

**Chọn lọc synthetic (thu7).** Giả thuyết: 24 ảnh thật đều là ban ngày, không sương, trong khi 224/448 ảnh synth là cảnh đêm và 112 ảnh có sương. Lọc `night: 0, fog: 0` còn 224 ảnh và lấy ngẫu nhiên 100 ảnh trong đó. AP50 tăng từ 54,9 lên 59,1 (car 72,6, person 45,7), xác nhận synth giống điều kiện ảnh thật thì có ích hơn. Danh sách ảnh nằm trong `datasets/thu7/train.txt`.

**Tăng tỉ trọng ảnh thật (thu8).** Từ thu4, lặp 30 ảnh thật 3 lần (90 lượt thật so với 100 synth). AP50 đạt 61,1, person 48,7. Model nhìn ảnh thật nhiều hơn nên quen với cảnh đông xe và người nhỏ.

**Kết hợp (thu9) và kiểm tra seed.** Kết hợp hai thay đổi có ích (real 3 và synth ban ngày, không sương, 100 ảnh) cho 61,1, bằng thu8, car cao nhất (74,8), precision 78,8. Hai cải thiện không cộng dồn, có lẽ vì khi ảnh thật đã chiếm gần một nửa, loại synth ít ảnh hưởng hơn. Chạy lại thu9 với seed 1 (đổi cả nhóm synth được chọn) cho 61,5. AP50 chung ổn định trong khoảng 0,4 điểm, nhưng AP50 car và person dao động đến 5–7 điểm. Trong `results/thu9_batch.jpg`, nhãn ảnh thật không còn box nắp capo (r061, r052), box xe nhỏ ở xa vẫn sát.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 44.5 | 60.3 | 28.8 | 50.7 | 70.3 | 83.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.5 | 36.7 | 20.3 | 26.4 | 82.2 | 97.5 |
| thu9_seed1 | 90+100+0 | 400 | 480 | 10 | 61.5 | 69.0 | 54.1 | 58.6 | 78.8 | 100.0 |
| thu8 | 90+100+0 | 400 | 480 | 10 | 61.1 | 73.6 | 48.7 | 58.6 | 75.2 | 100.0 |
| thu9 | 90+100+0 | 400 | 480 | 10 | 61.1 | 74.8 | 47.4 | 58.6 | 78.8 | 100.0 |
| thu7 | 30+100+0 | 400 | 480 | 10 | 59.1 | 72.6 | 45.7 | 57.9 | 77.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 54.9 | 67.1 | 42.8 | 54.3 | 78.4 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 54.9 | 70.1 | 39.7 | 58.6 | 77.4 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 54.8 | 69.3 | 40.4 | 56.4 | 81.4 | 100.0 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 51.7 | 65.4 | 37.9 | 51.4 | 69.9 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 49.8 | 67.6 | 32.0 | 52.1 | 81.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 49.3 | 65.1 | 33.5 | 55.0 | 70.0 | 99.8 |

Cấu hình đã chọn: **thu9** (`experiments/thu9.json`): 30 ảnh thật lặp 3 lần, 100 ảnh synth ban ngày không sương, augmentation đơn giản (lật ngang, HSV, dịch, thu phóng), seed 0. AP50 trên 24 ảnh thật là 61,1, hơn `real_only` (44,5) **16,6 điểm**. Car tăng từ 60,3 lên 74,8, person từ 28,8 lên 47,4. thu9 và thu8 bằng nhau về AP50 chung. Tôi chọn thu9 vì precision cao hơn (78,8 so với 75,2) và car cao hơn, đồng thời đã chạy lại với seed khác vẫn giữ 61,5.

Bài học chính: synth chỉ có ích khi được trộn ít và chọn đúng điều kiện. 100 ảnh tốt hơn 200 ảnh, ảnh ban ngày không sương tốt hơn ảnh ngẫu nhiên. Ảnh thật cần chiếm tỉ trọng lớn. Augmentation hình học/màu đơn giản giúp ổn định, còn mosaic và FDA không giúp trên bài này vì làm vật nhỏ mất chi tiết hoặc tạo nhiễu màu không giống ảnh thật. Sau cùng, model vẫn bỏ sót nhiều xe nhỏ đỗ san sát ở xa và người đứng trong nhóm (`results/thu9_misses.jpg`: r028, r032, r024).

Giới hạn: tôi chọn cấu hình bằng chính 24 ảnh `test_real`, chỉ có 140 box (28 person), sau 10 lượt thử. Vì vậy con số 61,1 bị lạc quan: cấu hình được chọn một phần vì may mắn hợp với 24 ảnh này. Lượt kiểm tra seed cho thấy AP50 từng lớp dao động 5–7 điểm, và thu3 cho thấy một thay đổi vô hại vẫn có thể làm AP50 giảm 5 điểm. Nên các chênh lệch dưới khoảng 5 điểm (ví dụ thu8 và thu9, thu4 và thu5) không đủ để kết luận cấu hình nào tốt hơn. Muốn đánh giá khách quan cần một tập ảnh thật riêng không dùng để chọn cấu hình, như tập chấm của Coach, và chạy nhiều seed rồi lấy trung bình.
