# Kết quả EV Charge (tự sinh bởi `python -m src.run_backtest`, đừng sửa tay)

Dữ liệu: 275 khu, 17,532 trụ, 01/09/2022 – 28/02/2023, theo giờ.
Backtest: mỗi tháng test (12/2022, 1/2023, 2/2023) dùng model train trên dữ liệu trước đó, 14 ngày ngay trước tháng test để hiệu chỉnh conformal.

## 1. Chất lượng dữ liệu: giờ 'đầy' đáng ngờ

- Tổng số (khu, giờ) đầy 100%: 8,816
- Trong đó thuộc chuỗi đầy liên tục >= 24 giờ (nghi trạm ngừng hoạt động): 4,933 (56%), nằm ở 9 khu.

|     |   Số trụ |   Giờ đầy 100% |   Giờ nghi ngừng hoạt động |
|----:|---------:|---------------:|---------------------------:|
| 890 |       18 |          2,035 |                      1,984 |
| 651 |        9 |          1,977 |                      1,735 |
| 568 |       20 |            884 |                        472 |
| 628 |        6 |            251 |                        233 |
| 575 |       17 |            261 |                        208 |
| 559 |       20 |            554 |                        108 |
| 882 |       15 |            584 |                        108 |
| 316 |        4 |            323 |                         55 |
| 719 |        6 |            246 |                         30 |
| 322 |       24 |              5 |                          0 |

Bằng chứng: các lần đầy hoặc rất ngắn (đông khách giờ cao điểm), hoặc kéo dài nhiều ngày (hỏng); rất ít lần nằm giữa, nên ngưỡng 12, 24 hay 48 giờ cho kết luận gần như nhau.

| Độ dài     |   Số lần đầy liên tục |
|:-----------|----------------------:|
| 1 giờ      |                 2,350 |
| 2-3 giờ    |                   356 |
| 4-12 giờ   |                    86 |
| 13-23 giờ  |                    11 |
| 24-48 giờ  |                     4 |
| 49-168 giờ |                    10 |
| > 1 tuần   |                     6 |

|                 |   Số khu |   Giờ bị coi là hỏng | % giờ đầy   |
|:----------------|---------:|---------------------:|:------------|
| >= 6 giờ liền   |       17 |                5,546 | 62.9%       |
| >= 12 giờ liền  |       10 |                5,136 | 58.3%       |
| >= 24 giờ liền  |        9 |                4,933 | 56.0%       |
| >= 48 giờ liền  |        8 |                4,788 | 54.3%       |
| >= 168 giờ liền |        3 |                3,908 | 44.3%       |

### Dữ liệu 'đứng yên': số trụ bận không đổi suốt >= 24 giờ

86,220 (khu, giờ) = 7.2% dữ liệu, ở 184 khu, ở mọi mức (kể cả 0). Ngoài đời gần như không thể; nhóm tác giả ghi rằng giá trị thiếu được điền bằng giá trị trước đó, nên đây nhiều khả năng là lúc mất dữ liệu. Trên các giờ này, 'giữ nguyên' đúng gần như tuyệt đối, nên bảng chính ở mục 2 chỉ chấm trên **giờ dữ liệu bình thường** (bảng 'mọi giờ' để đối chiếu).

| Tháng   | % (khu, giờ) đứng yên   |
|:--------|:------------------------|
| 2022-09 | 4.5%                    |
| 2022-10 | 8.4%                    |
| 2022-11 | 2.5%                    |
| 2022-12 | 2.6%                    |
| 2023-01 | 8.9%                    |
| 2023-02 | 17.1%                   |

## 2.1. Dự báo trước 24 giờ

### Dự báo điểm, giờ dữ liệu bình thường (cả 3 tháng test)

|                       |   MAE (trụ) |   RMSE (trụ) | WAPE   | Giảm MAE so với giữ nguyên   |
|:----------------------|------------:|-------------:|:-------|:-----------------------------|
| Giữ nguyên lúc dự báo |        3.28 |         5.84 | 17.4%  | 0.0%                         |
| Cùng giờ tuần trước   |        4.32 |         7.45 | 23.0%  | -31.8%                       |
| TB cùng giờ 7 ngày    |        3.32 |         5.66 | 17.6%  | -1.2%                        |
| LightGBM (P50)        |        2.88 |         4.91 | 15.3%  | 12.1%                        |

### Dự báo điểm, mọi giờ (kể cả dữ liệu đứng yên)

|                       |   MAE (trụ) |   RMSE (trụ) | WAPE   | Giảm MAE so với giữ nguyên   |
|:----------------------|------------:|-------------:|:-------|:-----------------------------|
| Giữ nguyên lúc dự báo |        3.04 |         5.62 | 17.2%  | 0.0%                         |
| Cùng giờ tuần trước   |        4.21 |         7.31 | 23.9%  | -38.6%                       |
| TB cùng giờ 7 ngày    |        3.19 |         5.51 | 18.1%  | -5.1%                        |
| LightGBM (P50)        |        2.75 |         4.77 | 15.6%  | 9.6%                         |

### MAE (trụ) theo tháng test, giờ bình thường

|         |   Giữ nguyên lúc dự báo |   Cùng giờ tuần trước |   TB cùng giờ 7 ngày |   LightGBM (P50) |
|:--------|------------------------:|----------------------:|---------------------:|-----------------:|
| 2022-12 |                    3.38 |                  3.94 |                 3.16 |             2.81 |
| 2023-01 |                    3.1  |                  4.54 |                 3.33 |             2.88 |
| 2023-02 |                    3.37 |                  4.55 |                 3.52 |             2.98 |

### Khoảng dự báo 80% (P10-P90), giờ bình thường

|                              | Độ phủ   | Độ phủ giờ tệ nhất   |   Giờ tệ nhất |   Độ rộng TB (trụ) |
|:-----------------------------|:---------|:---------------------|--------------:|-------------------:|
| LightGBM P10-P90 gốc         | 79.5%    | 78.3%                |             6 |               9.02 |
| + conformal, 1 margin chung  | 80.0%    | 78.8%                |             6 |               9.13 |
| + conformal, margin theo giờ | 79.9%    | 79.1%                |            11 |               9.13 |

### Độ phủ theo tháng test, giờ bình thường

|         | LightGBM P10-P90 gốc   | + conformal, 1 margin chung   | + conformal, margin theo giờ   |
|:--------|:-----------------------|:------------------------------|:-------------------------------|
| 2022-12 | 80.4%                  | 80.5%                         | 80.6%                          |
| 2023-01 | 78.1%                  | 78.1%                         | 77.5%                          |
| 2023-02 | 80.2%                  | 81.7%                         | 81.9%                          |

### So với model nền tảng Chronos-2 (không train)

|                                                     |   MAE (trụ) |   RMSE (trụ) | Độ phủ P10-P90   |   Độ rộng TB (trụ) |
|:----------------------------------------------------|------------:|-------------:|:-----------------|-------------------:|
| Giữ nguyên lúc dự báo [2023-02]                     |        3.37 |         5.86 |                  |                    |
| LightGBM (P50, khoảng conformal theo giờ) [2023-02] |        2.98 |         5.09 | 81.9%            |               9.78 |
| Chronos-2 zero-shot (P50, khoảng P10-P90) [2023-02] |        3.06 |         5.32 | 75.2%            |               9.06 |
| Trung bình LightGBM và Chronos-2 (P50) [2023-02]    |        2.89 |         4.93 |                  |                    |

### Ngày lễ, dữ liệu đứng yên, trạm hỏng

|                                                                   |   Số (khu, giờ) |   MAE giữ nguyên |   MAE LightGBM | Độ phủ conformal theo giờ   |
|:------------------------------------------------------------------|----------------:|-----------------:|---------------:|:----------------------------|
| Ngày thường (giờ dữ liệu bình thường)                             |         483,581 |             3.33 |           2.88 | 80.1%                       |
| Ngày lễ: Tết dương lịch, Tết Nguyên đán (giờ dữ liệu bình thường) |          55,403 |             2.83 |           2.89 | 78.4%                       |
| Giờ dữ liệu bình thường                                           |         538,984 |             3.28 |           2.88 | 79.9%                       |
| Giờ dữ liệu đứng yên >= 24 giờ (nghi điền bù)                     |          55,016 |             0.64 |           1.41 | 82.9%                       |
| Trong đó: giờ nghi trạm ngừng hoạt động (đầy 100%)                |           4,596 |             0.5  |           1.81 | 70.2%                       |

### Đặc trưng quan trọng (model P50, tháng test cuối)

|                        |   % độ lợi (gain) |
|:-----------------------|------------------:|
| rate_lag_24h           |              46.2 |
| rate_same_hour_mean_7d |              28   |
| rate_lag_168h          |               9.9 |
| rate_lag_48h           |               3.2 |
| day_of_week            |               2.5 |
| rate_mean_last_24h     |               2.4 |
| capacity               |               2   |
| city_rate_now          |               1.6 |
| hour                   |               1.2 |
| e_price_last_day       |               0.9 |
| is_holiday             |               0.6 |
| s_price_last_day       |               0.6 |
| neighbor_rate_now      |               0.5 |
| is_weekend             |               0.2 |

![MAE theo giờ](mae_by_hour.png)

![Độ phủ theo giờ](coverage_by_hour.png)

![Ví dụ khu 1167](example_zone.png)

## 2.2. Dự báo trước 1 giờ

### Dự báo điểm, giờ dữ liệu bình thường (cả 3 tháng test)

|                       |   MAE (trụ) |   RMSE (trụ) | WAPE   | Giảm MAE so với giữ nguyên   |
|:----------------------|------------:|-------------:|:-------|:-----------------------------|
| Giữ nguyên lúc dự báo |        1.59 |         4.15 | 8.4%   | 0.0%                         |
| Cùng giờ tuần trước   |        4.32 |         7.45 | 23.0%  | -171.9%                      |
| TB cùng giờ 7 ngày    |        3.32 |         5.66 | 17.6%  | -108.9%                      |
| LightGBM (P50)        |        1.39 |         3.17 | 7.4%   | 12.3%                        |

### Dự báo điểm, mọi giờ (kể cả dữ liệu đứng yên)

|                       |   MAE (trụ) |   RMSE (trụ) | WAPE   | Giảm MAE so với giữ nguyên   |
|:----------------------|------------:|-------------:|:-------|:-----------------------------|
| Giữ nguyên lúc dự báo |        1.44 |         3.96 | 8.2%   | 0.0%                         |
| Cùng giờ tuần trước   |        4.21 |         7.31 | 23.9%  | -191.7%                      |
| TB cùng giờ 7 ngày    |        3.19 |         5.51 | 18.1%  | -121.2%                      |
| LightGBM (P50)        |        1.29 |         3.04 | 7.3%   | 10.6%                        |

### MAE (trụ) theo tháng test, giờ bình thường

|         |   Giữ nguyên lúc dự báo |   Cùng giờ tuần trước |   TB cùng giờ 7 ngày |   LightGBM (P50) |
|:--------|------------------------:|----------------------:|---------------------:|-----------------:|
| 2022-12 |                    1.73 |                  3.94 |                 3.16 |             1.49 |
| 2023-01 |                    1.46 |                  4.54 |                 3.33 |             1.3  |
| 2023-02 |                    1.57 |                  4.55 |                 3.52 |             1.38 |

### Khoảng dự báo 80% (P10-P90), giờ bình thường

|                              | Độ phủ   | Độ phủ giờ tệ nhất   |   Giờ tệ nhất |   Độ rộng TB (trụ) |
|:-----------------------------|:---------|:---------------------|--------------:|-------------------:|
| LightGBM P10-P90 gốc         | 82.5%    | 78.8%                |            19 |               4.9  |
| + conformal, 1 margin chung  | 79.2%    | 76.5%                |            19 |               4.74 |
| + conformal, margin theo giờ | 79.2%    | 76.5%                |             8 |               4.72 |

### Độ phủ theo tháng test, giờ bình thường

|         | LightGBM P10-P90 gốc   | + conformal, 1 margin chung   | + conformal, margin theo giờ   |
|:--------|:-----------------------|:------------------------------|:-------------------------------|
| 2022-12 | 82.7%                  | 81.3%                         | 81.6%                          |
| 2023-01 | 82.4%                  | 77.2%                         | 77.0%                          |
| 2023-02 | 82.4%                  | 78.7%                         | 78.6%                          |

### So với model nền tảng Chronos-2 (không train)

|                                                     |   MAE (trụ) |   RMSE (trụ) | Độ phủ P10-P90   |   Độ rộng TB (trụ) |
|:----------------------------------------------------|------------:|-------------:|:-----------------|-------------------:|
| Giữ nguyên lúc dự báo [2023-02]                     |        1.57 |         3.57 |                  |                    |
| LightGBM (P50, khoảng conformal theo giờ) [2023-02] |        1.38 |         2.7  | 78.6%            |               4.68 |
| Chronos-2 zero-shot (P50, khoảng P10-P90) [2023-02] |        1.25 |         2.35 | 78.3%            |               3.79 |
| Trung bình LightGBM và Chronos-2 (P50) [2023-02]    |        1.24 |         2.36 |                  |                    |

## 3. Cảnh báo: tối nay dự báo khu nào ngày mai sẽ căng (>= 90% trụ bận ít nhất 1 giờ)

Mỗi tháng test train lại model phân loại trên các ngày trước đó. Trung bình 7.4 khu căng mỗi ngày. k = số khu được cảnh báo mỗi ngày. Không tính các ngày khu nghi ngừng hoạt động hoặc dữ liệu đứng yên.

|                             |   PR-AUC | Precision (k=5)   | Recall (k=5)   | Precision (k=8)   | Recall (k=8)   | Precision (k=12)   | Recall (k=12)   |
|:----------------------------|---------:|:------------------|:---------------|:------------------|:---------------|:-------------------|:----------------|
| Hôm qua: tỉ lệ bận cao nhất |     0.52 | 64.0%             | 43.4%          | 54.4%             | 59.0%          | 44.0%              | 71.5%           |
| 7 ngày qua: số giờ căng     |     0.63 | 65.3%             | 44.3%          | 55.6%             | 60.2%          | 46.1%              | 75.0%           |
| Model hồi quy: P90 cao nhất |     0.52 | 56.4%             | 38.3%          | 48.8%             | 52.9%          | 39.3%              | 63.9%           |
| Model phân loại theo ngày   |     0.7  | 71.8%             | 48.6%          | 59.7%             | 64.8%          | 47.7%              | 77.6%           |

## 4. Có thêm trụ, đặt ở đâu?

Quyết định dựa trên 28 ngày trước mỗi tháng test, chấm điểm bằng cả tháng đó (các cột đếm là tổng của 3 tháng). Không tính giờ trạm hỏng. 'Trụ đặt đúng chỗ' = % trụ mới nằm ở khu thật sự có giờ căng tháng đó, không cần giả định; 'Giảm được' giả định nhu cầu không đổi khi thêm trụ và dữ liệu bị cắt ngọn khi đầy, nên lạc quan.

|                                                             |   Số trụ đã đặt |   Trụ vào khu nghi hỏng |   Trụ vào khu có giờ căng tháng tới |   Giờ căng tháng tới |   Giờ căng còn lại (nếu nhu cầu không đổi) | Trụ đặt đúng chỗ   | Giảm được (lạc quan)   |
|:------------------------------------------------------------|----------------:|------------------------:|------------------------------------:|---------------------:|-------------------------------------------:|:-------------------|:-----------------------|
| 10 trụ mỗi tháng: Chia theo số trụ đang có                  |              30 |                       0 |                                   4 |                2,265 |                                      2,265 | 13.3%              | 0.0%                   |
| 10 trụ mỗi tháng: Theo lịch sử 4 tuần (chưa lọc trạm hỏng)  |              30 |                      16 |                                  25 |                2,265 |                                      1,599 | 83.3%              | 29.4%                  |
| 10 trụ mỗi tháng: Theo lịch sử 4 tuần (đã lọc trạm hỏng)    |              30 |                       0 |                                  29 |                2,265 |                                      1,363 | 96.7%              | 39.8%                  |
| 10 trụ mỗi tháng: Biết trước tháng tới (trần lý thuyết)     |              30 |                       3 |                                  30 |                2,265 |                                      1,175 | 100.0%             | 48.1%                  |
| 25 trụ mỗi tháng: Chia theo số trụ đang có                  |              75 |                       0 |                                   9 |                2,265 |                                      2,265 | 12.0%              | 0.0%                   |
| 25 trụ mỗi tháng: Theo lịch sử 4 tuần (chưa lọc trạm hỏng)  |              75 |                      18 |                                  69 |                2,265 |                                        795 | 92.0%              | 64.9%                  |
| 25 trụ mỗi tháng: Theo lịch sử 4 tuần (đã lọc trạm hỏng)    |              75 |                       8 |                                  69 |                2,265 |                                        799 | 92.0%              | 64.7%                  |
| 25 trụ mỗi tháng: Biết trước tháng tới (trần lý thuyết)     |              75 |                       7 |                                  75 |                2,265 |                                        572 | 100.0%             | 74.7%                  |
| 100 trụ mỗi tháng: Chia theo số trụ đang có                 |             300 |                       0 |                                  39 |                2,265 |                                      2,260 | 13.0%              | 0.2%                   |
| 100 trụ mỗi tháng: Theo lịch sử 4 tuần (chưa lọc trạm hỏng) |             251 |                      18 |                                 185 |                2,265 |                                        296 | 73.7%              | 86.9%                  |
| 100 trụ mỗi tháng: Theo lịch sử 4 tuần (đã lọc trạm hỏng)   |             251 |                      18 |                                 185 |                2,265 |                                        296 | 73.7%              | 86.9%                  |
| 100 trụ mỗi tháng: Biết trước tháng tới (trần lý thuyết)    |             199 |                      13 |                                 199 |                2,265 |                                        240 | 100.0%             | 89.4%                  |
