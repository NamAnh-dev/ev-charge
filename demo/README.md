# Bộ dữ liệu demo (3,5 MB)

Để app chạy được ngay sau khi clone, hoặc trên Streamlit Cloud, mà không cần tải UrbanEV rồi chạy backtest.

| File | Nội dung |
| --- | --- |
| `predictions_h24.parquet` | Dự báo trước 24 giờ của 3 tháng test (12/2022 – 2/2023): P50 và khoảng 80% đã hiệu chỉnh conformal |
| `alerts_daily.parquet` | Điểm cảnh báo "ngày mai khu nào căng" của model phân loại theo ngày |
| `busy.parquet` | Số trụ đang bận theo giờ x khu (9/2022 – 2/2023), cho tab "Đặt thêm trụ" |
| `capacity.csv` | Số trụ của mỗi khu |
| `zone_locations.csv` | Toạ độ mỗi khu (trung bình toạ độ các trạm), để vẽ bản đồ |

- Lấy từ kết quả của `python -m src.run_backtest`, chỉ giữ cột app cần. Tỉ lệ bận được làm tròn 0,001
  (khu lớn nhất 373 trụ thì lệch tối đa khoảng 0,2 trụ). Tạo lại bằng `python -m src.demo`.
- Dữ liệu gốc: [UrbanEV](https://github.com/IntelligentSystemsLab/UrbanEV), Thâm Quyến (Trung Quốc),
  giấy phép CC0 nên được phép chia sẻ lại. **Không phải dữ liệu Việt Nam.**
