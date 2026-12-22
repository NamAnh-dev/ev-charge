# Cảnh báo ngày mai: đo trên mọi ngày

File này do `python -m src.alerts_all_days` tự sinh ra. Đừng sửa tay.

PR-AUC trên 3 tháng test. 10.3% số (ngày, khu) có giờ nghi trạm hỏng hoặc dữ liệu đứng yên.

|                                | Số (ngày, khu)   | Tỉ lệ căng   | Model phân loại theo ngày   | 7 ngày qua: số giờ căng   | Hôm qua: tỉ lệ bận cao nhất   |
|:-------------------------------|:-----------------|:-------------|:----------------------------|:--------------------------|:------------------------------|
| Bỏ ngày nghi hỏng (như README) | 21,877           | 3.0%         | 0.70                        | 0.63                      | 0.52                          |
| Mọi ngày, nhãn: căng thật      | 24,390           | 2.8%         | 0.67                        | 0.60                      | 0.39                          |
| Mọi ngày, nhãn: cứ đầy là tính | 24,390           | 3.5%         | 0.68                        | 0.59                      | 0.61                          |
