# Đọc trước – EV Charge

Đọc code theo thứ tự: `data.py` → `quality.py` → `features.py` → `model.py` → `conformal.py` → `backtest.py`
→ `alerts.py` → `placement.py` → `foundation.py` → `run_backtest.py`. Khoảng 1 giờ.
Mở kèm `reports/results.md` để đối chiếu với số liệu thật.

---

## 1. Câu hỏi của project

Không phải "dự báo đúng bao nhiêu %", mà là ba câu hỏi của người vận hành trạm sạc:

1. **Ngày mai, khu nào sẽ căng** (từ 90% trụ trở lên đang bận)? → cảnh báo trước 24 giờ.
2. **Có thêm 100 trụ, đặt ở đâu** để giảm nhiều giờ căng nhất? → quy hoạch.
3. **Model nền tảng tải về dùng ngay (Chronos-2) có thay được model tự train không?** → câu hỏi của năm 2026.

Dữ liệu là Thâm Quyến (Trung Quốc), **không phải Việt Nam**. Phần liên hệ V-Green ở cuối chỉ là thảo luận.

## 2. Bảng "dài" và một model chung cho 275 khu

- Dữ liệu gốc là bảng **rộng**: mỗi hàng một giờ, mỗi cột một khu.
- Model cần bảng **dài**: mỗi hàng một cặp (giờ, khu) + các đặc trưng. `data.melt_wide` duỗi bảng rộng ra.
- **Một model chung** thay vì 275 model riêng: mỗi khu chỉ có ~4.000 giờ, model chung học quy luật từ mọi khu,
  và dùng được cho khu mới mở.
- Model dự báo **tỉ lệ** trụ bận (0 đến 1) chứ không phải số trụ, để khu 4 trụ và khu 373 trụ so được với nhau.
  Trọng số mỗi hàng = số trụ, nên sai ở khu lớn được tính nặng hơn (đúng với sai số tính bằng "số trụ").
- Thử thêm **mã khu** làm đặc trưng: model **tệ hơn** (học thuộc từng khu). Đây là bằng chứng cho lựa chọn trên.

## 3. Quy tắc vàng chống rò rỉ dữ liệu (leakage)

Dự báo cho giờ `t`, ra lúc `t - 24`: **mọi đặc trưng chỉ được dùng dữ liệu đến `t - 24`**.

| Bẫy | Cách project tránh |
| --- | --- |
| Dùng giá trị khu lân cận **cùng giờ t** | `neighbor_rate_now` lấy lúc ra dự báo (`shift(horizon)`) |
| Dùng giá điện **của giờ t** (có thể bị điều chỉnh theo nhu cầu) | dùng giá **cùng giờ hôm qua** |
| Dùng thời tiết thật của ngày mai | không dùng thời tiết (lúc dự báo chỉ có dự báo thời tiết) |
| Chia train/test ngẫu nhiên | chia theo thời gian, test cả một tháng sau |

Test quan trọng nhất: `test_features_do_not_use_the_future` **đổi toàn bộ dữ liệu sau lúc ra dự báo**
(cho số trụ bận = 0, giá = 99) rồi kiểm tra đặc trưng không đổi. Đây là cách viết test cho leakage.

## 4. Dữ liệu bẩn: "đầy" chưa chắc là đông khách

Trong UrbanEV, "bận" gồm cả trụ hỏng / không sẵn sàng. Có khu báo đầy 100% liên tục **hơn 40 ngày**,
cả ngày lẫn đêm: gần như chắc chắn là trạm ngừng hoạt động.

- `quality.run_lengths`: với mỗi giờ đầy, chuỗi đầy liên tiếp chứa nó dài bao nhiêu giờ.
- Đầy liên tục **>= 24 giờ** → nghi ngừng hoạt động. Hơn một nửa số giờ "đầy" của cả bộ dữ liệu rơi vào
  vài khu như vậy.
- Nếu không lọc: cảnh báo "quá tải" và **đặt thêm trụ vào chỗ trạm đang hỏng** (xem mục đặt trụ trong report).

Bài học phỏng vấn: trước khi tin model, **hỏi dữ liệu được đo thế nào**.

## 5. Baseline: đối thủ phải thắng

| Baseline | Ý nghĩa |
| --- | --- |
| Giữ nguyên lúc dự báo | ngày mai giờ này = hôm nay giờ này |
| Cùng giờ tuần trước | thứ Hai 8 giờ = thứ Hai tuần trước 8 giờ |
| TB cùng giờ 7 ngày | trung bình 7 ngày gần nhất, cùng giờ |

Chuỗi này rất "dính" (tương quan giữa giờ này và cùng giờ hôm qua khoảng 0,6), nên baseline đơn giản đã
khá mạnh. Model chỉ có giá trị nếu thắng được chúng **trên cả 3 tháng test**, không chỉ một tháng.

## 6. Dự báo khoảng và conformal

- **Phân vị P90**: mức mà 90% trường hợp không vượt quá. LightGBM học bằng hàm mất mát
  "pinball" (`objective="quantile"`): phạt dự báo thấp nặng gấp 9 lần dự báo cao.
- Khoảng [P10, P90] **nên** chứa giá trị thật 80% số giờ. Kiểm tra bằng **độ phủ** (coverage).
- **Conformal (CQR)** sửa khoảng bằng một con số `margin` học trên 14 ngày hiệu chỉnh:
  1. điểm lệch = giá trị thật nằm ngoài khoảng bao xa (âm nếu nằm trong);
  2. `margin` = phân vị 80% của điểm lệch;
  3. khoảng mới = [P10 - margin, P90 + margin].
- **Margin theo giờ**: ban đêm trạm đông và ổn định, ban ngày biến động hơn, nên mỗi giờ một margin.
- Đảm bảo lý thuyết cần dữ liệu "đổi chỗ được" (exchangeable). Chuỗi thời gian có Tết, có mùa,
  nên không thoả hoàn toàn: **luôn đo lại độ phủ trên tháng test**, đặc biệt tháng có Tết.

## 7. Từ dự báo đến quyết định

**Cảnh báo (vận hành)**: báo khi P90 >= 90%. Đo bằng precision (cảnh báo có đúng không) và recall
(giờ căng có được báo trước không). P90 báo nhiều hơn P50: bắt được nhiều giờ căng hơn nhưng báo sai
nhiều hơn. Chọn mức nào là **quyết định kinh doanh**: bỏ sót tốn hơn hay báo nhầm tốn hơn?

**Đặt trụ (quy hoạch)**: thuật toán tham lam trong `placement.py`, mỗi lần đặt 1 trụ vào khu giảm được
nhiều giờ căng nhất (tính trên 4 tuần trước), rồi chấm điểm bằng cả tháng sau. Giả định quan trọng:
**nhu cầu không đổi khi thêm trụ**. Thật ra khu luôn đầy đang "giấu" nhu cầu (khách thấy đầy thì đi chỗ khác,
gọi là nhu cầu bị **cắt ngọn**, censored demand), nên lợi ích thật ở các khu đó có thể còn lớn hơn.

## 8. Model nền tảng Chronos-2

- 120 triệu tham số, huấn luyện trước trên rất nhiều chuỗi thời gian; đưa lịch sử 1 tuần vào là ra
  phân vị cho 24 giờ tới, **không cần train** ("zero-shot").
- So sánh công bằng: cùng tháng test, cùng các (khu, giờ), cùng quy tắc chỉ dùng dữ liệu đến lúc ra dự báo.
- Đánh đổi cần nói khi phỏng vấn: độ chính xác, độ phủ của khoảng, **chi phí chạy** (CPU laptop: khoảng
  19 ms mỗi chuỗi, cả tháng mất gần 1 giờ; LightGBM dự báo cả tháng trong vài giây) và việc không cần
  thiết kế đặc trưng.
- Bài báo năm 2026 (Yanes-Pulido và Rodrigues, arXiv 2602.24238) đã thử Chronos-2 trên UrbanEV và thấy nó
  tốt hơn nhiều so với "giữ nguyên"; project này kiểm tra lại với LightGBM làm đối thủ.

## 9. Bài tập nhỏ

1. Đổi `FULL_RATE` trong `quality.py` từ 0,9 thành 0,8 rồi chạy lại. Số giờ căng và precision của cảnh báo
   thay đổi thế nào?
2. Đổi `STUCK_MIN_HOURS` từ 24 thành 12. Có bao nhiêu khu bị nghi ngừng hoạt động thêm? Có hợp lý không?
3. Viết thêm baseline "trung bình cùng giờ, cùng thứ trong 4 tuần" vào `model.baseline_predictions`
   (nhớ: chỉ dùng độ trễ >= horizon). Nó có thắng "TB cùng giờ 7 ngày" không?
4. Mở app, tab "Đặt thêm trụ", kéo số trụ từ 20 lên 300. Vì sao mức giảm giờ căng tăng chậm dần?

## 10. Câu hỏi phỏng vấn có thể gặp

- *Model của em hơn baseline bao nhiêu? Có đáng không?* Trả lời bằng số trong report, theo **từng tháng**,
  và nói thật nếu có tháng chỉ hơn ít.
- *Vì sao dùng LightGBM mà không dùng LSTM / GNN?* Dữ liệu dạng bảng sau khi tạo đặc trưng trễ, LightGBM
  nhanh, dễ giải thích, là baseline mạnh; nhóm tác giả UrbanEV đã có kết quả GCN/LSTM để đối chiếu.
  Và em đã so với một model nền tảng mạnh hơn cả hai.
- *Làm sao biết khoảng dự báo đáng tin?* Đo độ phủ trên dữ liệu chưa thấy, theo giờ trong ngày và theo
  tháng; dùng conformal để sửa nếu lệch.
- *Nếu đem về Việt Nam (V-Green) thì sao?* Cần dữ liệu trạng thái trụ theo giờ; trạm cao tốc dịp Tết là
  trường hợp tương tự "ngày lễ" trong dữ liệu; nên tách trụ hỏng ra khỏi "bận" ngay từ khâu thu thập.
- *Dữ liệu có vấn đề gì?* Trạm hỏng bị tính là "bận"; nhu cầu bị cắt ngọn khi đầy; chỉ 6 tháng nên
  chưa thấy mùa hè.
