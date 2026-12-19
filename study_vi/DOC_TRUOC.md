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

Lỗi thứ hai, khó thấy hơn: **dữ liệu "đứng yên"**. 7,2% số (khu, giờ) có số trụ bận không đổi suốt >= 24 giờ
(tháng 2/2023 là 17%), ở mọi mức kể cả 0. Nhóm tác giả ghi rằng giá trị thiếu được điền bằng giá trị trước đó
(forward fill), nên đây nhiều khả năng là lúc mất dữ liệu (`quality.frozen_mask`).

- Vì sao nguy hiểm? Trên các giờ này, "giữ nguyên" đúng **gần như tuyệt đối** (sai 0,64 trụ). Baseline trông mạnh
  hơn thực tế, và mình từng tưởng model "yếu ở khu nhỏ tháng 2". Đã thử đổi trọng số, train lại mỗi tuần:
  không phải. Bỏ giờ đứng yên ra khi chấm điểm thì "điểm yếu" biến mất.
- Kết luận so với Chronos-2 ở 24 giờ còn **đổi chiều** tuỳ có bỏ giờ đứng yên hay không.
- Cách làm: vẫn train trên mọi giờ, nhưng **chấm điểm trên giờ dữ liệu bình thường**, và báo cả bảng "mọi giờ"
  để người đọc đối chiếu.

Bài học phỏng vấn: trước khi tin model, **hỏi dữ liệu được đo và được điền bù thế nào**. Khi một baseline đơn giản
mạnh bất thường ở một nhóm dữ liệu, hãy nghi dữ liệu trước khi nghi model.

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

**Cảnh báo (vận hành)** — bài học lớn nhất của project:

1. Lần đầu, mình cảnh báo khi P90 của model hồi quy theo giờ >= 90%. Kết quả: **không thắng** quy tắc
   "hôm qua căng thì mai căng". Model hồi quy được tối ưu cho sai số TRUNG BÌNH, còn giờ căng chỉ chiếm
   khoảng 1% số (khu, giờ): giỏi trung bình chưa chắc giỏi bắt sự kiện hiếm.
2. Đặt lại đúng câu hỏi của người vận hành: "tối nay, **ngày mai** khu nào sẽ căng?" → bảng (ngày, khu),
   mục tiêu có / không, model **phân loại** (`alerts.py`), đặc trưng như "7 ngày qua căng bao nhiêu giờ".
   Model mới thắng rõ ở cả 3 tháng.
3. So sánh **ở cùng số cảnh báo mỗi ngày** (k khu): đội vận hành chỉ xử lý được k khu, nên câu hỏi là
   xếp hạng. Precision@k và recall@k công bằng hơn so ngưỡng xác suất (mỗi cách báo nhiều ít khác nhau).
   Chỉ số tổng hợp: PR-AUC (dữ liệu lệch nhiều thì PR-AUC có ý nghĩa hơn ROC-AUC).

**Đặt trụ (quy hoạch)**: thuật toán tham lam trong `placement.py`, mỗi lần đặt 1 trụ vào khu giảm được
nhiều giờ căng nhất (tính trên 4 tuần trước), rồi chấm điểm bằng cả tháng sau. Hai cái bẫy khi đo:

- **Nhu cầu bị cắt ngọn** (censored demand): khi khu đầy, số trụ bận không thể vượt sức chứa, khách thấy đầy
  thì đi chỗ khác và dữ liệu không ghi lại. Nên "thêm 2 trụ là hết căng" chỉ đúng trên giấy. Vì vậy cột
  "Giảm được" bị gắn nhãn **lạc quan**.
- **Thước đo thiên vị:** mình từng đo "% giờ căng nằm ở khu được thêm trụ", nhưng rải mỗi khu 1 trụ sẽ được
  điểm cao. Đổi sang **"% trụ mới nằm ở khu thật sự căng"**: rải đều bị điểm thấp, đúng như trực giác.
- Lọc trạm hỏng chỉ tạo khác biệt **khi trụ ít**: với 10 trụ, cách chưa lọc đặt 5/10 trụ vào 2 khu đang hỏng;
  với 100 trụ thì cả hai cách đều phủ hết các khu cần, nên kết quả giống nhau. Bài học: một bước làm sạch
  dữ liệu có quan trọng hay không phụ thuộc vào **nguồn lực của quyết định**.

## 8. Model nền tảng Chronos-2

- 120 triệu tham số, huấn luyện trước trên rất nhiều chuỗi thời gian; đưa lịch sử 1 tuần vào là ra
  phân vị cho 24 giờ tới, **không cần train** ("zero-shot").
- So sánh công bằng: cùng tháng test, cùng các (khu, giờ), cùng quy tắc chỉ dùng dữ liệu đến lúc ra dự báo.
- Đánh đổi cần nói khi phỏng vấn: độ chính xác, độ phủ của khoảng, **chi phí chạy** (CPU laptop: khoảng
  19 ms mỗi chuỗi, cả tháng mất gần 1 giờ; LightGBM dự báo cả tháng trong vài giây) và việc không cần
  thiết kế đặc trưng.
- Bài báo năm 2026 (Yanes-Pulido và Rodrigues, arXiv 2602.24238) đã thử Chronos-2 trên UrbanEV và thấy nó
  tốt hơn nhiều so với "giữ nguyên"; project này kiểm tra lại với LightGBM làm đối thủ.
- Kết quả tháng 2/2023 (giờ dữ liệu bình thường): trước 24 giờ, Chronos-2 **gần bằng** LightGBM (3,06 so với
  2,98 trụ, khoảng 80% chỉ phủ 75%); trước 1 giờ, Chronos-2 **thắng** (1,25 so với 1,38).
- **Lấy trung bình hai model** cho 2,89 (24 giờ) và 1,24 (1 giờ): tốt hơn cả hai. Vì sao? Hai model sai theo kiểu khác nhau (LightGBM
  dựa vào đặc trưng cùng giờ các ngày trước, Chronos-2 nhìn cả hình dạng chuỗi 1 tuần), nên lỗi một phần
  triệt tiêu nhau. Đây là ý tưởng của **ensemble**. Cẩn thận: mới thử trên 1 tháng, cần kiểm tra thêm.
- Điều mình học được: model nền tảng không thay được hiểu biết về dữ liệu (nó vẫn "dự báo" trạm hỏng là đầy),
  nhưng là một **baseline rất mạnh**, nên luôn thử trước khi tự xây model phức tạp.

## 9. Bài tập nhỏ

1. Đổi `FULL_RATE` trong `quality.py` từ 0,9 thành 0,8 rồi chạy lại. Số khu căng mỗi ngày và PR-AUC của
   cảnh báo thay đổi thế nào? Vì sao sự kiện càng hiếm thì càng khó dự báo?
2. Đổi `STUCK_MIN_HOURS` từ 24 thành 12 (bảng độ nhạy trong report đã làm sẵn). Rồi đổi `FROZEN_MIN_HOURS`
   thành 12: % dữ liệu đứng yên tăng bao nhiêu? Mức hơn của model so với "giữ nguyên" thay đổi thế nào?
3. Viết thêm baseline "trung bình cùng giờ, cùng thứ trong 4 tuần" vào `model.baseline_predictions`
   (nhớ: chỉ dùng độ trễ >= horizon). Nó có thắng "TB cùng giờ 7 ngày" không?
4. Mở app, tab "Đặt thêm trụ", kéo số trụ từ 20 lên 300. Vì sao mức giảm giờ căng tăng chậm dần?

## 10. Câu hỏi phỏng vấn có thể gặp

- *Model của em hơn baseline bao nhiêu? Có đáng không?* Trả lời bằng số trong report, theo **từng tháng**,
  và nói thật nếu có tháng chỉ hơn ít.
- *Có lúc nào model thua cách đơn giản không?* Có, và em ghi lại: (1) ngày lễ (Tết), model chỉ hoà
  "giữ nguyên"; (2) cảnh báo khu căng bằng model hồi quy thua quy tắc "7 ngày qua căng bao nhiêu giờ", phải đổi
  sang model phân loại theo ngày mới thắng; (3) có lúc model "thua" ở khu nhỏ, hoá ra do dữ liệu bị điền bù.
  Biết khi nào model thua, và vì sao, quan trọng không kém biết khi nào nó thắng.
- *Vì sao dùng LightGBM mà không dùng LSTM / GNN?* Dữ liệu dạng bảng sau khi tạo đặc trưng trễ, LightGBM
  nhanh, dễ giải thích, là baseline mạnh; nhóm tác giả UrbanEV đã có kết quả GCN/LSTM để đối chiếu.
  Và em đã so với một model nền tảng mạnh hơn cả hai.
- *Làm sao biết khoảng dự báo đáng tin?* Đo độ phủ trên dữ liệu chưa thấy, theo giờ trong ngày và theo
  tháng; dùng conformal để sửa nếu lệch.
- *Nếu đem về Việt Nam (V-Green) thì sao?* Cần dữ liệu trạng thái trụ theo giờ; trạm cao tốc dịp Tết là
  trường hợp tương tự "ngày lễ" trong dữ liệu; nên tách trụ hỏng ra khỏi "bận" ngay từ khâu thu thập.
- *Dữ liệu có vấn đề gì?* Trạm hỏng bị tính là "bận"; dữ liệu mất kết nối bị điền bù (đứng yên nhiều ngày);
  nhu cầu bị cắt ngọn khi đầy; chỉ 6 tháng nên chưa thấy mùa hè.
