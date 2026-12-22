# Hướng dẫn học EV Charge (đọc trước khi mở code)

Thời lượng gợi ý: **1 tuần** (tuần 3 của `LO_TRINH_HOC.md`), mỗi buổi 60–90 phút. Project lớn nhất về code
(khoảng 1.700 dòng), nên đi theo đúng thứ tự ở mục 4.
Mở kèm [`reports/results.md`](../reports/results.md): mọi con số trong file này lấy từ đó.

Mục tiêu khi học xong: không nhìn code, bạn giải thích được (1) vì sao đặc trưng chỉ được dùng dữ liệu đến lúc
ra dự báo, (2) vì sao phải lọc giờ "đứng yên" và trạm hỏng trước khi chấm điểm, (3) conformal sửa khoảng dự báo
thế nào, (4) vì sao **dự báo tốt hơn chưa chắc ra quyết định tốt hơn**.

---

## 1. Project này trả lời câu hỏi gì?

Ba câu hỏi của người vận hành trạm sạc xe điện (dữ liệu Thâm Quyến, **không phải Việt Nam**):

1. **Ngày mai khu nào sẽ căng** (từ 90% trụ trở lên đang bận ít nhất 1 giờ)? → cảnh báo, mỗi ngày chỉ xử lý được k khu.
2. **Có thêm N trụ, đặt ở đâu** để giảm nhiều giờ căng nhất? → quy hoạch.
3. **Model nền tảng Chronos-2 tải về dùng ngay** có thay được model tự train không?

Đằng sau cả ba là một bài dự báo: tỉ lệ trụ bận của 275 khu, theo giờ, trước 24 giờ và trước 1 giờ.

| Kết quả chính (giờ dữ liệu bình thường, 3 tháng test) | Số |
| --- | ---: |
| MAE trước 24 giờ: "giữ nguyên" → LightGBM | 3,28 → **2,88 trụ** (giảm 12,1%) |
| Khoảng 80% sau conformal: độ phủ thật | **80,0%** |
| Cảnh báo ngày mai: PR-AUC quy tắc "7 ngày qua" → model phân loại theo ngày | 0,63 → **0,70** |
| Cảnh báo bằng model hồi quy (P90 cao nhất) | 0,52 (**thua** quy tắc) |

## 2. Role hướng tới và kỹ năng project chứng minh

| Role | Kỹ năng | Ở đâu |
| --- | --- | --- |
| **Data Scientist** (chính) | Dự báo chuỗi thời gian nhiều chuỗi, baseline, backtest cuốn chiếu | `features.py`, `model.py`, `backtest.py` |
| Data Scientist | Phát hiện lỗi dữ liệu làm sai đánh giá | `quality.py` |
| Data Scientist | Biến dự báo thành quyết định (cảnh báo top-k, đặt trụ tham lam) | `alerts.py`, `placement.py` |
| ML Engineer | Dự báo phân vị + conformal, đo độ phủ | `model.py`, `conformal.py`, `metrics.py` |
| AI / ML Engineer | So với foundation model (Chronos-2) công bằng | `foundation.py`, `run_chronos.py` |
| ML Engineer | Dữ liệu giả cho test / CI, bộ demo cho app chạy trên cloud | `synthetic.py`, `demo.py`, `app/` |

## 3. Kiến thức nền cần học (theo thứ tự)

1. **Chuỗi thời gian cơ bản:** xu hướng, mùa vụ (giờ trong ngày, thứ trong tuần), tự tương quan. (Sách miễn phí
   *Forecasting: Principles and Practice* – Hyndman, chương 2–3, 5)
2. **Baseline dự báo:** naive ("giữ nguyên"), seasonal naive ("cùng giờ tuần trước"), trung bình trượt. (FPP chương 5.2)
3. **Đặc trưng trễ (lag) và cửa sổ trượt** trong pandas: `shift`, `rolling`. Vì sao lag phải ≥ horizon.
4. **Bảng rộng ↔ bảng dài:** `melt`, `pivot`. Một model chung cho nhiều chuỗi ("global model").
5. **MAE, RMSE, WAPE** và khi nào dùng cái nào. (FPP chương 5.8)
6. **Backtest theo thời gian** (rolling origin / time series cross-validation). (FPP chương 5.10)
7. **Hồi quy phân vị** và pinball loss; LightGBM `objective="quantile"`.
8. **Conformal prediction**, cụ thể CQR. (Bài giảng "A Gentle Introduction to Conformal Prediction" –
   Angelopoulos & Bates, mục 1–2)
9. **Phân loại sự kiện hiếm:** precision@k, recall@k, PR-AUC (đã học ở Sentinel).
10. **Thuật toán tham lam** (greedy) và lợi ích biên giảm dần.
11. **Foundation model cho chuỗi thời gian:** zero-shot là gì (đọc README của Chronos trên GitHub amazon-science).

## 4. Đọc code theo thứ tự

Với mỗi file, tự trả lời: *nhận gì? trả gì? vì sao cần? test nào bảo vệ nó?*

| # | File | Nhận → trả | Điều cần hiểu | Test bảo vệ |
| --- | --- | --- | --- | --- |
| 1 | `src/download.py` | URL GitHub → 9 file CSV trong `data/raw/` | Nguồn dữ liệu, giấy phép CC0 | – |
| 2 | `src/data.py` | CSV → `UrbanEV` (bảng rộng) → bảng dài | Sức chứa khu = **tổng** trụ của các trạm trong khu (`inf.csv` theo trạm). `check_consistency` dừng ngay nếu file không khớp. `melt_wide` duỗi bảng rộng | `test_zone_capacity_sums_stations_by_zone`, `test_load_urbanev_rejects_busy_above_capacity`, `test_read_adjacency_removes_diagonal` |
| 3 | `src/synthetic.py` | → dữ liệu giả cùng định dạng | Để test và CI chạy không cần tải 50 MB. Số liệu trên dữ liệu giả **không có ý nghĩa** | `test_synthetic_data_is_reproducible_and_valid` |
| 4 | `src/quality.py` | bảng rộng → mặt nạ giờ "hỏng", giờ "đứng yên" | `run_lengths`: mỗi giờ thuộc chuỗi dài bao nhiêu. Đầy ≥ 24 giờ liền = nghi trạm ngừng. Không đổi ≥ 24 giờ liền = nghi điền bù | `test_run_lengths`, `test_stuck_full_mask_flags_only_long_full_runs`, `test_frozen_mask_flags_long_unchanged_runs_at_any_level` |
| 5 | `src/features.py` | bảng rộng + horizon → bảng dài có đặc trưng | Tính trên bảng **rộng** (shift một lần cho mọi khu) rồi mới duỗi. Mọi `shift` ≥ horizon. Giá điện lấy cùng giờ của ngày đã biết. `neighbor_mean` dùng ma trận kề | `test_features_do_not_use_the_future` (quan trọng nhất), `test_lag_hours_never_smaller_than_horizon`, `test_neighbor_mean_uses_only_adjacent_zones` |
| 6 | `src/metrics.py` | thật + dự báo → MAE, RMSE, WAPE, độ phủ, độ rộng, pinball | Tính theo **số trụ** cho dễ hiểu | `test_point_metrics_on_small_example`, `test_pinball_loss_punishes_under_prediction_more_for_high_quantile` |
| 7 | `src/model.py` | bảng đặc trưng → baseline + 3 model LightGBM (P10, P50, P90) | Dự báo **tỉ lệ** rồi nhân số trụ. Trọng số = số trụ. `predict_quantiles` sắp xếp lại khi các phân vị "cắt nhau" | `test_run_fold_returns_ordered_quantiles_within_bounds`, `test_model_beats_baseline_on_synthetic_data` |
| 8 | `src/conformal.py` | khoảng P10–P90 + đoạn hiệu chỉnh → khoảng đã sửa | Điểm lệch, phân vị 80% → `margin`, nới / thu khoảng. Một margin chung hoặc theo giờ | `test_conformity_scores_negative_inside_positive_outside`, `test_conformal_margin_shrinks_interval_that_is_too_wide` |
| 9 | `src/backtest.py` | bảng + fold → dự báo của tháng test | Mỗi fold: train → 14 ngày hiệu chỉnh → 1 tháng test. Không train lại trong tháng test | `test_monthly_folds_cover_last_months_without_overlap`, `test_split_fold_keeps_time_order` |
| 10 | `src/alerts.py` | dữ liệu giờ → bảng (ngày, khu) → điểm cảnh báo | Đặc trưng tính **đến hết hôm qua** (`shift(1)`). Bỏ ngày trạm hỏng. So 4 cách chấm điểm ở cùng k | `test_daily_table_does_not_use_today_or_the_future`, `test_top_k_metrics_on_hand_computed_example` |
| 11 | `src/placement.py` | lịch sử 4 tuần → số trụ thêm mỗi khu | Tham lam với LOOKAHEAD = 5 trụ (vì số trụ nguyên). So với chia theo tỉ lệ và "biết trước" | `test_allocate_greedy_prefers_zone_with_more_tight_hours`, `test_compare_plans_cleaning_avoids_wasting_piles_on_broken_zone` |
| 12 | `src/foundation.py` + `run_chronos.py` | lịch sử 512 giờ → phân vị Chronos-2 | Cắt lịch sử **kết thúc đúng lúc ra dự báo**. Chạy CPU gần 1 giờ / tháng | `test_context_windows_end_at_origin`, `test_rolling_forecast_uses_only_history_up_to_origin` |
| 13 | `src/run_backtest.py` | chạy tất cả → `reports/results.md`, biểu đồ, parquet | Đọc `main()` từ trên xuống; mỗi hàm `*_table` sinh một bảng trong report | `test_point_table_errors_are_in_piles`, `test_markdown_formats_percent_and_integer_columns` |
| 14 | `src/demo.py` | kết quả backtest → bộ demo nhỏ trong `demo/` | Để app chạy trên Streamlit Cloud không cần dữ liệu gốc; làm tròn, nén zstd | `test_demo_keeps_only_columns_the_app_needs` |
| 15 | `app/streamlit_app.py` | dự báo / demo → giao diện 3 tab | "Ngày mai khu nào căng?", "Xem một khu", "Đặt thêm trụ" | `test_app_has_three_tabs` |

Mẹo: đọc `tests/conftest.py` và `synthetic.py` trước để biết dữ liệu nhỏ dùng trong test trông thế nào.

## 5. Ý tưởng chính (phải nói được không cần nhìn)

### 5.1. Bảng "dài" và một model chung cho 275 khu

- Dữ liệu gốc là bảng **rộng**: mỗi hàng một giờ, mỗi cột một khu.
- Model cần bảng **dài**: mỗi hàng một cặp (giờ, khu) + các đặc trưng. `data.melt_wide` duỗi bảng rộng ra.
- **Một model chung** thay vì 275 model riêng: mỗi khu chỉ có ~4.000 giờ, model chung học quy luật từ mọi khu,
  và dùng được cho khu mới mở.
- Model dự báo **tỉ lệ** trụ bận (0 đến 1) chứ không phải số trụ, để khu 4 trụ và khu 373 trụ so được với nhau.
  Trọng số mỗi hàng = số trụ, nên sai ở khu lớn được tính nặng hơn (đúng với sai số tính bằng "số trụ").
- Thử thêm **mã khu** làm đặc trưng: model **tệ hơn** (học thuộc từng khu). Đây là bằng chứng cho lựa chọn trên.

### 5.2. Quy tắc vàng chống rò rỉ dữ liệu (leakage)

Dự báo cho giờ `t`, ra lúc `t - 24`: **mọi đặc trưng chỉ được dùng dữ liệu đến `t - 24`**.

| Bẫy | Cách project tránh |
| --- | --- |
| Dùng giá trị khu lân cận **cùng giờ t** | `neighbor_rate_now` lấy lúc ra dự báo (`shift(horizon)`) |
| Dùng giá điện **của giờ t** (có thể bị điều chỉnh theo nhu cầu) | dùng giá **cùng giờ hôm qua** |
| Dùng thời tiết thật của ngày mai | không dùng thời tiết (lúc dự báo chỉ có dự báo thời tiết) |
| Chia train/test ngẫu nhiên | chia theo thời gian, test cả một tháng sau |

Test quan trọng nhất: `test_features_do_not_use_the_future` **đổi toàn bộ dữ liệu sau lúc ra dự báo**
(cho số trụ bận = 0, giá = 99) rồi kiểm tra đặc trưng không đổi. Đây là cách viết test cho leakage.

### 5.3. Dữ liệu bẩn: "đầy" chưa chắc là đông khách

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

### 5.4. Baseline: đối thủ phải thắng

| Baseline | Ý nghĩa |
| --- | --- |
| Giữ nguyên lúc dự báo | ngày mai giờ này = hôm nay giờ này |
| Cùng giờ tuần trước | thứ Hai 8 giờ = thứ Hai tuần trước 8 giờ |
| TB cùng giờ 7 ngày | trung bình 7 ngày gần nhất, cùng giờ |

Chuỗi này rất "dính" (tương quan giữa giờ này và cùng giờ hôm qua khoảng 0,6), nên baseline đơn giản đã
khá mạnh. Model chỉ có giá trị nếu thắng được chúng **trên cả 3 tháng test**, không chỉ một tháng.

### 5.5. Dự báo khoảng và conformal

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

### 5.6. Từ dự báo đến quyết định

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

### 5.7. Model nền tảng Chronos-2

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

## 6. Đọc số liệu: từng bảng trong `reports/results.md` nói gì?

**Mục 1 – Chất lượng dữ liệu.**
- 8.816 (khu, giờ) đầy 100%, trong đó **56% (4.933 giờ)** thuộc chuỗi đầy ≥ 24 giờ liền, dồn ở **9 khu**
  (khu 890: 1.984 giờ, khu 651: 1.735 giờ). Đây là trạm ngừng hoạt động, không phải đông khách.
- Bảng "độ dài các lần đầy": 2.350 lần chỉ 1 giờ, rất ít lần 13–48 giờ, rồi có 16 lần > 2 ngày. Vì hai nhóm
  tách xa nhau, ngưỡng 12, 24 hay 48 giờ cho kết luận **gần như nhau** (bảng độ nhạy: 58,3% / 56,0% / 54,3%).
  Đây là cách bảo vệ một ngưỡng "tự chọn" khi bị hỏi.
- Dữ liệu "đứng yên": **7,2%** (khu, giờ), ở 184 khu, tháng 2/2023 lên tới **17,1%**.

**Mục 2.1 – Trước 24 giờ, giờ bình thường:**

| Cách | MAE (trụ) | WAPE |
| --- | ---: | ---: |
| Giữ nguyên lúc dự báo | 3,28 | 17,4% |
| Cùng giờ tuần trước | 4,32 | 23,0% |
| TB cùng giờ 7 ngày | 3,32 | 17,6% |
| **LightGBM (P50)** | **2,88** | **15,3%** |

- Model thắng **cả 3 tháng** (2,81 / 2,88 / 2,98 so với 3,38 / 3,10 / 3,37). Thắng mọi tháng mới đáng tin.
- Bảng "mọi giờ": LightGBM chỉ hơn 9,6% (thay vì 12,1%) vì "giữ nguyên" đúng gần tuyệt đối ở giờ đứng yên.
- **Khoảng 80%:** gốc phủ 79,5%; conformal một margin chung **80,0%**; theo giờ 79,9% và giờ tệ nhất tốt hơn
  (79,1% so với 78,3%). Độ rộng trung bình ~9,1 trụ. Tháng 1/2023 (có Tết dương lịch) phủ thấp hơn: 78,1%.
- **Chronos-2 (tháng 2/2023):** MAE 3,06 so với LightGBM 2,98; khoảng chỉ phủ 75,2%. **Trung bình hai model: 2,89**,
  tốt hơn cả hai.
- **Ngày lễ:** model chỉ **hoà** "giữ nguyên" (2,89 so với 2,83). **Giờ đứng yên:** "giữ nguyên" sai 0,64,
  model sai 1,41 → nếu không tách ra, bạn sẽ tưởng model kém.
- **Đặc trưng quan trọng:** `rate_lag_24h` (46%), `rate_same_hour_mean_7d` (28%), `rate_lag_168h` (10%).
  Cùng giờ hôm qua và tuần trước quyết định gần hết: chuỗi rất "dính".

**Mục 2.2 – Trước 1 giờ:** "giữ nguyên" đã rất mạnh (1,59 trụ) vì 1 giờ thay đổi ít; LightGBM 1,39 (giảm 12,3%).
Ở đây **Chronos-2 thắng** (1,25 so với 1,38). Các baseline "tuần trước", "7 ngày" thua xa vì bỏ qua giờ vừa rồi.

**Mục 3 – Cảnh báo ngày mai** (trung bình 7,4 khu căng / ngày):

| Cách chấm điểm | PR-AUC | Precision k=8 | Recall k=8 |
| --- | ---: | ---: | ---: |
| Hôm qua: tỉ lệ bận cao nhất | 0,52 | 54,4% | 59,0% |
| 7 ngày qua: số giờ căng | 0,63 | 55,6% | 60,2% |
| Model hồi quy: P90 cao nhất | 0,52 | 48,8% | 52,9% |
| **Model phân loại theo ngày** | **0,70** | **59,7%** | **64,8%** |

Bài học lớn nhất: model hồi quy dự báo giờ **tốt nhất** lại cảnh báo **kém nhất**. Đổi câu hỏi (theo ngày,
có / không) mới thắng.

**Mục 4 – Đặt trụ** (cộng 3 tháng, 2.265 giờ căng):
- 10 trụ / tháng: chia theo số trụ đang có chỉ 13,3% trụ đặt đúng chỗ, giảm 0%; theo lịch sử **chưa lọc** trạm hỏng
  thì 16/30 trụ vào khu hỏng; **đã lọc** thì 0 trụ vào khu hỏng, 96,7% đúng chỗ, giảm 39,8% (lạc quan);
  trần lý thuyết 48,1%.
- 100 trụ / tháng: lọc hay không cho cùng kết quả (86,9%) vì đủ trụ phủ hết khu cần → lọc dữ liệu quan trọng
  hay không **tuỳ nguồn lực**.
- Cột "Giảm được" là **lạc quan** vì nhu cầu bị cắt ngọn khi đầy.

## 7. Chạy lại từ đầu

```powershell
cd D:\Kaggle\Project\ev-charge
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                          # không cần dữ liệu thật
python -m src.run_backtest --synthetic       # chạy thử cả quy trình trên dữ liệu giả, vài chục giây
python -m src.download                       # (đã có sẵn trong data/raw trên máy bạn)
python -m src.run_backtest                   # dữ liệu thật, khoảng 15 phút
python -m src.run_backtest --reuse           # chỉ tính lại bảng / biểu đồ từ dự báo đã lưu
python -m streamlit run app/streamlit_app.py
```

Chronos-2 (tuỳ chọn, ~460 MB, gần 1 giờ CPU): `pip install -r requirements-chronos.txt`, rồi
`python -m src.run_chronos --month 2023-02`, rồi `python -m src.run_backtest --reuse`.
App đang chạy công khai: https://ev-charge-forecast.streamlit.app

## 8. Bài tập (dễ → khó)

1. Lấy 1 khu, vẽ tỉ lệ bận 2 tuần bằng pandas. Chỉ ra mùa vụ theo giờ và theo thứ. Vì sao "cùng giờ hôm qua" là đặc trưng mạnh nhất?
2. Tính tay MAE, RMSE, WAPE của 5 cặp (thật, dự báo) tự đặt, rồi so với `src/metrics.py`.
3. Tính tay pinball loss của P90 cho một lần dự báo thấp 2 trụ và một lần dự báo cao 2 trụ. Vì sao phạt khác nhau 9 lần?
4. **Phá có chủ đích:** trong `features.lag_hours`, thêm độ trễ 1 giờ cho horizon 24. Chạy `pytest`:
   test nào đỏ? MAE trên dữ liệu giả đẹp lên bao nhiêu? Giải thích vì sao đó là rò rỉ. (Hoàn tác bằng `git checkout`.)
5. Viết thêm baseline "trung bình cùng giờ, cùng thứ trong 4 tuần" (chỉ dùng độ trễ ≥ horizon). Nó có thắng "TB cùng giờ 7 ngày" không?
6. Tự viết `conformal_margin(scores, 0.8)` không nhìn code; kiểm tra bằng `test_conformal_margin_reaches_target_coverage_on_calibration_data`.
7. Đổi `FULL_RATE` từ 0,9 thành 0,8: số khu căng mỗi ngày và PR-AUC cảnh báo đổi thế nào? Vì sao sự kiện càng hiếm càng khó dự báo?
8. Đổi `FROZEN_MIN_HOURS` thành 12: % dữ liệu đứng yên tăng bao nhiêu? Mức hơn của model so với "giữ nguyên" đổi ra sao?
9. Mở app, tab "Đặt thêm trụ", kéo số trụ 20 → 300. Vì sao mức giảm giờ căng tăng chậm dần (lợi ích biên giảm dần)?
10. (Khó) Thêm đặc trưng thời tiết bằng **dự báo** thời tiết (không phải thời tiết thật) — giải thích vì sao dùng thời tiết thật là rò rỉ.

## 9. Câu hỏi phỏng vấn có thể gặp (kèm ý trả lời)

- **Model hơn baseline bao nhiêu, có đáng không?** MAE 2,88 so với 3,28 trụ (−12%), thắng cả 3 tháng. Ngày lễ thì chỉ hoà.
- **Có lúc nào model thua cách đơn giản?** Có: ngày lễ; cảnh báo bằng model hồi quy thua quy tắc "7 ngày qua"; và
  "thua ở khu nhỏ" hoá ra do dữ liệu bị điền bù. Biết khi nào thua và vì sao quan trọng ngang khi nào thắng.
- **Vì sao một model chung cho 275 khu?** Mỗi khu ít dữ liệu; model chung học quy luật chung, dùng được cho khu mới;
  thử thêm mã khu thì tệ hơn (học thuộc).
- **Chống rò rỉ thế nào?** Mọi đặc trưng chỉ dùng dữ liệu đến lúc ra dự báo; test `test_features_do_not_use_the_future`
  thay toàn bộ dữ liệu tương lai bằng số vô lý rồi kiểm tra đặc trưng không đổi.
- **Conformal là gì, có đảm bảo gì?** Học một margin trên đoạn hiệu chỉnh để khoảng phủ đúng 80%. Đảm bảo cần dữ liệu
  "đổi chỗ được"; chuỗi thời gian không thoả hẳn nên em đo lại độ phủ trên từng tháng test.
- **Vì sao LightGBM mà không LSTM / GNN?** Dữ liệu bảng sau khi có đặc trưng trễ; nhanh, dễ giải thích; và em đã so
  với foundation model Chronos-2.
- **Chronos-2 có thay được model tự train không?** Trước 24 giờ gần bằng, trước 1 giờ thắng; trung bình hai model tốt
  hơn cả hai; nhưng chạy chậm hơn nhiều và vẫn "dự báo" trạm hỏng là đầy.
- **Dữ liệu có vấn đề gì?** Trạm hỏng tính là "bận"; mất dữ liệu bị điền bù; nhu cầu bị cắt ngọn khi đầy; chỉ 6 tháng.
- **Đem về Việt Nam (V-Green) thì sao?** Cần trạng thái trụ theo giờ, tách trụ hỏng ngay khi thu thập; trạm cao tốc dịp Tết giống "ngày lễ" ở đây.

## 10. Giới hạn (nói thẳng khi phỏng vấn)

- Dữ liệu Thâm Quyến 9/2022–2/2023, **không phải Việt Nam**, chỉ 6 tháng (chưa có mùa hè).
- "Giảm giờ căng" khi đặt trụ là **lạc quan** (giả định nhu cầu không đổi, nhu cầu bị cắt ngọn).
- Chronos-2 mới so trên **1 tháng**; Chronos-3 (ra 6/12/2026) chưa thử.
- Ngày lễ model chỉ hoà baseline; tháng có Tết độ phủ khoảng thấp hơn 80%.
- Ngưỡng "≥ 24 giờ = hỏng" là suy luận từ dữ liệu, chưa được nhà vận hành xác nhận.

## 11. Dòng CV mẫu (tiếng Anh)

> **EV Charge – day-ahead EV charging congestion forecasting** (LightGBM, conformal prediction, Chronos-2, Streamlit)
> - Forecast hourly occupancy of 17,532 charging piles in 275 zones (UrbanEV, Shenzhen) with a global LightGBM
>   quantile model and leakage-safe features; over a 3-month rolling backtest it cut MAE by 12% vs. persistence
>   on clean hours (2.88 vs 3.28 piles), and conformal 80% intervals covered 80.0%.
> - Found two data-quality issues that distorted evaluation: 7.2% of zone-hours were forward-filled "frozen" values
>   that inflated the naive baseline, and 56% of "100% full" hours came from zones stuck at 100% for 24+ hours.
> - Showed better forecasts did not mean better decisions: for next-day congestion alerts the regression model lost
>   to a 7-day rule (PR-AUC 0.52 vs 0.63) while a day-level classifier won (0.70).

## 12. Tự kiểm tra trước khi sang Scam Hunter

- ☐ Vẽ được khung backtest (train → 14 ngày hiệu chỉnh → tháng test) và giải thích vì sao không chia ngẫu nhiên.
- ☐ Giải thích được vì sao lag phải ≥ horizon, và test nào chặn lỗi đó.
- ☐ Kể được 2 lỗi dữ liệu và chúng làm sai đánh giá thế nào.
- ☐ Giải thích được conformal bằng 3 bước, không nhìn code.
- ☐ Giải thích được vì sao model hồi quy tốt nhất lại cảnh báo kém nhất.
- ☐ Làm xong bài tập 2, 4, 6; trả lời trôi 7/9 câu ở mục 9.
- ☐ Nói pitch 30 giây bằng tiếng Anh.
