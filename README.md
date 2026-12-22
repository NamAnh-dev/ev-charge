# EV Charge: ngày mai trạm sạc nào sẽ quá tải?

> Dự báo tốt hơn chưa chắc ra quyết định tốt hơn. Trên 275 khu, 17.532 trụ sạc ở Thâm Quyến (bộ dữ liệu mở
> UrbanEV), model LightGBM dự báo trước 24 giờ tốt hơn baseline 12%, nhưng khi dùng nó để cảnh báo "ngày mai
> khu nào quá tải" thì lại thua một quy tắc đơn giản. Mình tìm ra vì sao và sửa đúng chỗ, phát hiện hai
> lỗi dữ liệu làm sai cả đánh giá lẫn quyết định (trạm hỏng bị ghi là "đầy", dữ liệu mất kết nối bị điền bù),
> và so với Chronos-2, model nền tảng của Amazon dùng ngay không cần train.
> Dữ liệu là của Trung Quốc, không phải dữ liệu Việt Nam.

**Trạng thái:** bản đầu tiên đã chạy xong. Đã đo trên dữ liệu thật (backtest 3 tháng),
57 test, `ruff` không báo lỗi. Có app Streamlit 3 tab, chạy được ngay sau khi clone nhờ bộ demo 3,5 MB.

**Xem demo online:** https://ev-charge-forecast.streamlit.app (app miễn phí sẽ "ngủ" nếu vài ngày không ai mở;
khi đó bấm nút đánh thức và chờ khoảng 1 phút).

![App: tối nay cảnh báo những khu nào ngày mai sẽ căng](docs/app_canh_bao.jpg)

*Tab "Ngày mai khu nào căng?": chọn một ngày trong 3 tháng test, đội vận hành xử lý được 8 khu, model xếp hạng
khu nào đáng lo nhất. Cột "Thật sự căng?" là đáp án thật của ngày hôm đó (model không được thấy).*

## Kết quả chính (3 tháng test 12/2022 – 2/2023, model chưa từng thấy tháng đó)

**1. Hai lỗi dữ liệu, phải tìm ra trước khi tin bất kỳ con số nào.**

- **Dữ liệu "đứng yên":** 7,2% số (khu, giờ) có số trụ bận không đổi suốt >= 24 giờ, ở mọi mức (kể cả 0),
  riêng tháng 2/2023 là 17%. Một khu 20 trụ không thể giữ đúng một con số cả ngày đêm; nhóm tác giả ghi rằng
  giá trị thiếu được điền bằng giá trị trước đó, nên đây nhiều khả năng là lúc mất dữ liệu. Trên các giờ này
  cách "giữ nguyên" đúng gần như tuyệt đối (sai 0,64 trụ), làm baseline trông mạnh hơn thực tế. Mọi bảng dưới đây
  chấm trên giờ dữ liệu bình thường; bảng "mọi giờ" để đối chiếu nằm trong [`reports/results.md`](reports/results.md).
- **Trạm hỏng bị ghi là "đầy":** "bận" trong UrbanEV gồm cả trụ hỏng. 56% số giờ "đầy 100%" nằm trong các
  chuỗi đầy liên tục >= 24 giờ, ở 9 khu. Các lần đầy hoặc rất ngắn (83% chỉ 1 giờ) hoặc kéo dài nhiều ngày,
  chỉ 15 lần dài 13–48 giờ, nên ngưỡng 12, 24 hay 48 giờ cho kết luận gần như nhau (58%, 56%, 54%).
  Khu 890 trước đó chỉ bận trung bình 16%, rồi đầy 100% gần như suốt 85 ngày (lần dài nhất 41 ngày liền).

**2. Dự báo trước 24 giờ: thắng baseline ở cả 3 tháng.**

| Cách dự báo (275 khu, giờ dữ liệu bình thường) | Sai số TB (trụ) | WAPE* | So với "giữ nguyên" |
| --- | ---: | ---: | ---: |
| Giữ nguyên: ngày mai giờ này = hôm nay giờ này | 3,28 | 17,4% | |
| Cùng giờ tuần trước | 4,32 | 23,0% | tệ hơn 32% |
| Trung bình cùng giờ 7 ngày | 3,32 | 17,6% | tệ hơn 1% |
| **LightGBM (P50), một model cho mọi khu** | **2,88** | **15,3%** | **tốt hơn 12,1%** |

\* WAPE = tổng sai số / tổng số trụ bận: không bị khu lớn chi phối như sai số tính bằng trụ.

- Tốt hơn ở cả 3 tháng (17%, 7%, 12%), ở khu nhỏ lẫn khu lớn, chủ yếu vào ban ngày 8–19 giờ khi nhu cầu
  biến động. Nếu chấm cả giờ dữ liệu đứng yên, mức hơn chỉ còn 9,6%, và tháng 2 model còn thua "giữ nguyên" ở
  khu nhỏ: một "điểm yếu" hoàn toàn do dữ liệu bị điền bù (mình đã thử đổi trọng số, train lại mỗi tuần, đều không phải).
**Từng tháng test** (mỗi tháng train lại trên dữ liệu trước đó; số lấy từ [`reports/results.md`](reports/results.md)):

| Tháng | Sai số TB "giữ nguyên" | Sai số TB LightGBM | Tốt hơn | Khoảng 80% phủ (gốc) | Sau conformal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12/2022 | 3,38 | 2,81 | 17% | 80,4% | 80,5% |
| 1/2023 | 3,10 | 2,88 | 7% | 78,1% | 78,1% |
| 2/2023 | 3,37 | 2,98 | 12% | 80,2% | 81,7% |

- Ngày lễ (Tết dương lịch, Tết Nguyên đán): gần như hoà "giữ nguyên" (2,89 so với 2,83 trụ).
- Khoảng dự báo 80% chứa giá trị thật 79,5% số giờ ngay khi chưa hiệu chỉnh; conformal chỉ đưa lên 80,0%.
  Ở dự báo trước 1 giờ, khoảng gốc quá rộng (phủ 82,5%), conformal thu hẹp lại còn 79,2%. Kết luận: với model này,
  conformal không cần cho vận hành; giữ lại như một bước kiểm tra khoảng dự báo có đáng tin không.
  Conformal giả định dữ liệu dùng để hiệu chỉnh (14 ngày trước tháng test) "giống" dữ liệu test; với chuỗi thời gian
  giả định này không chắc đúng (mùa vụ, Tết), nên mình kiểm tra độ phủ theo **từng tháng**: 78–82%, không tháng nào lệch xa 80%.

![Sai số theo giờ trong ngày](reports/mae_by_hour.png)

**So với model nền tảng Chronos-2 (không train, không thiết kế đặc trưng), tháng 2/2023, giờ dữ liệu bình thường:**

| Cách dự báo | Sai số TB, trước 24 giờ | RMSE, trước 24 giờ | Khoảng 80% phủ | Sai số TB, trước 1 giờ |
| --- | ---: | ---: | ---: | ---: |
| Giữ nguyên | 3,37 | 5,86 | | 1,57 |
| LightGBM tự train | 2,98 | 5,09 | 81,9% | 1,38 |
| Chronos-2 zero-shot | 3,06 | 5,32 | 75,2% | 1,25 |
| **Trung bình LightGBM và Chronos-2** | **2,89** | **4,93** | | **1,24** |

- Chỉ nhìn 1 tuần lịch sử của từng khu, Chronos-2 gần bằng LightGBM ở dự báo trước 24 giờ (khoảng 80% hơi hẹp,
  chỉ phủ 75%) và thắng ở dự báo trước 1 giờ (tốt hơn 9%).
- Hai model sai theo kiểu khác nhau: lấy trung bình tốt hơn cả hai. Đây là trung bình đơn giản, không chỉnh
  trọng số, nhưng mới thử trên một tháng.
- Đổi lại, Chronos-2 chạy CPU laptop mất 87 phút cho một tháng (chạy song song việc khác);
  LightGBM train khoảng 2 phút, dự báo cả tháng trong vài giây.
- Lưu ý: nếu chấm cả giờ dữ liệu đứng yên, Chronos-2 lại "thắng" LightGBM ở 24 giờ (2,71 so với 2,76). Kết luận
  đổi chiều chỉ vì cách làm sạch dữ liệu.
- Phiên bản: Chronos-2 (`amazon/chronos-2`, thư viện `chronos-forecasting` 3.0.0) là **mốc so sánh cố định**, chạy ngày
  20/12/2026. Amazon đã ra Chronos-3 ngày 6/12/2026; chưa thử, nên không coi kết quả trên là của model nền tảng mới nhất.

**3. Cảnh báo "ngày mai khu nào căng": model hồi quy tốt về trung bình nhưng KHÔNG giỏi bắt sự kiện hiếm.**

Mỗi tối chọn k khu để cảnh báo (trung bình 7,4 khu căng mỗi ngày; căng = ít nhất 1 giờ có >= 90% trụ bận).
Mọi cách được chấm trên cùng các (ngày, khu), bỏ các ngày trạm hỏng hoặc dữ liệu đứng yên:

| Cách xếp hạng khu | PR-AUC | Precision / Recall (k = 5) | Precision / Recall (k = 8) |
| --- | ---: | ---: | ---: |
| Hôm qua bận cao nhất bao nhiêu | 0,52 | 64,0% / 43,4% | 54,4% / 59,0% |
| 7 ngày qua căng bao nhiêu giờ | 0,63 | 65,3% / 44,3% | 55,6% / 60,2% |
| Model hồi quy theo giờ: P90 cao nhất của ngày | 0,52 | 56,4% / 38,3% | 48,8% / 52,9% |
| **Model phân loại theo ngày** | **0,70** | **71,8% / 48,6%** | **59,7% / 64,8%** |

- Model hồi quy (mục 2) chỉ ngang quy tắc "hôm qua" và thua quy tắc "7 ngày qua": nó tối ưu sai số trung bình,
  còn giờ căng chỉ chiếm ~1%.
- Đặt lại đúng câu hỏi của người vận hành (theo ngày, có / không) thì model mới thắng, ở cả 3 tháng
  (PR-AUC 0,66 / 0,80 / 0,71 so với 0,61 / 0,67 / 0,66 của quy tắc "7 ngày qua").
- Thật ra với k = 8, model chỉ hơn quy tắc "7 ngày qua" khoảng 0,3 khu đúng mỗi ngày. Cần đơn giản thì
  quy tắc đó đã đủ tốt; model đáng dùng hơn khi đội vận hành chỉ xử lý được ít khu (k = 5: 72% so với 65%).

- **Bỏ ngày nghi trạm hỏng có làm model đẹp giả không?** Tối hôm trước không ai biết mai trạm nào hỏng, nên đã đo thêm
  trên **mọi** ngày (`python -m src.alerts_all_days`, [`reports/alerts_all_days.md`](reports/alerts_all_days.md)):
  PR-AUC giảm từ 0,70 xuống 0,67 nhưng vẫn hơn quy tắc "7 ngày qua" (0,60). Nếu tính cả trạm hỏng là "căng"
  (tài xế đến không sạc được) thì 0,68 so với 0,59.

**4. Đặt thêm trụ: dữ liệu bẩn làm sai quyết định, nhưng chỉ khi nguồn lực ít.**

Quyết định bằng 4 tuần trước, chấm bằng tháng sau, cộng 3 tháng; thử cả 3 mức số trụ:

| Mỗi tháng thêm | Cách đặt | Trụ vào khu nghi hỏng | Trụ đặt đúng chỗ* | Giờ căng giảm** |
| --- | --- | ---: | ---: | ---: |
| 10 trụ | Chia theo số trụ đang có | 0 / 30 | 13% | 0% |
| 10 trụ | Theo 4 tuần trước, **chưa lọc** trạm hỏng | 16 / 30 | 83% | 29% |
| 10 trụ | Theo 4 tuần trước, **đã lọc** trạm hỏng | 0 / 30 | **97%** | **40%** |
| 25 trụ | chưa lọc / đã lọc | 18 / 8 (trên 75) | 92% / 92% | 65% / 65% |
| 100 trụ | chưa lọc / đã lọc | giống hệt nhau | 74% | 87% |

\* % trụ mới nằm ở khu thật sự có giờ căng tháng đó (không cần giả định).
\*\* Giả định nhu cầu không đổi khi thêm trụ; lạc quan, vì khi khu đầy dữ liệu không ghi lại khách phải bỏ đi.

Lọc trạm hỏng chỉ tạo khác biệt khi trụ ít (10 trụ: một nửa số trụ bị phí). Khi trụ nhiều, cả hai cách đều phủ
hết các khu cần, nên kết quả như nhau.

Chi tiết đầy đủ: [`reports/results.md`](reports/results.md).

## Cách hoạt động

```
UrbanEV (giờ x khu) ──► kiểm tra chất lượng ──► đặc trưng (chỉ dùng dữ liệu đến lúc ra dự báo)
                         (trạm "đầy" 24 giờ liền                │
                          = nghi ngừng hoạt động)               ▼
                                          LightGBM phân vị P10 / P50 / P90 (một model cho mọi khu)
                                                                │
                                          conformal: nới / thu khoảng cho đúng 80% (học trên 14 ngày)
                                                                │
                      ┌─────────────────────────────────────────┼──────────────────────────┐
                      ▼                                         ▼                          ▼
          cảnh báo khu sắp căng                     so với Chronos-2 zero-shot     đặt thêm N trụ ở đâu
          (P90 >= 90%, trước 24 giờ)                (cùng tháng, cùng khu, giờ)    (tham lam, chấm bằng tháng sau)
```

- Một model chung cho 275 khu, dự báo tỉ lệ trụ bận (khu 4 trụ và khu 373 trụ so được với nhau),
  trọng số = số trụ. Mình có thử thêm mã khu làm đặc trưng nhưng model tệ hơn (học thuộc từng khu), nên bỏ.
- **Chống rò rỉ dữ liệu:** dự báo cho giờ `t` chỉ dùng dữ liệu đến `t - 24`: khu lân cận lấy lúc ra dự báo,
  giá điện lấy cùng giờ hôm qua, không dùng thời tiết tương lai. Có test đổi toàn bộ dữ liệu tương lai rồi
  kiểm tra đặc trưng không đổi.
- **Backtest theo tháng:** test lần lượt 12/2022, 1/2023 (có Tết Nguyên đán), 2/2023; model chỉ học dữ liệu
  trước đó; 14 ngày ngay trước tháng test dùng để hiệu chỉnh khoảng.
- **Dự báo khoảng:** LightGBM học phân vị bằng hàm mất mát pinball; conformal (CQR) đo khoảng lệch trên
  14 ngày hiệu chỉnh rồi nới hoặc thu khoảng, có bản một margin chung và bản một margin cho mỗi giờ trong ngày.
- Chronos-2 (120 triệu tham số, Apache-2.0): đưa 1 tuần lịch sử của mỗi khu, lấy P10/P50/P90 cho 24 giờ tới,
  chạy cuốn chiếu từng giờ trong tháng 2/2023 với đúng quy tắc chỉ dùng dữ liệu đến lúc ra dự báo.

## Chạy thử

Cách nhanh, không cần tải dữ liệu (app tự dùng bộ demo trong `demo/`, là kết quả backtest đã làm gọn):

```powershell
cd ev-charge
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Chạy lại toàn bộ từ dữ liệu gốc:

```powershell
python -m src.download                      # tải 9 file UrbanEV (~50 MB, giấy phép CC0)
python -m src.run_backtest                  # khoảng 15 phút, ghi reports/results.md
python -m streamlit run app/streamlit_app.py
```

Tuỳ chọn, so với Chronos-2 (tải thêm ~460 MB trọng số, chạy CPU gần 1 giờ cho một tháng):

```powershell
pip install -r requirements-chronos.txt
python -m src.run_chronos --month 2023-02
python -m src.run_backtest --reuse          # dùng lại dự báo LightGBM đã lưu, thêm bảng so sánh vào report
```

Chỉ muốn thử code mà không tải dữ liệu: `python -m src.run_backtest --synthetic` (dữ liệu giả, số liệu không có ý nghĩa).

Giao diện có 3 tab:
- **Ngày mai khu nào căng?** chọn một ngày, xem khu được cảnh báo, khu nào thật sự căng, bản đồ.
- **Xem một khu:** thực tế, dự báo P50 và khoảng 80% trong một tuần.
- **Đặt thêm trụ:** kéo số trụ mới, so các cách đặt (chia đều, theo lịch sử chưa lọc / đã lọc trạm hỏng).

## Cấu trúc

| File | Làm gì |
| --- | --- |
| `src/data.py` | Đọc UrbanEV, cộng số trụ theo khu, kiểm tra các bảng khớp nhau, duỗi bảng rộng thành bảng dài |
| `src/quality.py` | Tìm dữ liệu đáng ngờ: đầy 100% liên tục >= 24 giờ (trạm hỏng), không đổi >= 24 giờ (điền bù) |
| `src/features.py` | Đặc trưng trễ, trung bình cùng giờ 7 ngày, khu lân cận, toàn thành phố, giá, lịch, ngày lễ |
| `src/model.py` | 3 baseline không cần học, LightGBM phân vị, độ quan trọng đặc trưng |
| `src/conformal.py` | Hiệu chỉnh khoảng dự báo (CQR), margin chung hoặc theo giờ |
| `src/backtest.py` | Chia fold theo tháng, train → hiệu chỉnh → dự báo tháng test |
| `src/alerts.py` | So các quy tắc cảnh báo khu sắp căng (precision, recall) |
| `src/placement.py` | Chọn chỗ đặt N trụ mới (tham lam), so với các cách khác |
| `src/foundation.py`, `src/run_chronos.py` | Dự báo cuốn chiếu bằng Chronos-2 |
| `src/run_backtest.py` | Chạy toàn bộ, ghi `reports/results.md` và biểu đồ |
| `src/synthetic.py` | Dữ liệu giả cùng định dạng, cho test và CI |
| `src/demo.py`, `demo/` | Bộ demo 3,5 MB cho app (chỉ giữ cột cần, làm tròn 0,001); tạo lại bằng `python -m src.demo` |
| `app/streamlit_app.py` | Giao diện 3 tab; chưa có `data/processed/` thì dùng bộ demo |
| `tests/` | 57 test: leakage, conformal, quyết định tính tay được, Chronos với model giả, bộ demo, AppTest |
| `study_vi/DOC_TRUOC.md` | Khái niệm cần nắm, bẫy thường gặp, câu hỏi phỏng vấn |

## An toàn và dữ liệu

- Dữ liệu UrbanEV ở mức khu (gộp nhiều trạm), không có thông tin cá nhân người lái xe.
- Giấy phép dữ liệu CC0 (dùng tự do). Thư mục `data/` không đưa lên GitHub cho nhẹ; tải lại bằng `src.download`.
  Riêng bộ demo 3,5 MB trong `demo/` được đưa lên (CC0 cho phép chia sẻ lại).
- Model Chronos-2 giấy phép Apache-2.0, tải từ Hugging Face khi cần.

## Giới hạn

- **Không phải dữ liệu Việt Nam.** Thâm Quyến 2022–2023, chỉ 6 tháng (chưa thấy mùa hè, chưa thấy xu hướng năm).
- "Bận" trong dữ liệu gồm cả trụ hỏng; quy tắc "đầy 24 giờ liền = trạm hỏng" là suy đoán hợp lý, chưa được
  nhóm tác giả xác nhận.
- **Nhu cầu bị cắt ngọn:** khi khu đầy, khách đi chỗ khác và dữ liệu không ghi lại. Bài toán đặt trụ giả định
  nhu cầu không đổi khi thêm trụ. Vì nhu cầu thật ở khu hay đầy có thể cao hơn số liệu, con số "giờ căng giảm
  được" là lạc quan (thêm trụ có thể vẫn chưa hết căng), trong khi số khách được phục vụ thêm thì có thể còn
  nhiều hơn. Vì vậy thước đo chính là "trụ đặt đúng chỗ", không cần giả định này.
- Model không được train lại trong tháng test (thử train lại mỗi tuần cho tháng 2: chỉ tốt hơn rất ít).
- Chronos-2 chỉ chạy cho 1 tháng (2/2023) vì chậm trên CPU; dùng 1 tuần lịch sử, không dùng giá điện.
- Quy tắc "đứng yên >= 24 giờ = dữ liệu điền bù" là suy đoán từ dữ liệu và ghi chú của nhóm tác giả, chưa đối chiếu
  được với nhật ký mất dữ liệu thật. Model vẫn train trên cả các giờ này, chỉ bỏ khi chấm điểm (đã thử bỏ cả
  khi train: sai số gần như không đổi, 2,885 so với 2,883 trụ; dữ liệu điền bù làm sai việc chấm, không làm hỏng model).
- Ngày 1–2/11/2022 cả thành phố tụt mạnh không rõ lý do; để nguyên, không sửa.

## Bước tiếp theo

1. Thử Chronos-3 (Amazon ra ngày 6/12/2026, nhẹ hơn) để chạy hết 3 tháng, kiểm tra lại việc lấy trung bình
   hai model trên các tháng khác; thử Chronos có giá điện làm biến phụ (covariate).
2. Viết bài toán đặt trụ thành quy hoạch nguyên (integer programming) có ràng buộc diện tích, khoảng cách.
3. Áp dụng cho Việt Nam: cần dữ liệu trạng thái trụ theo giờ; trạm dừng nghỉ cao tốc dịp Tết là trường hợp
   giống "ngày lễ" trong dữ liệu này.

## Tóm tắt tiếng Anh

Day-ahead forecasting of EV charging-pile occupancy for 275 zones (17,532 piles) in Shenzhen, using the open
UrbanEV dataset (not Vietnamese data). A single global LightGBM quantile model (P10/P50/P90) with leakage-safe
features, conformal calibration and a monthly rolling backtest (Dec 2022 – Feb 2023). Two data issues come first:
7.2% of zone-hours are "frozen" (unchanged for 24+ hours, likely forward-filled gaps; 17% in Feb 2023), which makes
the naive baseline look better than it is, and 56% of "100% full" hours are stations stuck at full for days
(likely broken). On normal-data hours the model beats "same as yesterday" by 12.1% MAE (2.88 vs 3.28 piles) in all
three months; 80% intervals cover 79.5% before and 80.0% after conformal calibration. For "which zones will be
congested tomorrow?", the hourly regression model does not beat simple rules (PR-AUC 0.52 vs 0.63); a day-level
classifier does (0.70, best in every month). Ignoring broken stations wastes 16 of 30 new piles when piles are
scarce. Amazon's Chronos-2, zero-shot, is close to LightGBM at 24 hours (MAE 3.06 vs 2.98, Feb 2023), better at
1 hour (1.25 vs 1.38), and a simple average of both is best. Python, 57 tests, Streamlit app that runs
right after cloning on a 3.5 MB demo subset.
Live demo: https://ev-charge-forecast.streamlit.app

## Nguồn

- Dữ liệu: Li et al. (2025), *UrbanEV: An Open Benchmark Dataset for Urban Electric Vehicle Charging Demand
  Prediction*, Scientific Data 12, 523. [GitHub](https://github.com/IntelligentSystemsLab/UrbanEV) (CC0).
- Chronos-2 trên dữ liệu giao thông: Yanes-Pulido & Rodrigues (2026), [arXiv 2602.24238](https://arxiv.org/abs/2602.24238).
- Conformal: Romano et al. (2019), *Conformalized Quantile Regression*; Angelopoulos & Bates,
  [A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511).

## Giấy phép

Code dùng giấy phép [MIT](LICENSE). Dữ liệu và model bên thứ ba giữ giấy phép riêng của nguồn gốc.
