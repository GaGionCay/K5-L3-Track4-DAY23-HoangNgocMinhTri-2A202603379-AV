# Day 23 · Báo cáo · nhánh AV

- Họ tên: Hoang Ngoc Minh Tri
- MSSV: 2A202603379
- Nhánh chính: AV
- Dùng AI thế nào (nếu có): Dùng AI hỗ trợ viết code các TODO 1–7 trong `av_lab/solution.py`, chạy các thí nghiệm A–D, kiểm tra `pytest` và `verify.py`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `22 passed, 2 skipped in 0.52s`

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): `TODO 4` (`associate`) là phần dễ nhầm nhất vì nếu lọc `> max_cost` *sau* khi gọi `linear_sum_assignment` thì sẽ làm mất cặp hợp lệ (cần gán `INF_COST` cho các ô vượt ngưỡng *trước* khi giải). Khi dùng `np.linalg.solve` trong `TODO 2` (`kf_update`), cũng cần chú ý chuyển vị đúng `np.linalg.solve(S.T, H @ P.T).T` để giữ đúng chiều ma trận `K`.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): `Increasing Q relative to R makes the filter trust measurements more and adapt faster to turns while increasing sensitivity to measurement noise, whereas lowering Q yields smoother tracks at the cost of higher lag and potential ID switches during sharp maneuvers.`

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `σa 1 · σR×1` | 0.442 | 0.445 | 2.659 |
| chọn | `σa 4 · σR×3` | 0.600 | 0.625 | 0.514 |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 2 (số chiều phép đo): `0.514` (nhỏ hơn `2` đáng kể), tức bộ lọc đang **underconfident** (khai báo độ bất định `R` lớn hơn nhiễu thực tế).
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS vẫn thay đổi (ví dụ `σa 1 · σR×1` có `HOTA=0.442, NIS=2.700`, còn `σa 2 · σR×2` có `HOTA=0.566, NIS=1.093`). Khi cả `σa` và `σR` cùng tăng, ma trận hiệp phương sai `S = H P H^T + R` lớn lên, làm khoảng cách Mahalanobis nhỏ đi nên cổng `gate=9.21` rộng hơn và ít loại nhầm phép đo đúng khi xe máy lượn.
- Dự đoán đúng hay sai, ở điểm nào, và vì sao? Đúng ở xu hướng: tăng `σa` (Q) giúp bám kịp xe lượn và tăng HOTA (từ `0.442` lên `0.532` ở `σR×1`), đồng thời làm `RMSE_pos` tăng nhẹ (`0.228 → 0.278`) và `FP` tăng nhẹ (`16.000 → 18.250`). Tuy nhiên nhân thêm `σR` (`σR×3`) mới là yếu tố giảm mạnh `IDSW` (`48.750 → 6.000` trên tuning) nhờ mở rộng cổng Mahalanobis.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): `Widening the gating/association threshold too much lets nearby detections match the wrong track and increases ID switches during close passes, while making it too tight drops fast-moving tracks.`

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| `Euclid 2 m · greedy · 1 tầng` | 0.579 | 0.653 | 10.500 | 0.492 |
| `Mahalanobis · greedy · 1 tầng` | 0.578 | 0.664 | 10.750 | 0.499 |
| `Mahalanobis · Hungarian · 1 tầng` | 0.592 | 0.670 | 9.250 | 0.504 |
| `+ ByteTrack 2 tầng` | 0.625 | 0.720 | 4.750 | 0.536 |
| `Euclid 2 m · Hungarian · 2 tầng` | 0.614 | 0.698 | 5.500 | 0.533 |

- Bậc tăng HOTA nhiều nhất và cơ chế: `+ ByteTrack 2 tầng` (tăng HOTA eval normal từ `0.592` lên `0.625`, giảm `IDSW` từ `9.250` xuống `4.750`). Tầng 2 tận dụng các detection điểm thấp (`0.1 ≤ score < 0.5`) khi xe bị che khuất một phần hoặc ở xa, giữ track không bị đứt.
- Hungarian so với greedy: chênh nhau nhỏ (`0.592` vs `0.578` trên eval normal; `0.504` vs `0.499` trên eval dense), vì sau khi qua cổng Mahalanobis (`gate=9.21`), phần lớn mỗi hàng chỉ còn 1–2 ứng viên hợp lệ nên ít xảy ra xung đột dây chuyền.
- `dense` có đổi kết luận không: Không. Trên `dense`, `+ ByteTrack 2 tầng` vẫn đạt HOTA cao nhất (`0.536` eval, `0.545` tuning).

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): `Increasing allowed lost frames helps preserve track IDs across short occlusions, but setting it too high risks false re-associations when another object enters the region.`

- Cấu hình chọn, FP và IDSW so với mặc định (eval): Cấu hình chọn `n_init 1 · max_age 10` đạt `HOTA=0.642`, `FP=21.000`, `IDSW=6.500` trên eval (so với mặc định `n_init 3 · max_age 10` có `HOTA=0.625`, `FP=5.250`, `IDSW=4.750`).
- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): `n_init` nhỏ (`1`) giúp xác nhận track ngay lập tức, tăng recall và HOTA (`0.642` vs `0.625`), nhưng làm `FP` tăng mạnh (`21.000` vs `5.250` trên eval) do nhiễu/bóng ma dễ tạo track. `max_age` dài (`40`) giữ track quá lâu khi mất dấu, khiến `IDSW` và `FP` tăng vọt (`IDSW=31.750–42.750` trên tuning) vì track cũ ghép nhầm sang vật khác.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, cấu hình C, normal):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 943829 | 15 | 7 | 5 | 3 | 14 | 1 | 2 | 2 |
| 122103 | 9 | 8 | 0 | 1 | 9 | 0 | 0 | 0 |
| 585051 | 8 | 6 | 1 | 1 | 7 | 1 | 7 | 0 |
| 217258 | 15 | 8 | 1 | 6 | 13 | 2 | 1 | 4 |
| **Tổng** | **47** | **29** | **7** | **11** | **43** | **4** | **10** | **6** |

- Loại đổi ID nhiều nhất và giải thích: `swap_0gap` (`29/47` lần), tập trung chủ yếu ở `bike` (`43/47` lần). Khi hai xe máy chạy gần nhau hoặc lượn cắt nhau, cổng Mahalanobis rộng (`r_scale=3.0`) khiến hai track hoán đổi ID ngay ở khung kế tiếp.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem: Trong `results/diagnose_tuning_events.csv`, ở seed `943829`, giây `0.6s`, `actor 17` (`bike`, `pair_bike=True`) đổi từ `ID 3 → ID 9` (`gap_steps=1`), rồi giây `0.7s` đổi ngược lại `ID 9 → ID 3`.
- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): Cần thêm đặc trưng ngoại hình (appearance/Re-ID) hoặc kích thước/hướng chuyển động chi tiết hơn để phân biệt hai xe máy ở gần nhau thay vì chỉ dựa vào tâm 2D `(px, py)`.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`): `Tuning process/measurement noise balance, gating threshold, and two-stage ByteTrack thresholds in my.json will reduce 0-gap ID swaps between crossing bike trajectories while preserving short-occlusion recovery and keeping false positives controlled.`
- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`:
  - `thu-1`: giảm `gate=5.99`, tăng `new_thresh=0.7` → HOTA tuning normal giảm còn `0.596` (dense `0.511`), dù `IDSW` giảm (`7.250`) và `FP` giảm (`6.750`), do gate quá chặt làm rớt track thật.
  - `thu-2`: giữ `gate=9.21`, chỉnh `r_scale=2.5`, `new_thresh=0.65`, bật `output_coast=2` → HOTA tuning normal tăng mạnh lên `0.735` (dense `0.689`), `IDSW` giảm còn `7.500` (normal) và `18.250` (dense). Chọn `thu-2` để chạy `--final`.
- Thay đổi (nội dung tệp JSON `configs/my.json`):
```json
{
  "sigma_a": 4.0,
  "r_scale": 2.5,
  "n_init": 1,
  "max_age": 10,
  "gate": 9.21,
  "new_thresh": 0.65,
  "output_coast": 2
}
```

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.616 | 0.562 | 0.642 | 0.566 | 6.500 |
| của bạn (`thu-2`) | 0.735 | 0.689 | 0.758 | 0.689 | 1.750 |

- Kết luận và cơ chế (kể cả khi không cải thiện): `thu-2` cải thiện rõ rệt trên cả tuning và eval: `HOTA eval normal` tăng từ `0.642` lên `0.758` (`+0.116`), `IDSW eval normal` giảm từ `6.500` xuống `1.750`, và `HOTA eval dense` tăng từ `0.566` lên `0.689`. Việc bật `output_coast=2` giúp xuất tiếp vị trí dự đoán trong 1–2 khung mất phép đo ngắn, giảm đứt quãng, còn `r_scale=2.5` cân bằng lại độ rộng cổng tốt hơn `3.0`.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: Ở thí nghiệm C (eval), `n_init 1 · max_age 10` có `IDF1=0.739` và `HOTA=0.642` cao hơn `n_init 3 · max_age 10` (`IDF1=0.720`, `HOTA=0.625`), nhưng lại có `FP=21.000` và `IDSW=6.500` cao hơn (`5.250` và `4.750`). Nguyên nhân là `MOTA` phạt nặng `FP` và `IDSW` theo từng khung, trong khi `IDF1` và `HOTA` đánh giá cao việc giữ được track liên tục trên toàn quỹ đạo (recall + association).
