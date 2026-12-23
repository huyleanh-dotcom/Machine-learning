# Phân loại ung thư vú bằng Support Vector Machine

Bài tập lớn môn Học máy. GVHD: Nguyễn Đức Dũng. Sinh viên: Lê Anh Huy (2411184), lớp TN01.

## 1. Định hướng đề tài

Phân loại khối u vú là **ác tính** (+1) hay **lành tính** (-1) từ 30 đặc trưng số của nhân tế bào, dùng bộ dữ liệu Wisconsin Diagnostic Breast Cancer (569 mẫu: 212 ác tính, 357 lành tính).

Đề tài tập trung cho phần sau:

- SVM dựng ranh giới quyết định và cực đại lề như thế nào?
- Kernel Linear, Polynomial, RBF khác nhau ra sao trên cùng dữ liệu?
- Tham số C, γ và bậc đa thức ảnh hưởng gì đến khả năng tổng quát hóa?
- SVM so với các thuật toán cổ điển thì thế nào?

## 2. Nguyên tắc thực hiện

- **Ưu tiên lớp ác tính:** tối ưu F1 của lớp ác tính, báo cáo kèm Recall, Precision, ROC-AUC. Không đánh giá chỉ bằng Accuracy.
- **Không rò rỉ dữ liệu:** scaler và PCA chỉ fit trên dữ liệu huấn luyện; tập test không dùng để chọn mô hình.
- **So sánh công bằng:** mọi mô hình dùng chung cách chia 70/15/15 và seed 42.
- **Tái lập được:** cấu hình nằm trong `configs/`, kết quả sinh từ script.
- **Trung thực:** chỉ kết luận trong phạm vi số liệu cho phép.

## 3. Phạm vi

| Trong phạm vi | Ngoài phạm vi |
|---|---|
| Kiểm toán dữ liệu, EDA, tiền xử lý | Deep learning |
| SVM 3 kernel, GridSearchCV, 5-fold CV | Phân đoạn ảnh y khoa |
| PCA 2D và ranh giới quyết định | Triển khai tại bệnh viện |
| Baseline: Logistic Regression, KNN, Random Forest | Kiểm định lâm sàng |

## 4. Lộ trình

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| 0 | Yêu cầu, tài liệu, môi trường | Xong |
| 1 | Kiểm toán dữ liệu và EDA | Xong |
| 2 | Tiền xử lý, chia tập | Xong |
| 3 | Cơ sở toán học SVM | Xong |
| 4 | Thử kernel và tinh chỉnh tham số | Xong |
| 5 | PCA và so sánh baseline | Xong |
| 6 | Đánh giá, demo, báo cáo | Còn slide thuyết trình |

## 5. Kết quả chính (tập test, 86 mẫu)

| Mô hình | F1 (ác tính) | Recall |
|---|---|---|
| SVM Polynomial (được chọn) | 0,968 | 0,938 |
| SVM Linear | 0,933 | 0,875 |
| SVM RBF | 0,933 | 0,875 |
| Logistic Regression | 0,969 | 0,969 |
| Random Forest | 0,968 | 0,938 |
| KNN | 0,951 | 0,906 |

SVM **chưa vượt trội** so với Logistic Regression. Tập test nhỏ nên chênh lệch một vài mẫu chưa đủ để kết luận mô hình nào tốt hơn.

## 6. Cài đặt và chạy

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train_models.py
python scripts/run_experiments.py
python scripts/evaluate.py
python -m pytest -q
python -m src.demo.app scenarios
```

## 7. Cấu trúc thư mục

```
configs/    cấu hình YAML
data/       dữ liệu gốc và danh sách chia tập
notebooks/  phân tích theo từng bước
src/        mã nguồn chính và demo
scripts/    chạy toàn bộ pipeline
tests/      kiểm thử
artifacts/  mô hình, hình, kết quả
reports/    báo cáo
docs/       đặc tả và tài liệu
```

## 8. Hướng phát triển

- Dùng nested cross-validation để ước lượng khách quan hơn.
- Chỉnh `class_weight` hoặc ngưỡng quyết định trên validation để giảm bỏ sót ca ác tính.
- Hiệu chuẩn xác suất (Platt scaling).
- Chọn lọc đặc trưng để giảm các cặp tương quan cao.
- Kiểm định trên một bộ dữ liệu độc lập.

## Nguồn dữ liệu
 định dạng [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).
