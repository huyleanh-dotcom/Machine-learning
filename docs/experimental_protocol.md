# Giao thức thực nghiệm
- Chia phân tầng 70/15/15, seed 42; danh sách mẫu ở data/processed/split_manifest.csv.
- GridSearchCV, Stratified 5-fold (shuffle, seed 42), chỉ trên train, metric F1 lớp ác tính.
- Chọn SVM: F1 validation -> F1 CV -> ít vector hỗ trợ. Không refit trên train+validation.
- Test chỉ dùng trong scripts/evaluate.py. Phân tích 30 seed là bổ sung, không dùng để chọn mô hình.
- Quyết định về đặc trưng: giữ đủ 30, không chọn lọc.
