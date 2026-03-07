# Hướng dẫn cài đặt thư viện cho dự án Data Mining

Tệp này hướng dẫn các lệnh cài đặt cần thiết để chạy các đoạn mã Python trong thư mục này.

## 📋 Danh sách thư viện theo tập tin

Dưới đây là các thư viện cần thiết cho từng tập tin cụ thể:

### 1. `apriori_demo.py`
- `pandas`: Xử lý dữ liệu bảng.
- `mlxtend`: Thư viện chính cho thuật toán Apriori và tạo luật kết hợp.
- `matplotlib`: Vẽ biểu đồ phân tích tập phổ biến và luật kết hợp.

### 2. `compare_apriori_fpgrowth_demo.py`
- `pandas`: Xử lý dữ liệu bảng.
- `mlxtend`: Cung cấp thuật toán FP-Growth và xử lý luật kết hợp.
- `matplotlib`: Vẽ biểu đồ so sánh kết quả.

### 3. `fp_growth.py`
- `pandas`: Xử lý dữ liệu bảng.
- `mlxtend`: Thuật toán FP-Growth và mã hóa giao dịch.

---

## 🚀 Lệnh cài đặt tổng hợp

Để đảm bảo có thể chạy được **tất cả 3 tập tin** trên, bạn chỉ cần chạy một lệnh duy nhất sau đây trong Terminal/Command Prompt:

```bash
pip install pandas mlxtend matplotlib
```

### Lưu ý:
- Nếu bạn đang sử dụng **Jupyter Notebook** hoặc **Google Colab**, hãy thêm dấu `!` phía trước lệnh:
  ```bash
  !pip install pandas mlxtend matplotlib
  ```
- Thư viện `mlxtend` là thư viện quan trọng nhất trong bài tập này để triển khai các thuật toán khai thác tập phổ biến.
