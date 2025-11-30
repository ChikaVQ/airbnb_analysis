# 🏠 Dự án Phân tích và Dự đoán Giá Airbnb NYC

## 📋 Mục lục

1. [Giới thiệu](#giới-thiệu)  
   - [Mô tả bài toán](#mô-tả-bài-toán)  
   - [Động lực và ứng dụng thực tế](#động-lực-và-ứng-dụng-thực-tế)  
   - [Mục tiêu cụ thể](#mục-tiêu-cụ-thể)
2. [Dataset](#dataset)  
   - [Nguồn dữ liệu](#nguồn-dữ-liệu)  
   - [Mô tả các features](#mô-tả-các-features)  
   - [Kích thước và đặc điểm dữ liệu](#kích-thước-và-đặc-điểm-dữ-liệu)
3. [Method](#method)  
   - [Quy trình xử lý dữ liệu](#quy-trình-xử-lý-dữ-liệu)  
   - [Thuật toán sử dụng](#thuật-toán-sử-dụng)  
   - [Implementation với NumPy](#implementation-với-numpy)
4. [Installation & Setup](#installation--setup)
5. [Usage](#usage)
6. [Results](#results)  
   - [Kết quả đạt được](#kết-quả-đạt-được)  
   - [Trực quan hóa](#trực-quan-hóa)  
   - [So sánh và phân tích](#so-sánh-và-phân-tích)
7. [Project Structure](#project-structure)
8. [Challenges & Solutions](#challenges--solutions)
9. [Future Improvements](#future-improvements)
10. [Contributors](#contributors)
11. [Contact](#contact)
12. [License](#license)

---

## Giới thiệu

### Mô tả bài toán

Dự án này tập trung vào việc **dự đoán giá thuê (price per night)** của các listing Airbnb tại thành phố New York dựa trên các đặc trưng như khu vực, loại phòng, số lượng review, mức độ sẵn có,… Đây là một bài toán **hồi quy (regression)** điển hình trong Machine Learning.

### Động lực và ứng dụng thực tế

**Động lực:**

- Airbnb là một trong những nền tảng cho thuê nhà/phòng lớn nhất thế giới.  
- Việc định giá hợp lý giúp **chủ nhà** tối ưu doanh thu và thu hút khách.  
- **Khách thuê** muốn biết mức giá có hợp lý so với thị trường hay không.  

**Ứng dụng thực tế:**

- 🏡 **Cho host**: gợi ý mức giá phù hợp dựa trên dữ liệu lịch sử.  
- 🧳 **Cho khách**: tham khảo xem giá của một listing có đắt/ rẻ hơn khu vực tương tự.  
- 📈 **Cho nền tảng**: hỗ trợ đề xuất giá (pricing recommendation).  
- 📊 **Phân tích thị trường**: hiểu xu hướng giá theo khu vực, loại phòng,…

### Mục tiêu cụ thể

1. **Khám phá dữ liệu (EDA)**:  
   - Phân phối các biến quan trọng  
   - Phát hiện missing values, outliers  
   - Phân tích theo khu vực, loại phòng,…  

2. **Tiền xử lý dữ liệu (Preprocessing)**:  
   - Xử lý missing values  
   - Xử lý outliers bằng clipping  
   - Chuẩn hóa (scaling) và mã hóa biến categorical  
   - Tạo một ma trận feature **X** và target **y** sạch cho modeling  

3. **Xây dựng mô hình (Modeling)**:  
   - Implement Linear Regression **thuần NumPy**, không dùng scikit-learn  
   - So sánh: Baseline vs Linear Regression (Normal Equation & Gradient Descent)  

4. **Đánh giá mô hình**:  
   - Dùng các metric: MAE, MSE, RMSE, R²  
   - Phân tích lỗi, xem feature nào ảnh hưởng mạnh đến giá  

5. **Luyện NumPy**:  
   - Thực hành thao tác ma trận, vectorization, đại số tuyến tính trong ML.

---

## Dataset

### Nguồn dữ liệu

**NYC Airbnb Open Data (2019)**

- **File:** `data/raw/AB_NYC_2019.csv`  
- **Nguồn:** [New York City Airbnb Open Data – Kaggle](https://www.kaggle.com/dgomonov/new-york-city-airbnb-open-data)  
- **Mô tả:** Dữ liệu công khai về các listing Airbnb tại NYC năm 2019.

### Mô tả các features

| Feature | Kiểu dữ liệu | Mô tả |
|--------|--------------|-------|
| `id` | int | ID duy nhất của listing |
| `name` | string | Tên/tiêu đề của listing |
| `host_id` | int | ID của host |
| `host_name` | string | Tên host |
| `neighbourhood_group` | categorical | Quận/khu vực lớn (Manhattan, Brooklyn, Queens, Bronx, Staten Island) |
| `neighbourhood` | categorical | Khu phố cụ thể trong từng quận |
| `latitude` | float | Vĩ độ |
| `longitude` | float | Kinh độ |
| `room_type` | categorical | Loại phòng (Entire home/apt, Private room, Shared room, Hotel room) |
| `price` | float | **Biến mục tiêu** – Giá thuê mỗi đêm (USD) |
| `minimum_nights` | int | Số đêm tối thiểu |
| `number_of_reviews` | int | Tổng số review |
| `last_review` | date | Ngày review gần nhất |
| `reviews_per_month` | float | Review trung bình mỗi tháng |
| `calculated_host_listings_count` | int | Số listing mà host sở hữu |
| `availability_365` | int | Số ngày trong năm còn trống |

### Kích thước và đặc điểm dữ liệu

- **Số lượng mẫu:** ~48,895 listings  
- **Số lượng features gốc:** 16 cột  

**Missing values (chủ yếu):**

- `name`: một lượng rất nhỏ missing  
- `host_name`: một lượng rất nhỏ missing  
- `last_review`: ~10,052 dòng (listing chưa có review)  
- `reviews_per_month`: ~10,052 dòng (tương ứng với listing không có review)  

**Outliers:**

- `price`: có giá trị lên tới 10,000 USD/đêm.  
- `minimum_nights`: có giá trị lên tới 1,250 đêm.  
- `calculated_host_listings_count`: có host sở hữu hàng trăm listing.  

**Đặc điểm phân phối:**

- Phân phối `price`, `number_of_reviews`, `minimum_nights`, `availability_365` đều **lệch phải** (right-skewed) và có **long tail**.  
- Listing tập trung nhiều ở **Manhattan** và **Brooklyn**.  
- `Entire home/apt` là loại phòng phổ biến nhất.

---

## Method

### Quy trình xử lý dữ liệu

Quy trình được tổ chức theo 3 notebook chính:

#### 1. Notebook 01 – Exploratory Data Analysis (EDA)

- Load CSV bằng **NumPy + csv.reader** (không dùng pandas).  
- Kiểm tra cấu trúc dữ liệu, print một vài dòng đầu.  
- Thống kê mô tả các biến numeric (`price`, `minimum_nights`, `number_of_reviews`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`).  
- Trực quan hóa:
  - Histogram, boxplot cho `price`, `number_of_reviews`, `availability_365`,…  
  - Boxplot giá theo `room_type` và `neighbourhood_group`.  
  - Bar chart số lượng listing theo khu vực.  
  - Correlation heatmap cho các biến numeric.  
- Đặt và trả lời các câu hỏi EDA (Q1..Q8):
  - Phân phối giá?  
  - Giá theo loại phòng, theo khu vực?  
  - Mối quan hệ giữa price và number_of_reviews?  
  - Top 10 neighbourhood có median price cao nhất?  
- Nhận xét về **outliers**, **phân phối lệch** và **vai trò của categorical features**.


#### 2. Notebook 02 – Preprocessing

**Bước 0 – Lọc dữ liệu không hợp lý**

- Loại bỏ các listing:
  - `price < 10` (giá quá thấp, dễ là noise / không thực tế).
  - `minimum_nights >= 365` (gần dạng cho thuê dài hạn, không phù hợp bài toán thuê ngắn hạn).

**Xử lý Missing Values:**

- `reviews_per_month`:  
  - Missing chủ yếu do listing **chưa từng có review**.  
  - **Chiến lược**: điền missing bằng `0.0`.  

- `last_review`:  
  - Dữ liệu dạng ngày (string), nhiều missing, không dùng trực tiếp để modeling.  
  - **Chiến lược**: **drop cột** `last_review`.  

- Các cột quan trọng khác (`neighbourhood_group`, `room_type`, `price`, `minimum_nights`, `number_of_reviews`, `availability_365`,…) không có missing → giữ nguyên.

**Xử lý Outliers (Clipping):**

Dựa trên EDA, chọn ngưỡng clipping:

- `price`: clip trong khoảng **[0, 1000]** USD.  
- `minimum_nights`: clip trong khoảng **[1, 30]**.  
- `number_of_reviews`: clip trong khoảng **[0, 200]**.  
- `calculated_host_listings_count`: clip trong **[1, 50]**.  
- `availability_365`: đã tự nhiên nằm trong [0, 365] → không cần clip thêm.

**Feature Engineering & Encoding:**

Trong project sử dụng các feature sau:

- One-hot encoding cho:
  - `neighbourhood_group` → các feature `ng_*` (5 quận lớn).
  - `room_type` → các feature `room_*` (4 loại phòng).

- Tạo feature nhị phân:
  - `has_reviews`:
    - 1 nếu `number_of_reviews > 0`
    - 0 nếu listing chưa có review.

> Các ý tưởng nâng cao như one-hot cho polynomial features, interaction features… hiện **chưa được triển khai trong code**, mà được đưa vào mục [Future Improvements](#future-improvements) để phát triển thêm.

**Numeric Features dùng cho mô hình:**

Các cột numeric được đưa vào ma trận X (sau preprocessing) là:

- `minimum_nights` (đã clipping & scale)  
- `number_of_reviews` (đã clipping & scale)  
- `reviews_per_month` (đã xử lý missing & scale)  
- `calculated_host_listings_count` (đã clipping & scale)  
- `availability_365` (scale)

**Scaling (Chuẩn hóa):**

- Dùng **Z-score standardization**:

$$z = \frac{x - \mu}{\sigma}$$

- Áp dụng cho các numeric features trên.  
- **Price** (biến mục tiêu) chỉ **clipping**, **KHÔNG scale** trong X.

**Kết quả cuối Notebook 02:**

- `X_airbnb.npy`: ma trận feature X kích thước `(n_samples, n_features)`.  
- `y_price.npy`: vector target `y` là `price` sau clipping trong [0, 1000].  
- `feature_names_airbnb.txt`: file text chứa danh sách feature theo đúng thứ tự cột trong X.

#### 3. Notebook 03 – Modeling

- Load `X`, `y`, `feature_names` từ `data/processed`.  
- Chia dữ liệu thành **Train/Test** (80% / 20%) bằng `train_test_split_np`.  
- Xây dựng các mô hình:
  - **Baseline**: dự đoán constant bằng mean(y_train).  
  - **Linear Regression – Normal Equation** (train trực tiếp trên `price`).  
  - **Linear Regression – Gradient Descent** (cũng train trực tiếp trên `price`).  
- Đánh giá mô hình bằng các metric: MAE, MSE, RMSE, R².  
- Phân tích:
  - So sánh với baseline.  
  - Xem top feature weights (Normal Equation).  
  - Trực quan hóa residual, true vs predicted, loss curve (GD).

---

### Thuật toán sử dụng

#### 1. Linear Regression – Normal Equation

Mô hình:

$$\hat{y} = X\mathbf{w}$$

- $X \in \mathbb{R}^{n \times (d+1)}$: ma trận feature (đã thêm cột bias = 1).  
- $\mathbf{w} \in \mathbb{R}^{d+1}$: vector trọng số.  

**Normal Equation (không regularization):**

$$\mathbf{w} = (X^T X)^{-1} X^T \mathbf{y}$$

**Có L2 Regularization (Ridge):**

$$\mathbf{w} = (X^T X + \lambda I)^{-1} X^T \mathbf{y}$$

(Trong project, mặc định dùng $\lambda = 0.0$, có tham số `l2_reg` nếu muốn mở rộng.)

#### 2. Linear Regression – Gradient Descent

**Loss (MSE):**

$$L(\mathbf{w}) = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$

**Gradient:**

$$\nabla L(\mathbf{w}) = \frac{2}{n} X^T (X\mathbf{w} - \mathbf{y})$$

**Cập nhật (update rule):**

$$\mathbf{w}_{t+1} = \mathbf{w}_t - \alpha \nabla L(\mathbf{w}_t)$$

Trong đó $\alpha$ là learning rate (ví dụ `1e-2`).

#### 3. Baseline Model

Dự đoán đơn giản:

$$\hat{y}_i = \bar{y}_{\text{train}} = \frac{1}{n_{\text{train}}} \sum y_i$$

Dùng để so sánh xem mô hình học máy có "thông minh" hơn việc đoán trung bình hay không.

---

### Implementation với NumPy

Một số thao tác NumPy tiêu biểu:

```python
# 1. Nhân ma trận
XtX = X.T @ X
Xty = X.T @ y

# 2. Giải hệ tuyến tính (thay vì dùng inverse)
w = np.linalg.solve(XtX, Xty)

# 3. Gradient MSE
grad = (2.0 / n_samples) * (X.T @ (X @ w - y))

# 4. Tính MSE vectorized
y_pred = X @ w
error = y_pred - y
mse = np.mean(error ** 2)

# 5. Broadcasting & indexing
X_normalized = (X - mean) / std
mask = ~np.isnan(values)
```

**Các hàm chính được cài trong `src/`:**

- **`data_processing.py`**: Load CSV, convert types, handle missing, clip outliers, normalize, one-hot encoding  
- **`models.py`**: Linear regression (normal eq + GD), train/test split, add bias column  
- **`visualization.py`**: Histogram, boxplot, scatter, heatmap, loss curve, residual plots

Chi tiết xem ở phần [Project Structure](#project-structure).

---

## Installation & Setup

### Yêu cầu

- Python 3.8+  
- Jupyter Notebook / JupyterLab

### Các bước cài đặt

```bash
# 1. Clone repo (hoặc giải nén zip)
git clone https://github.com/ChikaVQ/airbnb_analysis.git
cd L02_Numpy_project_final 
# 2. Tạo môi trường ảo (venv, conda hoặc môi trường min_ds-env đã được hướng dẫn ở L01)

# venv (Linux/Mac)
python -m venv venv
source venv/bin/activate

# venv (Windows)
python -m venv venv
venv\Scripts\activate

# hoặc conda
conda create -n airbnb-numpy python=3.10
conda activate airbnb-numpy

# 3. Cài đặt dependencies
pip install -r requirements.txt
```

**`requirements.txt`:**

```
numpy
matplotlib
seaborn
jupyter
```

---

## Usage

### Chạy các Notebook

```bash
jupyter notebook
# hoặc
jupyter lab
```

Sau đó mở các notebook trong thư mục `notebooks/` và chạy theo thứ tự:

1. **`01_data_exploration.ipynb`** – EDA  
2. **`02_preprocessing.ipynb`** – Preprocessing và lưu X, y  
3. **`03_modeling.ipynb`** – Modeling & Evaluation

### Ví dụ dùng các hàm trong `src/`

**Load & xử lý dữ liệu:**

```python
from src.data_processing import load_airbnb_data, get_column_index, get_column

header, data = load_airbnb_data("data/raw/AB_NYC_2019.csv")
price_idx = get_column_index(header, "price")
price_raw = get_column(data, price_idx)
```

**Train Linear Regression (Normal Equation):**

```python
from src.models import (
    train_test_split_np,
    add_bias_column,
    linear_regression_normal_eq,
    linear_regression_predict,
)

X_train, X_test, y_train, y_test = train_test_split_np(X, y, test_size=0.2, random_state=42)

X_train_bias = add_bias_column(X_train)
X_test_bias = add_bias_column(X_test)

w = linear_regression_normal_eq(X_train_bias, y_train, l2_reg=0.0)
y_pred = linear_regression_predict(X_test_bias, w)
```

**Visualization:**

```python
from src.visualization import plot_histogram, plot_true_vs_pred

plot_histogram(y, title="Price distribution (clipped)", xlabel="Price", ylabel="Count")
plot_true_vs_pred(y_test, y_pred, title="True vs Predicted Price")
```

---

## Results

### Kết quả đạt được

**Hiệu suất trên Test set (approx):**

| Model                         | MAE    | RMSE   | R²     |
|------------------------------|--------|--------|--------|
| Baseline (Predict Mean)      | 83.3231 | 131.9198 | 0.00 |
| Linear Regression (Normal Eq.) | 62.2469| 111.8942| 0.2805|
| Linear Regression (Gradient Descent) | 62.1261 | 112.1060| 0.2778|


- Linear Regression cải thiện rõ rệt so với baseline (MAE/RMSE giảm đáng kể).
- Mô hình giải thích được khoảng **28%** phương sai của giá (R² ≈ 0.28) – chấp nhận được với dữ liệu nhiễu, nhưng còn nhiều dư địa để cải thiện bằng mô hình phức tạp hơn.
- R² không quá cao nhưng vẫn tốt hơn baseline, cho thấy mô hình đã bắt được một phần xu hướng giá.


**Feature Importance (mô tả định tính):**

Dựa trên magnitude của các weight (từ Normal Equation), ta thường thấy:

- Các feature one-hot cho `room_type` và `neighbourhood_group` có trọng số khá lớn:
  - `room_Entire home/apt` tăng giá so với các loại phòng khác.  
  - `ng_Manhattan` thường có weight dương lớn (nyc khu đắt).  
- Một số numeric feature cũng quan trọng:
  - `availability_365` (mức độ rảnh/ kín)  
  - `minimum_nights` (yêu cầu ở lâu ảnh hưởng tới strategy giá)  
  - `number_of_reviews` / `has_reviews`

### Trực quan hóa

1. **Price distribution sau clipping:**
   - Vẫn lệch phải nhẹ, phần lớn listing có giá trong khoảng 50–200 USD.

2. **True vs Predicted plot:**
   - Các điểm nằm quanh đường y = x, nhưng bị “kéo về trung bình”:
      - Giá rất thấp: thường bị dự đoán cao hơn.
      - Giá rất cao: thường bị dự đoán thấp hơn.
3. **Residual histogram:**
   - Trung bình residual gần 0.  
   - Có tail về phía dương (mô hình hay dự đoán thấp cho listing đắt).

4. **Loss curve (Gradient Descent):**
   - Loss giảm nhanh và ổn định theo số epoch với lr=1e-2, hội tụ sau vài trăm epoch.
### So sánh & Phân tích

- **Normal Equation và Gradient Descent** cho kết quả gần như giống nhau, chứng tỏ GD đã hội tụ tốt.  
- **Baseline** chỉ đoán trung bình nên R² ≈ 0.  
- **Linear Regression** vẫn hạn chế với những listing giá cực cao → có thể cần mô hình phi tuyến mạnh hơn.

---

## Project Structure

```
L02_Numpy_project_final/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── AB_NYC_2019.csv
│   └── processed/
│       ├── X_airbnb.npy               # Ma trận features (n_samples, n_features)
│       ├── y_price.npy                # Vector target (price đã clipping)
│       ├── feature_names_airbnb.txt   # Tên các feature (theo cột X)
│       └── w_linear_normal_eq.npy     # Trọng số Linear Regression (Normal Eq)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # EDA
│   ├── 02_preprocessing.ipynb         # Preprocessing & save processed data
│   └── 03_modeling.ipynb              # Modeling & evaluation
│
└── src/
    ├── __init__.py
    ├── data_processing.py
    ├── models.py
    └── visualization.py
```

### Chi tiết file `src/`

#### **`src/data_processing.py`**

Các nhóm hàm chính:

1. **Load & truy cập cột**
   - `load_airbnb_data(csv_path, delimiter=",")` – đọc file CSV Airbnb vào `header` + `data` (2D `ndarray` dtype=object, đã xử lý missing).
   - `get_column_index(header, col_name)` – tìm vị trí cột theo tên.
   - `get_column(data, col_idx)` – lấy 1 cột bất kỳ từ `data`.

2. **Chuyển đổi & thống kê numeric**
   - `to_numeric_array(col)` – chuyển 1 cột (string/object) sang `float`, dùng `np.nan` cho giá trị không hợp lệ.
   - `missing_summary_by_column(header, data)` – thống kê số lượng & tỉ lệ missing cho từng cột.
   - `describe_numeric_column(col_numeric)` – thống kê mô tả (min, max, mean, std, quantiles, …) cho 1 cột số.
   - `describe_numeric_columns(header, data, numeric_col_names)` – thống kê mô tả cho nhiều cột numeric cùng lúc.
   - `get_numeric_columns(header, data, columns)` – trả về dict `{tên_cột: mảng_float}` cho danh sách cột numeric.

3. **Value counts & correlation**
   - `value_counts(col, dropna=True)` – đếm tần suất từng giá trị trong 1 cột categorical.
   - `compute_correlation_matrix(header, data, numeric_col_names)` – tính ma trận tương quan Pearson giữa các cột numeric.

4. **Phân tích theo category**
   - `top_k_median_by_category(values, categories, k=10)` – tính median theo từng category và trả về top-k category có median cao nhất (ví dụ: top-10 neighbourhood đắt nhất).

5. **Tiền xử lý (preprocessing helpers)**
   - `drop_columns(header, data, columns_to_drop)` – loại 1 danh sách cột khỏi dataset → trả về `new_header`, `new_data`.
   - `fill_missing_with_value(header, data, column_name, fill_value)` – điền giá trị missing cho 1 cột bằng 1 giá trị cố định (0, "Unknown", …).
   - `clip_numeric_column(header, data, column_name, lower=None, upper=None)` – clipping outliers cho 1 cột numeric, trả về `(new_data, clipped_values)`.
   - `one_hot_encode_from_column(header, data, col_name, prefix="")` – one-hot encode 1 cột categorical → trả về `(onehot, feature_names, unique_vals)`.
   - `zscore_scale_dict(numeric_data)` – nhận dict `{tên_cột: mảng_float}` và scale từng cột theo Z-score, trả về:
     - `scaled_numeric`: dict các cột đã scale  
     - `scaler_params`: dict `{tên_cột: (mean, std)}` để lưu lại nếu cần.


#### **`src/models.py`**

1. **Chia train / test**
   - `train_test_split_np(X, y, test_size=0.2, random_state=None)`  
     Chia dữ liệu thành `X_train, X_test, y_train, y_test` **thuần NumPy** (không dùng sklearn).

2. **Linear Regression**
   - `add_bias_column(X)` – thêm cột bias = 1 vào đầu ma trận X.
   - `linear_regression_normal_eq(X, y, l2_reg=0.0)` – huấn luyện Linear Regression bằng Normal Equation (hỗ trợ L2, không regularize bias).
   - `linear_regression_predict(X, w)` – dự đoán `y_pred = X @ w`.
   - `linear_regression_gd(X, y, lr=1e-3, n_epochs=1000, l2_reg=0.0)` – Gradient Descent full-batch, trả về `(w, loss_history)`.

3. **Baseline**
   - `mean_baseline_predict(y_train, n_samples)` – mô hình baseline luôn đoán `mean(y_train)`.

4. **Metrics đánh giá hồi quy**
   - `_check_y_shapes(y_true, y_pred)` – hàm internal kiểm tra shape, dùng chung.
   - `mean_absolute_error(y_true, y_pred)` – MAE.
   - `mean_squared_error(y_true, y_pred)` – MSE.
   - `root_mean_squared_error(y_true, y_pred)` – RMSE.
   - `r2_score(y_true, y_pred)` – hệ số xác định R².


#### **`src/visualization.py`**

1. **Plot cho EDA**
   - `plot_histogram(values, title="", xlabel="", ylabel="Count", bins=50, xlim=None)`  
     Vẽ histogram cho 1 biến số (bỏ NaN).
   - `plot_boxplot(values, title="", ylabel="")`  
     Vẽ boxplot đơn cho 1 biến số.
   - `plot_bar_categories(categories, counts, title="", xlabel="", ylabel="Count", rotate_xticks=True, bar_width=0.6)`  
     Vẽ bar chart: category vs count (ví dụ: số listing theo khu vực).
   - `plot_boxplot_by_category(values, categories, title="", xlabel="", ylabel="", figsize=(7,4))`  
     Boxplot 1 biến số **theo category** (giá theo room_type, theo neighbourhood_group).
   - `plot_scatter(x, y, title="", xlabel="", ylabel="", alpha=0.3)`  
     Scatter plot giữa 2 biến số (price vs number_of_reviews).
   - `plot_correlation_heatmap(corr, labels, title="")`  
     Vẽ heatmap cho ma trận tương quan.

2. **Plot cho Modeling (Notebook 03)**
   - `plot_loss_curve(loss_history, title="Training loss", xlabel="Epoch", ylabel="MSE")`  
     Vẽ đường loss theo epoch cho Gradient Descent.
   - `plot_true_vs_pred(y_true, y_pred, title="True vs Predicted", xlabel="True values", ylabel="Predicted values", alpha=0.3)`  
     Scatter giữa `y_true` và `y_pred`, kèm đường chéo `y = x`.
   - `plot_residuals_hist(residuals, title="Residuals distribution", xlabel="Residual (y_true - y_pred)", ylabel="Count", bins=50)`  
     Histogram phân phối residual.


## Challenges & Solutions

### 1. Load CSV & xử lý mixed types không dùng pandas

**Vấn đề:**  
- CSV có cả số, text, ngày,…

**Giải pháp:**
```python
import csv
# Dùng csv.reader để đọc file
# Convert missing values ("", "NA", "NaN", "null") → np.nan
# Tạo array 2D dtype=object để chứa mixed types
```

### 2. Xử lý missing và clipping bằng NumPy thuần

**Vấn đề:**  
- Không có hàm tiện như pandas `.fillna()` hoặc `.clip()`.

**Giải pháp:**
```python
# Viết hàm fill_missing_with_value và clip_numeric_column
# hoạt động trên np.ndarray dtype=object.
# Dùng mask boolean (np.isnan, comparisons) rồi apply value thay thế.
```

### 3. One-hot encoding không dùng sklearn

**Vấn đề:**  
- Cần one-hot cho `neighbourhood_group`, `room_type` bằng NumPy.

**Giải pháp:**
```python
# Dùng np.unique để lấy danh sách category.
# Tạo ma trận zeros (n_samples, n_categories),
# Với mỗi category, set 1 ở cột tương ứng.
# Đóng gói vào one_hot_encode_from_column.
```

### 4. Quản lý shape & broadcasting

**Vấn đề:**  
- Lẫn lộn giữa shape `(n,)` và `(n,1)` gây bug khi nhân ma trận.

**Giải pháp:**
```python
# Quy ước: X luôn (n_samples, n_features)
# y dùng dạng (n_samples,) trong metric & training.
# Khi cần cột bias: add_bias_column → (n_samples, n_features+1).

# Check shape trước khi tính toán
assert X.shape[0] == y.shape[0]
```

### 5. Tính normal equation ổn định

**Vấn đề:**  
- `np.linalg.inv(XtX)` không ổn định nếu matrix gần singular.  
- $X^TX$ có thể không invertible.

**Giải pháp:**
```python
# Dùng np.linalg.solve(XtX, Xty) thay vì inv.
w = np.linalg.solve(XtX, Xty)

# Thêm L2 regularization để đảm bảo invertibility
XtX = XtX + lambda * I
```

### 6. Vectorization để tăng tốc

**Vấn đề:**  
- Loop python rất chậm.  
- Cần vectorize operations với NumPy.

**Giải pháp:**
```python
# Thay vì loop
for i in range(n):
    error[i] = (y_pred[i] - y[i]) ** 2

# Dùng vectorized operations
error = (y_pred - y) ** 2  # Element-wise
mse = np.mean(error)
```

### 7. Memory Management với Large Arrays

**Vấn đề:**  
- Dữ liệu 48k × 19 features khá lớn.  
- Phải careful với copies vs views.

**Giải pháp:**
```python
# Dùng views khi có thể
X_view = X[:, 1:]  # View, không copy

# Explicit copy khi cần modify
X_copy = X.copy()

# In-place operations để tiết kiệm memory
arr += 1  # In-place
```

---

## Future Improvements

1. **Feature Engineering nâng cao:**
   - Thêm `latitude`/`longitude` vào feature set và tạo feature "khoảng cách đến trung tâm Manhattan".  
   - Thử one-hot chi tiết hơn cho neighbourhood (nb_*).

   - Thử các feature phi tuyến: polynomial features, interaction features giữa review, khu vực, loại phòng.

2. **Cross Validation:**
   - Implement K-fold Cross Validation.

3. **Error Analysis:**
   - Error analysis kỹ hơn cho các listing giá rất cao.

4. **Code Refactoring:**
   - Tách code thành dạng class (OOP): `AirbnbRegressor`.  
   - Xây dựng một CLI nhỏ (`python -m src.cli --predict ...`).

5. **Advanced Models:**
   - Implement Ridge/Lasso Regression bằng NumPy.

   - Thử KNN Regression hoặc tree-based models (nếu được phép dùng thư viện ngoài NumPy).

---

## Contributors

### Tác giả

- **Tên:** Triệu Tuấn Kiệt  
- **Vai trò:** Sinh viên, developer chính, thực hiện toàn bộ pipeline EDA → Preprocessing → Modeling với NumPy.

### Giảng viên / Hướng dẫn

- **Giảng viên:** Lê Nhật Nam
- **Môn học:** HOMEWORK 2 – Numpy for Data Science (CSC17104)

---

## Contact

- **Email:** 23120137@student.hcmus.edu.vn
---

## License
This project is created for the course *CSC17104 – Numpy for Data Science* at HCMUS.  
The source code is intended for educational and personal use only.  
Please do not reuse or submit this code for other coursework without permission.
