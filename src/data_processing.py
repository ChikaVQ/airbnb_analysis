# src/data_processing.py

import csv
from typing import List, Tuple, Dict, Sequence, Optional

import numpy as np

# 1. LOAD DỮ LIỆU




def load_airbnb_data(csv_path: str, delimiter: str = ",") -> Tuple[List[str], np.ndarray]:
    """
    Đọc file CSV Airbnb vào NumPy (KHÔNG dùng pandas).
    Trả về:
        - header: list tên cột
        - data: mảng 2D dtype=object (mỗi ô là 1 giá trị hoặc np.nan nếu missing)
    """
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=delimiter)

        # Dòng đầu tiên là header
        header = next(reader)

        rows = []
        missing_tokens = {"", "NA", "NaN", "null", "NULL"}

        for row in reader:
            # Chuẩn hóa giá trị missing -> np.nan
            cleaned_row = [
                np.nan if (val in missing_tokens) else val
                for val in row
            ]
            rows.append(cleaned_row)

    # Chuyển sang numpy array 2D
    data = np.array(rows, dtype=object)

    # Đảm bảo là 2D (phòng trường hợp file chỉ có 1 dòng data)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    return header, data


# 2. TIỆN ÍCH LẤY CỘT

def get_column_index(header: Sequence[str], col_name: str) -> int:
    """
    Lấy index của một cột theo tên.
    Nếu không tìm thấy -> raise ValueError.
    """
    try:
        return list(header).index(col_name)
    except ValueError:
        raise ValueError(f"Column '{col_name}' not found in header.")


def get_column(data: np.ndarray, col_idx: int) -> np.ndarray:
    """
    Lấy 1 cột từ data (mảng 2D) -> mảng 1D.
    """
    return data[:, col_idx]


# 3. HỖ TRỢ CHUYỂN SANG SỐ


def to_numeric_array(col: np.ndarray) -> np.ndarray:
    """
    Chuyển 1 cột bất kỳ sang mảng float, dùng np.nan cho giá trị missing/không convert được.
    Input:
        col: mảng 1D (dtype=object hoặc string)
    Output:
        arr: mảng 1D float, cùng số phần tử, với np.nan cho missing.
    """
    n = col.shape[0]
    out = np.empty(n, dtype=float)

    for i, x in enumerate(col):
        # Missing kiểu np.nan / None
        if x is None or (isinstance(x, float) and np.isnan(x)):
            out[i] = np.nan
            continue

        # Nếu là bytes -> decode
        if isinstance(x, bytes):
            x = x.decode("utf-8", errors="ignore")

        s = str(x).strip()

        # Missing kiểu chuỗi rỗng / NA / NaN / null
        if s == "" or s.lower() in ("na", "nan", "null"):
            out[i] = np.nan
            continue

        try:
            out[i] = float(s)
        except ValueError:
            out[i] = np.nan

    return out


# 4. MISSING VALUES SUMMARY

def missing_summary_by_column(header: Sequence[str], data: np.ndarray) -> List[Dict]:
    """
    Thống kê số lượng và tỉ lệ missing cho từng cột.
    Missing gồm:
        - np.nan
        - chuỗi rỗng
        - 'NA', 'NaN', 'null' (không phân biệt hoa thường)
    Trả về list các dict: { 'column', 'n_missing', 'pct_missing' }
    """
    n_rows, n_cols = data.shape
    results = []

    for j, col_name in enumerate(header):
        col = data[:, j]

        missing_count = 0
        for v in col:
            if v is None:
                missing_count += 1
                continue
            if isinstance(v, float) and np.isnan(v):
                missing_count += 1
                continue
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="ignore")
            s = str(v).strip()
            if s == "" or s.lower() in ("na", "nan", "null"):
                missing_count += 1

        pct = missing_count * 100.0 / n_rows if n_rows > 0 else 0.0
        results.append(
            {
                "column": col_name,
                "n_missing": missing_count,
                "pct_missing": pct,
            }
        )

    return results


# 5. THỐNG KÊ MÔ TẢ NUMERIC


def describe_numeric_column(col_numeric: np.ndarray) -> Dict:
    """
    Nhận 1 mảng float 1D (có thể chứa np.nan),
    bỏ np.nan rồi tính:
        - count, min, max, mean, median, std, q25, q50, q75
    """
    valid = col_numeric[~np.isnan(col_numeric)]
    if valid.size == 0:
        # Không có dữ liệu hợp lệ
        return {
            "count": 0,
            "min": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "q25": np.nan,
            "q50": np.nan,
            "q75": np.nan,
        }

    return {
        "count": valid.size,
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "std": float(np.std(valid)),
        "q25": float(np.percentile(valid, 25)),
        "q50": float(np.percentile(valid, 50)),
        "q75": float(np.percentile(valid, 75)),
    }


def describe_numeric_columns(
    header: Sequence[str],
    data: np.ndarray,
    numeric_col_names: Sequence[str],
) -> Dict[str, Dict]:
    """
    Thống kê mô tả cho nhiều cột numeric.
    Input:
        header, data: như load_airbnb_data
        numeric_col_names: list tên cột numeric
    Output:
        dict:
            key: tên cột
            value: dict thống kê (như describe_numeric_column)
    """
    results: Dict[str, Dict] = {}

    for name in numeric_col_names:
        idx = get_column_index(header, name)
        col_raw = get_column(data, idx)
        col_num = to_numeric_array(col_raw)
        stats = describe_numeric_column(col_num)
        results[name] = stats

    return results


def get_numeric_columns(
    header: Sequence[str],
    data: np.ndarray,
    columns: Sequence[str],
) -> Dict[str, np.ndarray]:
    """
    Trả về dict {tên_cột: np.ndarray float64} cho các cột numeric đã cho.

    Hàm sử dụng get_column_index + get_column + to_numeric_array để
    chuyển từng cột về dạng float64, dùng np.nan cho giá trị không hợp lệ.
    """
    out: Dict[str, np.ndarray] = {}
    for col in columns:
        idx = get_column_index(header, col)
        raw = get_column(data, idx)
        out[col] = to_numeric_array(raw)
    return out



# 6. VALUE COUNTS CHO CATEGORICAL



def value_counts(col: np.ndarray, dropna: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Đếm tần suất xuất hiện của từng giá trị trong 1 cột (categorical).
    Trả về:
        - unique_values: mảng các giá trị duy nhất
        - counts: mảng số lần xuất hiện tương ứng
    Nếu dropna=True thì bỏ các giá trị missing (np.nan, rỗng, 'NA', 'NaN', 'null').
    """
    values = []

    for v in col:
        if v is None:
            if dropna:
                continue
            values.append(v)
            continue

        if isinstance(v, float) and np.isnan(v):
            if dropna:
                continue
            values.append(v)
            continue

        if isinstance(v, bytes):
            v = v.decode("utf-8", errors="ignore")

        s = str(v).strip()
        if dropna and (s == "" or s.lower() in ("na", "nan", "null")):
            continue

        # Lưu lại dạng string để dễ plot label
        values.append(s)

    if len(values) == 0:
        return np.array([]), np.array([])

    values_arr = np.array(values, dtype=object)
    unique_vals, counts = np.unique(values_arr, return_counts=True)
    return unique_vals, counts


# 7. CORRELATION MATRIX



def compute_correlation_matrix(
    header: Sequence[str],
    data: np.ndarray,
    numeric_col_names: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """
    Tính ma trận tương quan giữa nhiều cột numeric.
    Bước:
        - Lấy từng cột -> to_numeric_array (float + np.nan)
        - Ghép lại thành X (n_samples, n_features)
        - Loại bỏ các hàng chứa bất kỳ np.nan
        - Dùng np.corrcoef(rowvar=False) để tính ma trận (features x features)
    Trả về:
        - corr: ma trận tương quan (f x f)
        - col_names_clean: list tên cột (chính là numeric_col_names đưa vào)
    """
    cols_num = []
    for name in numeric_col_names:
        idx = get_column_index(header, name)
        col_raw = get_column(data, idx)
        col_num = to_numeric_array(col_raw)
        cols_num.append(col_num)

    if not cols_num:
        return np.empty((0, 0)), []

    # X shape: (n_samples, n_features)
    X = np.column_stack(cols_num)

    # Loại bỏ các hàng có NaN trong bất kỳ cột nào
    mask_valid_rows = ~np.isnan(X).any(axis=1)
    X_clean = X[mask_valid_rows]

    if X_clean.shape[0] < 2:
        # Không đủ dữ liệu để tính tương quan
        f = len(numeric_col_names)
        return np.full((f, f), np.nan), list(numeric_col_names)

    corr = np.corrcoef(X_clean, rowvar=False)
    return corr, list(numeric_col_names)


def top_k_median_by_category(
    values: np.ndarray,
    categories: Sequence[str],
    k: int = 10,
) -> List[Tuple[str, float]]:
    """
    Tính median của `values` theo từng category và trả về top-k category
    có median cao nhất.

    Kết quả: list [(category, median_value), ...] sắp xếp giảm dần theo median.
    """
    values = np.asarray(values, dtype=float)
    categories = np.asarray(categories)

    # Bỏ NaN trong values
    mask = ~np.isnan(values)
    values = values[mask]
    categories = categories[mask]

    unique_cats = np.unique(categories)
    medians: List[Tuple[str, float]] = []

    for cat in unique_cats:
        cat_vals = values[categories == cat]
        if len(cat_vals) > 0:
            medians.append((str(cat), float(np.median(cat_vals))))

    medians_sorted = sorted(medians, key=lambda x: x[1], reverse=True)
    return medians_sorted[:k]




# 8. PREPROCESSING HELPERS



def drop_columns(
    header: Sequence[str],
    data: np.ndarray,
    columns_to_drop: Sequence[str],
) -> Tuple[List[str], np.ndarray]:
    """
    Loại bỏ một danh sách cột khỏi header và data.

    Trả về:
        new_header, new_data
    """
    cols_set = set(columns_to_drop)
    keep_indices: List[int] = [
        i for i, name in enumerate(header) if name not in cols_set
    ]

    new_header = [header[i] for i in keep_indices]
    new_data = data[:, keep_indices].copy()
    return new_header, new_data


def fill_missing_with_value(
    header: Sequence[str],
    data: np.ndarray,
    column_name: str,
    fill_value,
) -> np.ndarray:
    """
    Điền giá trị missing cho một cột bằng một giá trị cố định.

    Missing được hiểu là:
        - None
        - np.nan
        - chuỗi rỗng ''
        - 'NA', 'NaN', 'null' (không phân biệt hoa thường)
    """
    new_data = data.copy()
    idx = get_column_index(header, column_name)
    col = new_data[:, idx]

    for i, v in enumerate(col):
        is_missing = False

        if v is None:
            is_missing = True
        elif isinstance(v, float) and np.isnan(v):
            is_missing = True
        else:
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="ignore")
            s = str(v).strip()
            if s == "" or s.lower() in ("na", "nan", "null"):
                is_missing = True

        if is_missing:
            col[i] = fill_value

    new_data[:, idx] = col
    return new_data


def clip_numeric_column(
    header: Sequence[str],
    data: np.ndarray,
    column_name: str,
    lower: Optional[float] = None,
    upper: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Áp dụng clipping cho một cột numeric:
        value <- min(max(value, lower), upper)

    - Nếu lower is None: không cắt bên dưới.
    - Nếu upper is None: không cắt bên trên.

    Trả về:
        (new_data, clipped_values)
    trong đó:
        - new_data: bản sao của data sau khi clip.
        - clipped_values: mảng float của cột sau khi clip (dạng numeric).
    """
    new_data = data.copy()
    idx = get_column_index(header, column_name)
    raw = get_column(new_data, idx)
    arr = to_numeric_array(raw)  # float + np.nan

    if lower is not None:
        arr = np.where(np.isnan(arr), arr, np.maximum(arr, lower))
    if upper is not None:
        arr = np.where(np.isnan(arr), arr, np.minimum(arr, upper))

    # Ghi ngược vào data (giữ dạng float)
    new_data[:, idx] = arr
    return new_data, arr


def one_hot_encode_from_column(
    header: Sequence[str],
    data: np.ndarray,
    col_name: str,
    prefix: str = "",
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """
    One-hot encode một cột categorical trong data (theo tên cột).

    Input:
        header  : list tên cột
        data    : mảng 2D (n_samples, n_features)
        col_name: tên cột cần encode
        prefix  : tiền tố cho tên feature (vd: 'ng_', 'room_')

    Output:
        onehot        : mảng (n_samples, n_unique)
        feature_names : list tên các cột one-hot
        unique_vals   : mảng giá trị category theo đúng thứ tự cột
    """
    idx = get_column_index(header, col_name)
    col_raw = get_column(data, idx)
    col_str = np.array([str(x).strip() for x in col_raw])

    unique_vals = np.unique(col_str)
    n_samples = col_str.shape[0]
    n_classes = unique_vals.shape[0]

    onehot = np.zeros((n_samples, n_classes), dtype=float)

    for j, cat in enumerate(unique_vals):
        mask = (col_str == cat)
        onehot[mask, j] = 1.0

    feature_names = [f"{prefix}{cat}" for cat in unique_vals]
    return onehot, feature_names, unique_vals


def zscore_scale_dict(
    numeric_data: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Tuple[float, float]]]:
    """
    Nhận vào dict {tên_cột: mảng float} và chuẩn hoá từng cột theo Z-score:

        z = (x - mean) / std

    Trả về:
        - scaled_numeric: dict {tên_cột: mảng đã scale}
        - scaler_params : dict {tên_cột: (mean, std)} để lưu lại nếu cần
    """
    scaled_numeric: dict[str, np.ndarray] = {}
    scaler_params: dict[str, Tuple[float, float]] = {}

    for col_name, arr in numeric_data.items():
        # Tính mean/std bỏ qua NaN (nếu có)
        mean = np.nanmean(arr)
        std = np.nanstd(arr)

        if std == 0:
            scaled = np.zeros_like(arr, dtype=float)
        else:
            scaled = (arr - mean) / std

        scaled_numeric[col_name] = scaled
        scaler_params[col_name] = (float(mean), float(std))

    return scaled_numeric, scaler_params
