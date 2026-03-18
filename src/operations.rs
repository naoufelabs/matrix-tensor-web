use ndarray::{Array2, ArrayD, Axis, IxDyn};

use crate::{MatrixInput, MatrixResponse, TensorInput, TensorResponse};

fn to_ndarray2(input: &MatrixInput) -> Result<Array2<f64>, String> {
    if input.data.len() != input.rows * input.cols {
        return Err(format!(
            "Data length {} does not match {}x{} = {}",
            input.data.len(),
            input.rows,
            input.cols,
            input.rows * input.cols
        ));
    }
    Array2::from_shape_vec((input.rows, input.cols), input.data.clone())
        .map_err(|e| format!("Failed to create matrix: {e}"))
}

fn from_ndarray2(arr: &Array2<f64>) -> (usize, usize, Vec<Vec<f64>>) {
    let rows = arr.nrows();
    let cols = arr.ncols();
    let data: Vec<Vec<f64>> = arr.rows().into_iter().map(|row| row.to_vec()).collect();
    (rows, cols, data)
}

fn matrix_ok(arr: &Array2<f64>) -> MatrixResponse {
    let (rows, cols, data) = from_ndarray2(arr);
    MatrixResponse {
        rows,
        cols,
        data,
        scalar_result: None,
        error: None,
    }
}

fn matrix_scalar(value: f64) -> MatrixResponse {
    MatrixResponse {
        rows: 0,
        cols: 0,
        data: vec![],
        scalar_result: Some(value),
        error: None,
    }
}

fn matrix_err(msg: String) -> MatrixResponse {
    MatrixResponse {
        rows: 0,
        cols: 0,
        data: vec![],
        scalar_result: None,
        error: Some(msg),
    }
}

fn determinant(a: &Array2<f64>) -> Result<f64, String> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err("Determinant requires a square matrix".to_string());
    }
    if n == 0 {
        return Ok(1.0);
    }

    let mut lu = a.clone();
    let mut sign = 1.0_f64;

    for col in 0..n {
        let mut max_row = col;
        let mut max_val = lu[[col, col]].abs();
        for row in (col + 1)..n {
            let val = lu[[row, col]].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }

        if max_val < 1e-12 {
            return Ok(0.0);
        }

        if max_row != col {
            for k in 0..n {
                let tmp = lu[[col, k]];
                lu[[col, k]] = lu[[max_row, k]];
                lu[[max_row, k]] = tmp;
            }
            sign = -sign;
        }

        for row in (col + 1)..n {
            let factor = lu[[row, col]] / lu[[col, col]];
            for k in (col + 1)..n {
                let val = lu[[col, k]];
                lu[[row, k]] -= factor * val;
            }
            lu[[row, col]] = 0.0;
        }
    }

    let mut det = sign;
    for i in 0..n {
        det *= lu[[i, i]];
    }
    Ok(det)
}

fn inverse(a: &Array2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err("Inverse requires a square matrix".to_string());
    }

    let det = determinant(a)?;
    if det.abs() < 1e-12 {
        return Err("Matrix is singular and cannot be inverted".to_string());
    }

    let mut augmented = Array2::zeros((n, 2 * n));
    for i in 0..n {
        for j in 0..n {
            augmented[[i, j]] = a[[i, j]];
        }
        augmented[[i, n + i]] = 1.0;
    }

    for col in 0..n {
        let mut max_row = col;
        let mut max_val = augmented[[col, col]].abs();
        for row in (col + 1)..n {
            let val = augmented[[row, col]].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }

        if max_row != col {
            for k in 0..(2 * n) {
                let tmp = augmented[[col, k]];
                augmented[[col, k]] = augmented[[max_row, k]];
                augmented[[max_row, k]] = tmp;
            }
        }

        let pivot = augmented[[col, col]];
        for k in 0..(2 * n) {
            augmented[[col, k]] /= pivot;
        }

        for row in 0..n {
            if row != col {
                let factor = augmented[[row, col]];
                for k in 0..(2 * n) {
                    let val = augmented[[col, k]];
                    augmented[[row, k]] -= factor * val;
                }
            }
        }
    }

    let mut result = Array2::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            result[[i, j]] = augmented[[i, n + j]];
        }
    }
    Ok(result)
}

fn trace(a: &Array2<f64>) -> Result<f64, String> {
    if a.nrows() != a.ncols() {
        return Err("Trace requires a square matrix".to_string());
    }
    Ok(a.diag().sum())
}

fn eigenvalues_2x2(a: &Array2<f64>) -> Result<Vec<f64>, String> {
    if a.nrows() != 2 || a.ncols() != 2 {
        return Err("Eigenvalue computation is only supported for 2x2 matrices".to_string());
    }
    let tr = a[[0, 0]] + a[[1, 1]];
    let det = a[[0, 0]] * a[[1, 1]] - a[[0, 1]] * a[[1, 0]];
    let disc = tr * tr - 4.0 * det;
    if disc < 0.0 {
        return Err("Complex eigenvalues not supported".to_string());
    }
    let sqrt_disc = disc.sqrt();
    Ok(vec![(tr + sqrt_disc) / 2.0, (tr - sqrt_disc) / 2.0])
}

pub fn matrix_unary_op(
    input: &MatrixInput,
    operation: &str,
    scalar: Option<f64>,
) -> MatrixResponse {
    let a = match to_ndarray2(input) {
        Ok(m) => m,
        Err(e) => return matrix_err(e),
    };

    match operation {
        "transpose" => matrix_ok(&a.t().to_owned()),
        "determinant" => match determinant(&a) {
            Ok(d) => matrix_scalar(d),
            Err(e) => matrix_err(e),
        },
        "inverse" => match inverse(&a) {
            Ok(inv) => matrix_ok(&inv),
            Err(e) => matrix_err(e),
        },
        "trace" => match trace(&a) {
            Ok(t) => matrix_scalar(t),
            Err(e) => matrix_err(e),
        },
        "negate" => matrix_ok(&(-&a)),
        "scalar_multiply" => {
            let s = scalar.unwrap_or(1.0);
            matrix_ok(&(&a * s))
        }
        "scalar_add" => {
            let s = scalar.unwrap_or(0.0);
            matrix_ok(&(&a + s))
        }
        "power2" => matrix_ok(&(&a * &a)),
        "element_abs" => matrix_ok(&a.mapv(f64::abs)),
        "element_sqrt" => {
            if a.iter().any(|&v| v < 0.0) {
                return matrix_err("Cannot take sqrt of negative values".to_string());
            }
            matrix_ok(&a.mapv(f64::sqrt))
        }
        "frobenius_norm" => {
            let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
            matrix_scalar(norm)
        }
        "rank" => {
            let r = compute_rank(&a);
            matrix_scalar(r as f64)
        }
        "eigenvalues" => match eigenvalues_2x2(&a) {
            Ok(eigs) => MatrixResponse {
                rows: 1,
                cols: eigs.len(),
                data: vec![eigs],
                scalar_result: None,
                error: None,
            },
            Err(e) => matrix_err(e),
        },
        "reshape" => {
            if let Some(s) = scalar {
                let new_cols = s as usize;
                let total = a.nrows() * a.ncols();
                if new_cols == 0 || total % new_cols != 0 {
                    return matrix_err(format!(
                        "Cannot reshape {total} elements into columns of {new_cols}"
                    ));
                }
                let new_rows = total / new_cols;
                let flat: Vec<f64> = a.iter().copied().collect();
                match Array2::from_shape_vec((new_rows, new_cols), flat) {
                    Ok(reshaped) => matrix_ok(&reshaped),
                    Err(e) => matrix_err(format!("Reshape failed: {e}")),
                }
            } else {
                matrix_err("Reshape requires a scalar value for new column count".to_string())
            }
        }
        _ => matrix_err(format!("Unknown operation: {operation}")),
    }
}

fn compute_rank(a: &Array2<f64>) -> usize {
    let mut work = a.clone();
    let rows = work.nrows();
    let cols = work.ncols();
    let mut rank = 0;
    let mut pivot_col = 0;

    for row in 0..rows {
        if pivot_col >= cols {
            break;
        }

        let mut max_row = row;
        let mut max_val = work[[row, pivot_col]].abs();
        for r in (row + 1)..rows {
            let val = work[[r, pivot_col]].abs();
            if val > max_val {
                max_val = val;
                max_row = r;
            }
        }

        if max_val < 1e-10 {
            pivot_col += 1;
            continue;
        }

        if max_row != row {
            for k in 0..cols {
                let tmp = work[[row, k]];
                work[[row, k]] = work[[max_row, k]];
                work[[max_row, k]] = tmp;
            }
        }

        let pivot = work[[row, pivot_col]];
        for r in (row + 1)..rows {
            let factor = work[[r, pivot_col]] / pivot;
            for c in pivot_col..cols {
                let val = work[[row, c]];
                work[[r, c]] -= factor * val;
            }
        }

        rank += 1;
        pivot_col += 1;
    }
    rank
}

pub fn matrix_binary_op(
    input_a: &MatrixInput,
    input_b: &MatrixInput,
    operation: &str,
) -> MatrixResponse {
    let a = match to_ndarray2(input_a) {
        Ok(m) => m,
        Err(e) => return matrix_err(e),
    };
    let b = match to_ndarray2(input_b) {
        Ok(m) => m,
        Err(e) => return matrix_err(e),
    };

    match operation {
        "add" => {
            if a.shape() != b.shape() {
                return matrix_err(format!(
                    "Shape mismatch for addition: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            matrix_ok(&(&a + &b))
        }
        "subtract" => {
            if a.shape() != b.shape() {
                return matrix_err(format!(
                    "Shape mismatch for subtraction: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            matrix_ok(&(&a - &b))
        }
        "multiply" => {
            if a.ncols() != b.nrows() {
                return matrix_err(format!(
                    "Shape mismatch for multiplication: {}x{} * {}x{}",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                ));
            }
            matrix_ok(&a.dot(&b))
        }
        "element_multiply" => {
            if a.shape() != b.shape() {
                return matrix_err(format!(
                    "Shape mismatch for element-wise multiplication: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            matrix_ok(&(&a * &b))
        }
        "element_divide" => {
            if a.shape() != b.shape() {
                return matrix_err(format!(
                    "Shape mismatch for element-wise division: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            if b.iter().any(|&v| v.abs() < 1e-15) {
                return matrix_err("Division by zero".to_string());
            }
            matrix_ok(&(&a / &b))
        }
        _ => matrix_err(format!("Unknown binary operation: {operation}")),
    }
}

fn to_tensor(input: &TensorInput) -> Result<ArrayD<f64>, String> {
    let expected_len: usize = input.shape.iter().product();
    if input.data.len() != expected_len {
        return Err(format!(
            "Data length {} does not match shape {:?} (expected {})",
            input.data.len(),
            input.shape,
            expected_len
        ));
    }
    ArrayD::from_shape_vec(IxDyn(&input.shape), input.data.clone())
        .map_err(|e| format!("Failed to create tensor: {e}"))
}

fn tensor_ok(arr: &ArrayD<f64>) -> TensorResponse {
    TensorResponse {
        shape: arr.shape().to_vec(),
        data: arr.iter().copied().collect(),
        scalar_result: None,
        error: None,
    }
}

fn tensor_scalar(value: f64) -> TensorResponse {
    TensorResponse {
        shape: vec![],
        data: vec![],
        scalar_result: Some(value),
        error: None,
    }
}

fn tensor_err(msg: String) -> TensorResponse {
    TensorResponse {
        shape: vec![],
        data: vec![],
        scalar_result: None,
        error: Some(msg),
    }
}

pub fn tensor_unary_op(
    input: &TensorInput,
    operation: &str,
    scalar: Option<f64>,
    axis: Option<usize>,
) -> TensorResponse {
    let a = match to_tensor(input) {
        Ok(t) => t,
        Err(e) => return tensor_err(e),
    };

    match operation {
        "negate" => tensor_ok(&(-&a)),
        "abs" => tensor_ok(&a.mapv(f64::abs)),
        "sqrt" => {
            if a.iter().any(|&v| v < 0.0) {
                return tensor_err("Cannot take sqrt of negative values".to_string());
            }
            tensor_ok(&a.mapv(f64::sqrt))
        }
        "exp" => tensor_ok(&a.mapv(f64::exp)),
        "log" => {
            if a.iter().any(|&v| v <= 0.0) {
                return tensor_err("Cannot take log of non-positive values".to_string());
            }
            tensor_ok(&a.mapv(f64::ln))
        }
        "scalar_multiply" => {
            let s = scalar.unwrap_or(1.0);
            tensor_ok(&(&a * s))
        }
        "scalar_add" => {
            let s = scalar.unwrap_or(0.0);
            tensor_ok(&(&a + s))
        }
        "sum" => {
            if let Some(ax) = axis {
                if ax >= a.ndim() {
                    return tensor_err(format!(
                        "Axis {} out of bounds for {}-dimensional tensor",
                        ax,
                        a.ndim()
                    ));
                }
                tensor_ok(&a.sum_axis(Axis(ax)))
            } else {
                tensor_scalar(a.sum())
            }
        }
        "mean" => {
            if let Some(ax) = axis {
                if ax >= a.ndim() {
                    return tensor_err(format!(
                        "Axis {} out of bounds for {}-dimensional tensor",
                        ax,
                        a.ndim()
                    ));
                }
                tensor_ok(&a.mean_axis(Axis(ax)).unwrap())
            } else {
                tensor_scalar(a.mean().unwrap_or(0.0))
            }
        }
        "max" => {
            let max_val = a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            tensor_scalar(max_val)
        }
        "min" => {
            let min_val = a.iter().cloned().fold(f64::INFINITY, f64::min);
            tensor_scalar(min_val)
        }
        "norm" => {
            let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
            tensor_scalar(norm)
        }
        _ => tensor_err(format!("Unknown tensor operation: {operation}")),
    }
}

pub fn tensor_binary_op(
    input_a: &TensorInput,
    input_b: &TensorInput,
    operation: &str,
) -> TensorResponse {
    let a = match to_tensor(input_a) {
        Ok(t) => t,
        Err(e) => return tensor_err(e),
    };
    let b = match to_tensor(input_b) {
        Ok(t) => t,
        Err(e) => return tensor_err(e),
    };

    match operation {
        "add" => {
            if a.shape() != b.shape() {
                return tensor_err(format!(
                    "Shape mismatch: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            tensor_ok(&(&a + &b))
        }
        "subtract" => {
            if a.shape() != b.shape() {
                return tensor_err(format!(
                    "Shape mismatch: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            tensor_ok(&(&a - &b))
        }
        "element_multiply" => {
            if a.shape() != b.shape() {
                return tensor_err(format!(
                    "Shape mismatch: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            tensor_ok(&(&a * &b))
        }
        "element_divide" => {
            if a.shape() != b.shape() {
                return tensor_err(format!(
                    "Shape mismatch: {:?} vs {:?}",
                    a.shape(),
                    b.shape()
                ));
            }
            if b.iter().any(|&v| v.abs() < 1e-15) {
                return tensor_err("Division by zero".to_string());
            }
            tensor_ok(&(&a / &b))
        }
        _ => tensor_err(format!("Unknown tensor binary operation: {operation}")),
    }
}
