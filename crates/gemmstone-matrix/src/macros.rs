//! Concise `mat!` and `col!` construction macros for [`crate::Mat`] and [`crate::Col`].

/// Construct an owned column-major [`crate::Mat<T>`] from nested row brackets, validating uniform
/// row lengths (`mat![[1.0, 2.0], [3.0, 4.0]]` or `mat![]`).
///
/// # Examples
/// ```
/// use gemmstone_matrix::mat;
///
/// let a = mat![[1.0_f64, 2.0], [3.0, 4.0]];
/// assert_eq!(a.shape(), (2, 2));
/// assert_eq!(a[(1, 0)], 3.0);
/// ```
///
/// The compiler checks that all rows have the same length.
///
/// ```compile_fail
/// use gemmstone_matrix::mat;
///
/// let _ = mat![[1.0, 2.0], [3.0]];
/// ```
#[macro_export]
macro_rules! mat {
    () => {
        $crate::Mat::empty()
    };
    ($([$($elem:expr),* $(,)?]),+ $(,)?) => {
        $crate::Mat::from_rows([$([$($elem),*]),+])
    };
}

/// Construct an owned [`crate::Col<T>`] column vector (`col![1.0, 2.0, 3.0]`, `col![0.0; 4]`, or `col![]`).
///
/// # Examples
/// ```
/// use gemmstone_matrix::col;
///
/// let b = col![1.0_f64, 2.0, 3.0];
/// assert_eq!(b.len(), 3);
/// assert_eq!(b[2], 3.0);
/// ```
#[macro_export]
macro_rules! col {
    () => {
        $crate::Col::empty()
    };
    ($elem:expr; $n:expr) => {
        $crate::Col::from_elem($n, $elem)
    };
    ($($x:expr),+ $(,)?) => {
        $crate::Col::from_vec($crate::__alloc::vec![$($x),+])
    };
}
