//! Integration tests for strided matrix view iteration, cursor jumps, and disjoint mutable views.

use gemmstone_core::{Layout, MatrixView, MatrixViewMut};

#[test]
fn strided_cursors_match_row_major_indices_after_mixed_jumps() {
    let source: Vec<_> = (0..35).collect();
    let layout = Layout::strided(5, 4, 7, 1).unwrap();
    let v = MatrixView::from_layout(&source, layout).unwrap();
    for view in [
        v,
        v.transpose(),
        v.reverse_rows(),
        v.reverse_cols(),
        v.transpose().reverse_cols(),
    ] {
        let expected: Vec<_> = (0..view.nrows())
            .flat_map(|i| (0..view.ncols()).map(move |j| view[(i, j)]))
            .collect();
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), expected);
        for jump in [0, 1, 3, 7, 18, 19, 20, usize::MAX] {
            let mut actual = view.iter();
            let mut oracle = expected.iter();
            assert_eq!(actual.nth(jump), oracle.nth(jump));
            assert_eq!(actual.next_back(), oracle.next_back());
            assert_eq!(actual.nth_back(2), oracle.nth_back(2));
            assert_eq!(actual.len(), oracle.len());
            let reduced = actual.clone().copied().sum::<i32>();
            assert_eq!(reduced, oracle.clone().copied().sum::<i32>());
            assert!(actual.eq(oracle));
        }
    }
    let empty = MatrixView::<usize>::from_row_major(&[], 0, 3).unwrap();
    assert_eq!(empty.transpose().iter().next_back(), None);
}

#[test]
fn mutable_front_and_back_are_disjoint_and_leave_padding_untouched() {
    let mut data = [-1; 19];
    let layout = Layout::strided(3, 4, 6, 1).unwrap();
    let mut v = MatrixViewMut::from_layout(&mut data, layout)
        .unwrap()
        .into_reverse_cols();
    let mut elems = v.iter_mut();
    let first = elems.next().unwrap();
    let last = elems.next_back().unwrap();
    let third = elems.nth(1).unwrap();
    let tenth = elems.nth_back(1).unwrap();
    for e in elems {
        *e = 42;
    }
    *first = 1;
    *last = 12;
    *third = 3;
    *tenth = 10;
    assert_eq!(
        data,
        [
            42, 3, -1, 1, -1, -1, 42, 42, 42, 42, -1, -1, 12, -1, 10, 42, -1, -1, -1
        ]
    );
}
