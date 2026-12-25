//! Serialize logical entries independently of layout and padding.
use crate::{Col, Mat};
use alloc::format;
use alloc::vec::Vec;
use gemmstone_core::MatrixView;

struct LogicalMatData<'a, T>(MatrixView<'a, T>);

impl<T: serde::Serialize> serde::Serialize for LogicalMatData<'_, T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;

        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;

        for elem in self.0.iter() {
            seq.serialize_element(elem)?;
        }

        seq.end()
    }
}

impl<T: serde::Serialize> serde::Serialize for Mat<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct MatRef<'a, T> {
            nrows: usize,
            ncols: usize,
            data: LogicalMatData<'a, T>,
        }

        MatRef {
            nrows: self.nrows(),
            ncols: self.ncols(),
            data: LogicalMatData(self.view()),
        }
        .serialize(serializer)
    }
}

impl<'de, T: serde::Deserialize<'de>> serde::Deserialize<'de> for Mat<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawMat<T> {
            nrows: usize,
            ncols: usize,
            data: Vec<T>,
        }

        let raw = RawMat::<T>::deserialize(deserializer)?;
        let expected = gemmstone_core::checked_count(raw.nrows, raw.ncols)
            .map_err(serde::de::Error::custom)?;
        if raw.data.len() != expected {
            return Err(serde::de::Error::custom(
                gemmstone_core::ShapeError::LengthMismatch {
                    expected,
                    actual: raw.data.len(),
                },
            ));
        }
        let mut slots: Vec<Option<T>> = raw.data.into_iter().map(Some).collect();
        let ncols = raw.ncols;
        Self::try_from_fn(raw.nrows, ncols, |r, c| {
            slots[r * ncols + c]
                .take()
                .expect("every logical cell visited once")
        })
        .map_err(serde::de::Error::custom)
    }
}

impl<T: serde::Serialize> serde::Serialize for Col<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct ColRef<'a, T> {
            len: usize,
            data: &'a [T],
        }

        ColRef {
            len: self.len(),
            data: self.as_slice(),
        }
        .serialize(serializer)
    }
}

impl<'de, T: serde::Deserialize<'de>> serde::Deserialize<'de> for Col<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawCol<T> {
            len: usize,
            data: Vec<T>,
        }

        let raw = RawCol::<T>::deserialize(deserializer)?;
        if raw.data.len() != raw.len {
            return Err(serde::de::Error::custom(format!(
                "Col length mismatch: expected {} elements, got {}",
                raw.len,
                raw.data.len()
            )));
        }

        Ok(Self::from_vec(raw.data))
    }
}
