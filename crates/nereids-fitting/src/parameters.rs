//! Fit parameter types, bounds, and constraints.
//!
//! Parameters for the forward model that can be fitted or held fixed.
//! Supports non-negativity constraints and sum-to-one constraints for
//! isotopes of the same element.

use std::borrow::Cow;

/// A single fit parameter with value, bounds, and fixed/free flag.
///
/// The `name` field uses `Cow<'static, str>` so that static strings
/// (e.g. `"U-238"`, `"temperature_k"`) avoid heap allocation entirely,
/// while dynamic strings from `format!()` still work via the `Owned` variant.
/// When a `ParameterSet` template is cloned per-pixel, `Cow::Borrowed` names
/// are copied as a pointer+length (16 bytes, no heap) instead of allocating
/// a new `String` on the heap.
#[derive(Debug, Clone)]
pub struct FitParameter {
    /// Parameter name (for reporting).
    pub name: Cow<'static, str>,
    /// Current value.
    pub value: f64,
    /// Lower bound (f64::NEG_INFINITY if unbounded).
    pub lower: f64,
    /// Upper bound (f64::INFINITY if unbounded).
    pub upper: f64,
    /// If true, parameter is held fixed during fitting.
    pub fixed: bool,
}

impl FitParameter {
    /// Create a new free parameter with non-negativity constraint.
    pub fn non_negative(name: impl Into<Cow<'static, str>>, value: f64) -> Self {
        Self {
            name: name.into(),
            value,
            lower: 0.0,
            upper: f64::INFINITY,
            fixed: false,
        }
    }

    /// Create a new free parameter with no bounds.
    pub fn unbounded(name: impl Into<Cow<'static, str>>, value: f64) -> Self {
        Self {
            name: name.into(),
            value,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            fixed: false,
        }
    }

    /// Create a fixed parameter.
    pub fn fixed(name: impl Into<Cow<'static, str>>, value: f64) -> Self {
        Self {
            name: name.into(),
            value,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            fixed: true,
        }
    }

    /// Clamp value to bounds.
    pub fn clamp(&mut self) {
        self.value = self.value.clamp(self.lower, self.upper);
    }
}

/// Collection of fit parameters for a forward model fit.
#[derive(Debug, Clone)]
pub struct ParameterSet {
    /// All parameters (fixed + free).
    pub params: Vec<FitParameter>,
}

impl ParameterSet {
    pub fn new(params: Vec<FitParameter>) -> Self {
        Self { params }
    }

    /// Number of free (non-fixed) parameters.
    pub fn n_free(&self) -> usize {
        self.params.iter().filter(|p| !p.fixed).count()
    }

    /// Get the values of all free parameters as a vector.
    pub fn free_values(&self) -> Vec<f64> {
        self.params
            .iter()
            .filter(|p| !p.fixed)
            .map(|p| p.value)
            .collect()
    }

    /// Set the values of free parameters from a vector.
    ///
    /// # Panics
    /// Panics if `values.len() != self.n_free()`.
    pub fn set_free_values(&mut self, values: &[f64]) {
        let n_free = self.n_free();
        assert_eq!(
            values.len(),
            n_free,
            "set_free_values: values length ({}) must match number of free parameters ({})",
            values.len(),
            n_free,
        );
        let mut j = 0;
        for p in &mut self.params {
            if !p.fixed {
                p.value = values[j];
                p.clamp();
                j += 1;
            }
        }
    }

    /// Get the value of all parameters (fixed + free) as a vector.
    pub fn all_values(&self) -> Vec<f64> {
        self.params.iter().map(|p| p.value).collect()
    }

    /// Write all parameter values into the provided buffer, resizing if needed.
    ///
    /// This is the buffer-reuse counterpart of [`all_values`](Self::all_values).
    /// Callers that fit many pixels in a loop can allocate one `Vec<f64>` and
    /// reuse it across iterations to avoid per-pixel allocation churn.
    pub fn all_values_into(&self, buf: &mut Vec<f64>) {
        buf.clear();
        buf.extend(self.params.iter().map(|p| p.value));
    }

    /// Write free parameter values into the provided buffer, resizing if needed.
    ///
    /// This is the buffer-reuse counterpart of [`free_values`](Self::free_values).
    /// Callers that fit many pixels in a loop can allocate one `Vec<f64>` and
    /// reuse it across iterations to avoid per-pixel allocation churn.
    pub fn free_values_into(&self, buf: &mut Vec<f64>) {
        buf.clear();
        buf.extend(self.params.iter().filter(|p| !p.fixed).map(|p| p.value));
    }

    /// Indices (into `params`) of free parameters.
    pub fn free_indices(&self) -> Vec<usize> {
        self.params
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.fixed)
            .map(|(i, _)| i)
            .collect()
    }

    /// Write free parameter indices into the provided buffer, resizing if needed.
    ///
    /// This is the buffer-reuse counterpart of [`free_indices`](Self::free_indices).
    /// Callers that compute the Jacobian many times in a loop can allocate one
    /// `Vec<usize>` and reuse it across iterations to avoid per-call allocation.
    pub fn free_indices_into(&self, buf: &mut Vec<usize>) {
        buf.clear();
        buf.extend(
            self.params
                .iter()
                .enumerate()
                .filter(|(_, p)| !p.fixed)
                .map(|(i, _)| i),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_bounds_contract() {
        let cases: &[(&str, fn())] = &[
            ("test_parameter_set_free_values", || {
                let params = ParameterSet::new(vec![
                    FitParameter::non_negative("a", 1.0),
                    FitParameter::fixed("b", 2.0),
                    FitParameter::non_negative("c", 3.0),
                ]);

                assert_eq!(params.n_free(), 2);
                assert_eq!(params.free_values(), vec![1.0, 3.0]);
                assert_eq!(params.all_values(), vec![1.0, 2.0, 3.0]);
            }),
            ("test_set_free_values_with_clamping", || {
                let mut params = ParameterSet::new(vec![
                    FitParameter::non_negative("a", 1.0),
                    FitParameter::fixed("b", 2.0),
                    FitParameter::non_negative("c", 3.0),
                ]);

                // Set a to -0.5 (should clamp to 0.0) and c to 5.0
                params.set_free_values(&[-0.5, 5.0]);
                assert_eq!(params.params[0].value, 0.0); // clamped
                assert_eq!(params.params[1].value, 2.0); // fixed, unchanged
                assert_eq!(params.params[2].value, 5.0);
            }),
        ];
        for (name, case) in cases {
            eprintln!("case: {name}");
            case();
        }
    }

    #[test]
    #[should_panic(expected = "set_free_values: values length")]
    fn test_set_free_values_length_mismatch() {
        let mut params = ParameterSet::new(vec![
            FitParameter::non_negative("a", 1.0),
            FitParameter::non_negative("b", 2.0),
        ]);
        // 2 free params but only 1 value — should panic
        params.set_free_values(&[1.0]);
    }
}
