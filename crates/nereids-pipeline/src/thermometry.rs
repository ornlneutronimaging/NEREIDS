//! Steps of resonance thermometry on a foil: its region, its pooled counts and its temperature.

pub mod foil;
pub mod pool;
pub mod reading;
pub mod region;

/// Sum of `values` by halving into runs of at most 128, eight partial sums a run.
///
/// # References
/// N. J. Higham, SIAM J. Sci. Comput. 14 (1993) 783.
pub(crate) fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |sum, v| sum + v);
    }
    if n <= 128 {
        let mut partial = [0.0; 8];
        partial.copy_from_slice(&values[..8]);
        let whole = n - n % 8;
        for block in values[8..whole].as_chunks::<8>().0 {
            for (sum, v) in partial.iter_mut().zip(block) {
                *sum += v;
            }
        }
        let [a, b, c, d, e, f, g, h] = partial;
        let blocks = ((a + b) + (c + d)) + ((e + f) + (g + h));
        return values[whole..].iter().fold(blocks, |sum, v| sum + v);
    }
    let half = n / 2;
    let half = half - half % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// `x` in the shortest digits that give it back: an exponent below 1e-4 and from 1e16, else a decimal point.
pub(crate) fn plain(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}").to_lowercase();
    }
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let positional = format!("{x}");
        let whole = !positional.contains('.');
        positional + if whole { ".0" } else { "" }
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

/// `x` with `digits` significant digits, trailing zeros dropped.
pub(crate) fn general(x: f64, digits: usize) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    if !x.is_finite() {
        return plain(x);
    }
    let scientific = format!("{x:.*e}", digits - 1);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trimmed = |digits: &str| -> String {
        if digits.contains('.') {
            digits
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            digits.to_string()
        }
    };
    if (-4..digits as i32).contains(&exponent) {
        trimmed(&format!("{x:.*}", (digits as i32 - 1 - exponent) as usize))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trimmed(mantissa), exponent.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::pairwise_sum;

    #[test]
    fn a_pairwise_sum_of_whole_numbers_is_exact_at_every_block_size() {
        for n in [0, 1, 7, 8, 9, 127, 128, 129, 1000, 4097, 20000] {
            let values: Vec<f64> = (0..n).map(|k| (3 * k + 1) as f64).collect();
            let exact = (0..n).map(|k| 3 * k + 1).sum::<usize>() as f64;
            assert_eq!(pairwise_sum(&values), exact, "{n} values");
        }
        // A running sum loses each 1 added to 1e16.
        let mut values = vec![1.0; 9];
        values[0] = 1e16;
        assert_eq!(pairwise_sum(&values), 1e16 + 8.0);
        // 9000 values halve down to a first run of 64, which adds 7 of its values to the 1e16 and loses them.
        let mut values = vec![1.0; 9000];
        values[0] = 1e16;
        assert_eq!(pairwise_sum(&values), 1e16 + 8992.0);
    }
}
