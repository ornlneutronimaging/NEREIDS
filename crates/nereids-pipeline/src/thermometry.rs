//! Steps of resonance thermometry on a foil: its region, its pooled counts and its temperature.

pub mod calibration;
pub mod foil;
pub mod pool;
pub mod reading;
pub mod region;
pub mod search;

/// Sum of `values` with each addition's rounding error carried and added at the end.
///
/// # References
/// A. Neumaier, Z. Angew. Math. Mech. 54 (1974) 39.
pub(crate) fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut values = values.into_iter();
    let Some(mut sum) = values.next() else {
        return 0.0;
    };
    let mut carried = 0.0;
    for x in values {
        let next = sum + x;
        carried += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    // A carry that is not finite belongs to a sum that overflowed.
    if carried != 0.0 && carried.is_finite() {
        sum += carried;
    }
    sum
}

/// `e` with `x = m·2^e` and `0.5 ≤ m < 1`, for a positive finite `x`.
fn binary_exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // A subnormal's value is its bits times 2^-1074.
        return 63 - bits.leading_zeros() as i32 - 1073;
    }
    biased - 1022
}

/// `2^e` for `-1074 ≤ e ≤ 1023`.
fn power_of_two(e: i32) -> f64 {
    if e < -1022 {
        return f64::from_bits(1_u64 << (e + 1074));
    }
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Root of the sum of the squares of `values`, from error-free products and sums and a corrected root.
///
/// # References
/// C. F. Borges, ACM Trans. Math. Softw. 47 (2020) 9.
pub(crate) fn root_sum_squares(values: &[f64]) -> f64 {
    let largest = values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    if values.iter().any(|v| v.is_infinite()) {
        return f64::INFINITY;
    }
    if values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if largest == 0.0 || values.len() <= 1 {
        return largest;
    }
    let exponent = binary_exponent(largest);
    if exponent < -1023 {
        let normal: Vec<f64> = values.iter().map(|v| v / f64::MIN_POSITIVE).collect();
        return f64::MIN_POSITIVE * root_sum_squares(&normal);
    }
    let scale = power_of_two(-exponent);
    // A product or a sum with the part its rounding dropped.
    let product = |x: f64, y: f64| (x * y, x.mul_add(y, -(x * y)));
    let sum = |large: f64, small: f64| (large + small, (large - (large + small)) + small);
    let (mut total, mut products, mut sums) = (1.0, 0.0, 0.0);
    let mut add = |x: f64, y: f64| {
        let (square, lost) = product(x, y);
        let (next, dropped) = sum(total, square);
        total = next;
        products += lost;
        sums += dropped;
        total - 1.0 + (products + sums)
    };
    let mut squares = 0.0;
    for v in values {
        let x = v.abs() * scale;
        squares = add(x, x);
    }
    let mut root = squares.sqrt();
    // The squares less the root's square, with its rounding, correct the root.
    let left = add(-root, root);
    root += left / (2.0 * root);
    root / scale
}

/// `x` cubed, rounded once.
pub(crate) fn cube(x: f64) -> f64 {
    let square = x * x;
    let lost = x.mul_add(x, -square);
    square.mul_add(x, lost * x)
}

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
    use super::{compensated_sum, cube, pairwise_sum, root_sum_squares};

    #[test]
    fn a_sum_carries_its_rounding_and_a_root_of_squares_is_corrected() {
        // A running sum gives 0 and 0.9999999999999999.
        assert_eq!(compensated_sum([1e100, 1.0, -1e100]), 1.0);
        assert_eq!(compensated_sum([0.1; 10]), 1.0);
        assert_eq!(compensated_sum([]), 0.0);
        assert_eq!(compensated_sum([f64::MAX, f64::MAX]), f64::INFINITY);
        let sums: [(&[f64], f64); 3] = [
            (
                &[14884742.051734202, -0.9767280889488861, 4.588905788784352],
                14884745.663911901,
            ),
            (
                &[
                    -5.180332516071107e-08,
                    -8.786611448055606,
                    294257.70905533753,
                    -4308.089358117016,
                    774.0805844761835,
                ],
                290714.91367019684,
            ),
            (
                &[
                    881.2971332921875,
                    -6.639032421869109e-06,
                    -0.00012614010886037087,
                ],
                881.2970005130462,
            ),
        ];
        for (values, sum) in sums {
            assert_eq!(compensated_sum(values.iter().copied()), sum);
        }
        // Each root is the square root of the exact sum of squares, rounded once.
        let roots: [(&[f64], f64); 6] = [
            (
                &[
                    -0.001244988139627203,
                    -2.4816954467747943,
                    -1.7900852171197299e-06,
                ],
                2.481695759061013,
            ),
            (
                &[-1.357572482620919, 0.00036306773869720867],
                1.3575725311701428,
            ),
            (
                &[-2.8476041320517136, -0.6826652247249442],
                2.9282897913162134,
            ),
            (
                &[-0.0009398669303618611, -1.7556496999755298],
                1.7556499515490025,
            ),
            (
                &[-0.0011799528739046205, 1.8951278202033062],
                1.8951281875370118,
            ),
            (
                &[
                    6.591097652844153,
                    -3.2160487302698786,
                    -0.0021270838578157565,
                ],
                7.3338627086470565,
            ),
        ];
        for (values, root) in roots {
            assert_eq!(root_sum_squares(values), root, "{values:?}");
        }
        assert_eq!(root_sum_squares(&[3e-320, 4e-320]), 5e-320);
        assert_eq!(root_sum_squares(&[1e200, 1e200]), 1.414213562373095e200);
        assert_eq!(root_sum_squares(&[0.0, 0.0]), 0.0);
        assert_eq!(root_sum_squares(&[-5.0]), 5.0);
        assert_eq!(root_sum_squares(&[f64::NAN, f64::INFINITY]), f64::INFINITY);
        assert!(root_sum_squares(&[f64::NAN, 1.0]).is_nan());
        // 0.03 cubed lies nearer 2.6999999999999996e-5 than the 2.7e-5 two products give.
        assert_eq!(cube(0.03), 2.6999999999999996e-5);
        assert_ne!(0.03_f64 * 0.03 * 0.03, cube(0.03));
        assert_eq!((cube(-3.0), cube(0.0)), (-27.0, 0.0));
    }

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
