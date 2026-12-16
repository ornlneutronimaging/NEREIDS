mod remaining;
pub use remaining::{bounded_quadratic_step, remaining_step, retained_distance};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("The worker for pixel {pixel} stopped. Retry the map with one thread.")]
pub struct PixelWorkerStopped {
    /// Zero-based index in the ordered pixel selection.
    pub pixel: usize,
}

/// Single-fit iteration budget and cancellation callback.
pub struct FitControl<'a> {
    pub max_iterations: usize,
    /// Estimate the transmission noise scale from the residuals for grid refinement.
    pub relative_weights: bool,
    /// Map and counts calibration worker limit, falling back to RAYON_NUM_THREADS or one.
    pub threads: Option<usize>,
    /// Receives the cumulative iteration, objective and largest fractional parameter change.
    pub progress: &'a dyn Fn(usize, f64, f64) -> bool,
}

impl FitControl<'_> {
    pub fn new(max_iterations: usize) -> Self {
        Self {
            max_iterations,
            relative_weights: false,
            threads: None,
            progress: &|_, _, _| false,
        }
    }

    pub fn pixel_workers(&self, count: usize) -> usize {
        if count == 0 {
            return 0;
        }
        self.threads
            .or_else(|| std::env::var("RAYON_NUM_THREADS").ok()?.parse().ok())
            .unwrap_or(1)
            .clamp(
                1,
                count.min(std::thread::available_parallelism().map_or(1, usize::from)),
            )
    }

    /// Deliver pixel results in selection order, including errors for undelivered work.
    pub fn visit_pixels<S: Default, T: Send, E: Send + From<PixelWorkerStopped>>(
        &self,
        count: usize,
        cancel: impl Fn(usize) -> bool,
        fit: impl Fn(usize, &mut S, &FitControl) -> Result<T, E> + Sync,
        store: impl FnMut(usize, Result<T, E>),
    ) {
        self.visit_starts(
            count,
            false,
            cancel,
            |i, s, control, _| fit(i, s, control),
            store,
        );
    }

    /// Visit pixels with an optional cancellation point between two starts.
    pub fn visit_starts<S: Default, T: Send, E: Send + From<PixelWorkerStopped>>(
        &self,
        count: usize,
        retry: bool,
        cancel: impl Fn(usize) -> bool,
        fit: impl Fn(usize, &mut S, &FitControl, &dyn Fn() -> bool) -> Result<T, E> + Sync,
        mut store: impl FnMut(usize, Result<T, E>),
    ) {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc::sync_channel,
        };
        if count == 0 || cancel(0) {
            return;
        }
        let workers = self.pixel_workers(count);
        let stop = AtomicBool::new(false);
        let max_iterations = self.max_iterations;
        let cancelled = |_, _, _| stop.load(Ordering::Relaxed);
        let relative_weights = self.relative_weights;
        let local = || FitControl {
            relative_weights,
            max_iterations,
            threads: Some(1),
            progress: &cancelled,
        };
        if workers == 1 {
            let control = local();
            let mut state = Some(S::default());
            for i in 0..count {
                if i > 0 && cancel(i) {
                    break;
                }
                let checkpoint = || {
                    let cancelled = retry && cancel(i);
                    stop.store(cancelled, Ordering::Relaxed);
                    cancelled
                };
                let result = state.as_mut().and_then(|s| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        fit(i, s, &control, &checkpoint)
                    }))
                    .ok()
                });
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                store(
                    i,
                    result.unwrap_or_else(|| {
                        state = None;
                        Err(PixelWorkerStopped { pixel: i }.into())
                    }),
                );
            }
            return;
        }
        let chunk = (count / workers).min(4);
        std::thread::scope(|scope| {
            let mut receivers = Vec::with_capacity(workers);
            let mut jobs = Vec::with_capacity(workers);
            for worker in 0..workers {
                let (tx, rx) = sync_channel(2 * chunk);
                receivers.push(rx);
                let (fit, stop) = (&fit, &stop);
                let job = std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut state = S::default();
                    let local = local();
                    for start in (worker * chunk..count).step_by(chunk * workers) {
                        for i in start..count.min(start + chunk) {
                            let checkpoint = || {
                                retry && (tx.send(None).is_err() || stop.load(Ordering::Relaxed))
                            };
                            if stop.load(Ordering::Relaxed)
                                || tx
                                    .send(Some(fit(i, &mut state, &local, &checkpoint)))
                                    .is_err()
                            {
                                return;
                            }
                        }
                    }
                });
                if let Ok(job) = job {
                    jobs.push(job);
                }
            }
            for i in 0..count {
                if i > 0 && cancel(i) {
                    break;
                }
                let rx = &receivers[i / chunk % workers];
                let mut result = rx.recv();
                if matches!(result, Ok(None)) {
                    if cancel(i) {
                        break;
                    }
                    result = rx.recv();
                }
                store(
                    i,
                    result
                        .ok()
                        .flatten()
                        .unwrap_or_else(|| Err(PixelWorkerStopped { pixel: i }.into())),
                );
            }
            stop.store(true, Ordering::Relaxed);
            drop(receivers);
            for job in jobs {
                let _ = job.join();
            }
        });
    }

    pub fn report(
        &self,
        iteration: usize,
        statistic: f64,
        previous: &[f64],
        current: &[f64],
    ) -> bool {
        let largest = previous
            .iter()
            .zip(current)
            .filter(|(a, b)| a != b)
            .map(|(&a, &b)| {
                let scale = a.abs().max(b.abs());
                if a.signum() == b.signum() {
                    (b - a).abs() / scale
                } else {
                    (b / scale - a / scale).abs()
                }
            })
            .fold(0., f64::max);
        (self.progress)(iteration, statistic, largest)
    }
}

/// Projects a trial step, rounding a residual below subtraction precision onto the approached bound.
pub fn project_step(current: f64, step: f64, (lower, upper): (f64, f64)) -> f64 {
    let next = (current + step).clamp(lower, upper);
    let bound = if step < 0. { lower } else { upper };
    if bound.is_finite() && step != 0. && (next - bound).abs() <= 8. * f64::EPSILON * step.abs() {
        bound
    } else {
        next
    }
}
