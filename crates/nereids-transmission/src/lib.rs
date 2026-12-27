#![doc = include_str!("../PUBLIC_API")]

pub mod detectability;
pub mod fit;
#[cfg(test)]
mod fixture;
mod lm;
mod model;

pub use model::{Instrument, Layout, Normalization, Parameter, Role};

use std::sync::{Mutex, MutexGuard, TryLockError};

fn lock<'a, T>(
    cache: &'a Mutex<T>,
    stop: &dyn Fn() -> bool,
) -> Result<MutexGuard<'a, T>, model::ModelError> {
    let mut retries = 0;
    loop {
        if stop() {
            return Err(nereids_physics::resolution::ResolutionError::Cancelled.into());
        }
        match cache.try_lock() {
            Err(TryLockError::WouldBlock) if retries < 32 => {
                retries += 1;
                std::thread::yield_now();
            }
            Err(TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_micros(100))
            }
            other => return Ok(other.unwrap()),
        }
    }
}
