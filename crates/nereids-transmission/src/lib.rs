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
    loop {
        if stop() {
            return Err(nereids_physics::resolution::ResolutionError::Cancelled.into());
        }
        match cache.try_lock() {
            Err(TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(1))
            }
            other => return Ok(other.unwrap()),
        }
    }
}
