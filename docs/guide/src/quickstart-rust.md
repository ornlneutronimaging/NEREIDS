# Quickstart: Rust

Add the crates you need:

```toml
[dependencies]
nereids-core = "0.3"
nereids-endf = "0.3"
nereids-physics = "0.3"
nereids-pipeline = "0.3"
```

The fitting entry point is `nereids_pipeline::counts_fit::fit_counts`. It takes

- a `Measurement`: raw open-beam and sample counts on the same time-of-flight
  bin edges, the sample run's proton-charge ratio, a normalization, a time
  background, and one or more regions, each with its background, pixel count,
  gamma transmission and material;
- a `Calibration`: `t0`, the flight path and the Ikeda-Carpenter pulse.

It returns a `CountsFit` carrying the fitted areal densities, temperatures,
backgrounds, timing, pulse numbers and covariance, plus the deviance and a
convergence flag. `nereids_pipeline::counts_map::fit_map` fits patches of
pixels as one counts fit.

Inputs come from `nereids_endf` (resonance data), `nereids_io` (raw counts)
and `nereids_pipeline::open_beam::fit_open_beam` (the incident beam fitted to
the open-beam counts). The `counts_fit` integration tests under
`crates/nereids-pipeline/tests/` are a worked end-to-end example.

## A tabulated pulse

`fit_counts` uses the Ikeda-Carpenter pulse of the `Calibration`. To fit with a
kernel sampled from a moderator simulation, such as a VENUS Monte Carlo file
read by `TabulatedResolution::from_text`, call
`counts_fit::fit_counts_with(&measurement, &calibration, &Response::Tabulated(kernel))`.
`open_beam::fit_open_beam_with` does the same for the open beam. Set
`Calibration::pulse` to `Pulse::placeholder(energy_span_ev)`, with the
energies the kernel holds over, inside its reference energies.

- **Timing.** A tabulated kernel is mode-referenced: its offsets are times from
  the pulse mode, so a neutron of flight time `u` has its mode at `t0 + u`. The
  Ikeda-Carpenter pulse is rise-referenced: it starts at `t0 + u`. For one pulse
  `t0_mode = t0_rise + τ_m(E)`, with `τ_m` the delay of the mode after the rise.
  A tabulated kernel keeps the mode at `t0 + u` at every energy, so a fitted
  `t0` is the effective clock offset of the mode. It does not transfer to an
  Ikeda-Carpenter fit.
- **Fitted.** `t0` and the flight path fit as for the Ikeda-Carpenter pulse.
  The kernel's shape is fixed. A tabulated fit has no pulse prior, pulse
  calibration file, excluded energy range or map fit.
- **Support.** The grid reaches the flight times whose neutrons arrive in the
  window with more than `NEGLIGIBLE_ARRIVAL_PROBABILITY` chance, taken from
  the offsets beyond which less of the kernel's mass lies on each side. A
  window that neutrons from outside the energy span can reach is refused. A
  table that ends with weight left truncates the pulse there.
