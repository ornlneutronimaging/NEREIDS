The project fixtures contain synthetic inputs. The v1 file uses the project writer from tag `v0.3.0` and the inputs in `write_v1.rs`. The original 2.0 archive contains the stored coefficient vector. The v2 beam archive uses the schema 2.0 writer and `write_v2.rs`.

To regenerate either archive, copy its generator into `crates/nereids-io/examples/` in a checkout of the corresponding revision and run `cargo run -j 2 -p nereids-io --features hdf5 --example write_v1` or `write_v2`. The v2 generator writes `target/project-schema-v2.h5`. Copy that file to this directory as `project-v2-beam.h5`. The independent reader in `../test_project_schema.py` was checked with h5py 3.16.0.

The schema 2.1 archive contains a fitted synthetic Fe-56 spectrum and a single-pixel map. Regenerate it with `NEREIDS_SCHEMA_FIXTURE=../nereids-io/tests/data/project-v21.h5 RUST_TEST_THREADS=2 cargo test -j 2 -p nereids-analysis --lib embedded_project_matches_library_calls`.
