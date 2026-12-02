# Test reduction record

This change supports density, temperature, and joint fits. It uses the
2026-12-02 audit of `730437a93d4e205e4ff157011e775410a170ac09`.
No physics implementation, reference data, nuclear data, or tolerance changes.

The audit counted 1,503 definitions and 1,579 parameter-expanded cases across
supported platforms, including six blocked acceptance cases. This change removes
242 audited cut definitions and merges 422 retained definitions into 82 tests.
Three tests check the new budget gate. The result is 924 definitions: 703 Rust,
207 Python, and 14 Rust documentation tests. Ubuntu collects 995 cases.
macOS collects 985 because ten Linux GUI tests are target-gated.
The previous completed CI run [46907766268](https://github.com/ornlneutronimaging/NEREIDS/actions/runs/46907766268)
executed 3,055 cases: Ubuntu 922, macOS 912, Windows 912, and Python/MCP 309.

All 290 category-a independent physics/numerics definitions remain. The merges
below join cases of the same public contract or defect; each case keeps its
assertions and emits its label on failure. No tests move to another tier.
Python fixtures retain their per-parameter isolation. Coverage ensemble sizes
and all numerical tolerances remain unchanged.

The cut SAMMY parser checks keep their distinct fields in numerical or retained
parser cases. Project writer schema checks join round-trip cases. The retained
VENUS kernel conservation test also keeps the 3,471-point accumulation parity
assertion. The fitted calibration byte/Debug check duplicates the retained file
schema fixture. The missing thermometry API is recorded in
[the acceptance specification](acceptance-specification.md).
The three invalid broadened SAMTRY comparisons are removed; their reference files
remain. Their replacement requires a new scientific decision and is outside
this test consolidation. No claim of validated physics is made for those cases.

## Deleted definitions

| File | Cut function | Assertion destination or audit reason |
|---|---|---|
| `crates/nereids-endf/src/retrieval.rs` | `endf_user_agent_contains_version_and_contact` | Internal string/default duplication; preserve actual offline import and error contracts. |
| `crates/nereids-endf/src/retrieval.rs` | `default_cache_paths_agree_with_retriever_instance` | Internal string/default duplication; preserve actual offline import and error contracts. |
| `crates/nereids-endf/src/resonance.rs` | `u238_single_resonance_has_canonical_za_and_energy` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-endf/src/resonance.rs` | `u238_with_formalism_slbw_returns_slbw` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-endf/src/resonance.rs` | `u238_with_formalism_wide_range_uses_wide_bounds` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-endf/src/resonance.rs` | `single_resonance_param_struct_builds_rm` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-endf/src/resonance.rs` | `hf178_mlbw_two_resonances_returns_two` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-endf/src/resonance.rs` | `synthetic_isotope_uses_caller_za` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-endf/src/resonance.rs` | `synthetic_isotope_multi_puts_all_resonances_in_one_group` | Checks test-fixture constructors against their own fields; production parser tests provide evidence. |
| `crates/nereids-fitting/src/poisson.rs` | `the_score_check_takes_the_products_it_took_one_at_a_time` | Copies the production Fisher projection loop; public Decimal/Fisher regression already checks the result. |
| `crates/nereids-fitting/src/poisson.rs` | `the_score_check_skips_a_direction_whose_singular_value_is_zero` | Copies the production Fisher projection loop; public Decimal/Fisher regression already checks the result. |
| `crates/nereids-fitting/src/poisson.rs` | `the_score_check_keeps_the_nan_of_a_zero_entry_times_a_weight_that_is_not_finite` | Copies the production Fisher projection loop; public Decimal/Fisher regression already checks the result. |
| `crates/endf-mat/src/abundances.rs` | `test_table_size` | Pins a generated table length; adds no lookup correctness evidence. |
| `crates/endf-mat/src/elements.rs` | `test_symbol_roundtrip` | Self-round-trip cannot detect a consistently wrong isotope/MAT table; retain known-value lookups. |
| `crates/endf-mat/src/elements.rs` | `test_table_sizes` | Pins a generated table length; adds no lookup correctness evidence. |
| `crates/endf-mat/src/za.rs` | `test_za_roundtrip` | Self-round-trip cannot detect a consistently wrong isotope/MAT table; retain known-value lookups. |
| `crates/endf-mat/src/mat.rs` | `test_mat_roundtrip` | Self-round-trip cannot detect a consistently wrong isotope/MAT table; retain known-value lookups. |
| `crates/endf-mat/src/mat.rs` | `test_table_size` | Pins a generated table length; adds no lookup correctness evidence. |
| `crates/endf-mat/src/mat.rs` | `test_tendl_table_size` | Pins a generated table length; adds no lookup correctness evidence. |
| `crates/endf-mat/src/mat.rs` | `test_tendl_shared_isotopes_agree_except_es255` | Compares two local generated tables; no independent catalogue oracle. |
| `crates/endf-mat/src/mat.rs` | `test_cendl_table_size` | Pins a generated table length; adds no lookup correctness evidence. |
| `crates/endf-mat/src/mat.rs` | `test_cendl_shared_isotopes_agree_with_endfb` | Compares two local generated tables; no independent catalogue oracle. |
| `crates/nereids-physics/tests/venus_usr_resolution_microbench.rs` | `test_broaden_presorted_bench` | Benchmark repeats equality already checked by regression tests; move to benches, not correctness CI. |
| `crates/nereids-physics/tests/venus_usr_resolution_microbench.rs` | `test_plan_reuse_bench` | Benchmark repeats equality already checked by regression tests; move to benches, not correctness CI. |
| `crates/nereids-physics/tests/venus_usr_resolution_microbench.rs` | `resolution_matrix_apply_microbench` | Benchmark repeats equality already checked by regression tests; move to benches, not correctness CI. |
| `crates/nereids-physics/tests/doppler_validation.rs` | `test_doppler_accepts_valid_grid` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `test_broaden_presorted_bit_exact_on_venus_usr` | Repeated plan/CSR self-comparison; retain one compact public parity test and conservation oracle. |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `resolution_matrix_apply_equivalent_to_plan_apply_on_venus_kernel` | Repeated plan/CSR self-comparison; retain one compact public parity test and conservation oracle. |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `resolution_matrix_apply_equivalent_at_production_grid` | resolution_matrix_is_row_stochastic_on_venus_kernel |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `resolution_matrix_apply_equivalent_across_densities` | Repeated plan/CSR self-comparison; retain one compact public parity test and conservation oracle. |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `resolution_matrix_csr_column_indices_sorted_per_row` | Repeated plan/CSR self-comparison; retain one compact public parity test and conservation oracle. |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `resolution_matrix_grid_mismatch_detected` | Duplicates resolution.rs grid/length public error tests on a larger synthetic kernel. |
| `crates/nereids-physics/tests/venus_usr_resolution.rs` | `resolution_matrix_length_mismatch_detected` | Duplicates resolution.rs grid/length public error tests on a larger synthetic kernel. |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr007_fe56_parse` | test_tr007_fe56_unbroadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr008_ni58_parse` | test_tr008_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr006_ni60_parse` | test_tr006_ni60_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr004_ni60_parse` | test_tr004_ni60_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr015_ni58_parse` | test_tr015_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr016_ni58_parse` | test_tr016_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr029_ni58_parse` | test_tr029_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr030_ni58_parse` | test_tr030_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr047_fe56_parse` | test_tr047_fe56_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr028_pu241_parse` | test_tr028_pu241_unbroadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr012_ni58_parse` | test_tr012_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr022_fe56_parse` | test_tr022_fe56_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr025_fe56_parse` | test_tr025_fe56_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr010_zr_parse` | test_tr010_zr_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr037_ni60_parse` | test_tr037_ni60_unbroadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr040_fe54_parse` | test_tr040_fe54_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr041_ni58_parse` | test_tr041_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr050_co59_endf_parse` | test_tr050_co59_endf_transmission |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr168a_fe56_parse` | test_tr168a_fe56_unbroadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr011_fe54_parse` | test_tr011_fe54_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr067_ni60_parse` | test_tr067_ni60_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr098_u238_parse` | test_tr034_cu_parse |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr098_u238_broadened` | Cut/replace: raa.plt has zero Th_initial; assertion is only mean \|sigma\| < 1.5 b, with no independent prediction. |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr117_ni58_parse` | test_tr117_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr132_al_parse` | test_tr132_al_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr135_si28_parse` | test_tr034_cu_parse |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr135_si28_broadened` | Cut/replace: helper drops negative Deltag and permits 200% mean error; zero cross sections pass for ordinary nonzero references. |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr144_al27_parse` | test_tr144_al27_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr151_ni58_parse` | test_tr151_ni58_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr157_u238_parse` | test_tr034_cu_parse |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr157_u238_broadened` | Cut/replace: helper drops negative Deltag and accepts nearly 100% mean error; this cannot establish the stated broadened physics. |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr162_rh103_parse` | test_tr162_rh103_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr165_pseudo_al_parse` | test_tr165_pseudo_al_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr166_al27_parse` | test_tr166_al27_broadened |
| `crates/nereids-physics/tests/samtry_validation.rs` | `test_tr179_pu240_parse` | test_tr179_pu240_broadened |
| `crates/nereids-physics/src/penetrability.rs` | `test_penetrability_l0` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_penetrability_l1` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_penetrability_l2` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_l0` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_l1` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_phase_shift_l0` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_phase_shift_l1` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_phase_shift_small_rho` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_general_matches_explicit_l2` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_closed_l0` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_closed_l1_continuity` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_closed_l1_exact` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_closed_l2_exact` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_shift_factor_closed_general_matches_explicit_l4` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/penetrability.rs` | `test_general_matches_explicit_l3` | Repeats closed-form branches or compares two production helpers; mpmath Coulomb and SAMMY cross sections are stronger. |
| `crates/nereids-physics/src/slbw.rs` | `test_slbw_capture_peak` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/slbw.rs` | `test_slbw_vs_rm_single_resonance` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/slbw.rs` | `test_mlbw_multi_resonance_positive` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/slbw.rs` | `test_mlbw_total_equals_components` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/ikeda_carpenter.rs` | `energy_law_eval` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/ikeda_carpenter.rs` | `synthesized_table_agrees_with_the_model_it_came_from` | Self-generated table/path or qualitative broadening smoke; retain closed-form detector-bin and variance oracles. |
| `crates/nereids-physics/src/ikeda_carpenter.rs` | `higher_energy_gives_narrower_kernel` | Self-generated table/path or qualitative broadening smoke; retain closed-form detector-bin and variance oracles. |
| `crates/nereids-physics/src/ikeda_carpenter.rs` | `synthesize_builds_valid_ascending_table` | Self-generated table/path or qualitative broadening smoke; retain closed-form detector-bin and variance oracles. |
| `crates/nereids-physics/src/ikeda_carpenter.rs` | `plan_path_matches_direct_path` | Self-generated table/path or qualitative broadening smoke; retain closed-form detector-bin and variance oracles. |
| `crates/nereids-physics/src/ikeda_carpenter.rs` | `burst_and_channel_broaden_further` | Self-generated table/path or qualitative broadening smoke; retain closed-form detector-bin and variance oracles. |
| `crates/nereids-physics/src/auxiliary_grid.rs` | `test_single_point` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/auxiliary_grid.rs` | `test_extension_covers_5sigma` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/auxiliary_grid.rs` | `test_fine_structure_adds_points` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/auxiliary_grid.rs` | `test_fine_structure_skips_dense_grid` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/auxiliary_grid.rs` | `test_fine_structure_data_indices_valid` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/auxiliary_grid.rs` | `test_fine_structure_outside_range_ignored` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/channel.rs` | `test_statistical_weight` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_capture_peak_single_resonance` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_cross_sections_positive` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_u238_full_endf_cross_sections` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_dispatcher_slbw_matches_slbw_module` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_mlbw_single_resonance_matches_slbw` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_grid_matches_per_point_reich_moore` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_grid_matches_per_point_slbw` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/reich_moore.rs` | `test_grid_matches_per_point_u238_full` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/doppler.rs` | `test_doppler_error_display_no_embedded_indentation` | Tests cosmetic spacing only; the cited bug commit does not establish a user failure from double spaces. |
| `crates/nereids-physics/src/doppler.rs` | `test_new_valid_params` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/doppler.rs` | `test_broadening_reduces_peak` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/doppler.rs` | `test_interpolate_nan_energy` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/doppler.rs` | `test_interpolate_below_grid_minimum` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/doppler.rs` | `test_interpolate_duplicate_grid_points` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/doppler.rs` | `test_interpolate_nan_grid_no_panic` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/resolution.rs` | `width_corrected_zero_weight_block_falls_back_to_zero_pivot` | Pins an internal fallback for an unreachable/degenerate state; public constructors reject bad inputs. |
| `crates/nereids-physics/src/resolution.rs` | `interpolated_kernel_is_bitwise_identity_for_identical_blocks` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `interpolated_kernel_nan_energy_clamps_to_lowest_reference` | Pins an internal fallback for an unreachable/degenerate state; public constructors reject bad inputs. |
| `crates/nereids-physics/src/resolution.rs` | `test_support_interp_spectrum_empty_returns_none` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_support_interp_spectrum_out_of_range_returns_none` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_support_broaden_presorted_reference_empty_returns_empty` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_tof_factor_consistency` | Local constant/getter or loose smoke comparison; no independent resolution measurement. |
| `crates/nereids-physics/src/resolution.rs` | `test_resolution_width_scaling` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/resolution.rs` | `test_broadening_reduces_peak` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/resolution.rs` | `test_venus_typical_resolution` | Local constant/getter or loose smoke comparison; no independent resolution measurement. |
| `crates/nereids-physics/src/resolution.rs` | `test_resolution_params_valid` | Local constant/getter or loose smoke comparison; no independent resolution measurement. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_synthetic_uniform` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_synthetic_nonuniform` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_constant_spectrum` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_short_grid` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_single_point_grid` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_exact_equality_target` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `test_broaden_presorted_bit_exact_random_spectrum` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `resolution_matrix_csr_column_indices_sorted_per_row_synthetic` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/resolution.rs` | `resolution_matrix_passthrough_row_compiles_to_identity_entry` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/resolution.rs` | `fwhm_per_w_constant_is_bit_exact` | Pins test helper/storage/bit pattern rather than an independent physical result; compact contract test is sufficient. |
| `crates/nereids-physics/src/flight_time_grid.rs` | `cloned_rows_share_the_immutable_values` | Tests Arc pointer sharing, an internal storage choice; bounded-row numerical regression covers output. |
| `crates/nereids-physics/src/transmission.rs` | `working_grid_layout_matches_across_separate_calls` | Repeated path/shape-only check; preserve real resolution-order regressions and analytic derivatives. |
| `crates/nereids-physics/src/transmission.rs` | `test_transmission_dip_at_resonance` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_forward_model_no_broadening` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_forward_model_with_broadening` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_forward_model_multi_isotope` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_sample_params_valid` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_forward_model_from_base_xs_matches_forward_model` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_broadened_from_base_matches_broadened` | Smoke/self-comparison has no independent oracle or established defect; see retained analytic/SAMMY cases. |
| `crates/nereids-physics/src/transmission.rs` | `test_analytical_derivative_from_base_shape_and_finiteness` | Repeated path/shape-only check; preserve real resolution-order regressions and analytic derivatives. |
| `crates/nereids-physics/src/transmission.rs` | `test_forward_model_from_base_xs_no_resolution_unchanged` | Repeated path/shape-only check; preserve real resolution-order regressions and analytic derivatives. |
| `crates/nereids-physics/src/transmission.rs` | `test_derivative_helper_no_resolution_unchanged` | Repeated path/shape-only check; preserve real resolution-order regressions and analytic derivatives. |
| `crates/nereids-core/src/elements.rs` | `test_element_symbol` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_za_roundtrip` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_natural_abundance` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_natural_isotopes` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_known_isotopes_plutonium` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_known_isotopes_synthetic_element` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_known_isotopes_superset_of_natural` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/elements.rs` | `test_has_endf_evaluation` | Thin re-export/lookup repeats endf-mat coverage; retain isotope parsing and invalid ZA contract. |
| `crates/nereids-core/src/constants.rs` | `test_tof_energy_roundtrip` | Both inverse functions can share the same wrong conversion constant; wavelength anchor is independent. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_quantized_low_counts_none_flagged` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_mad_scale_decides_stage1_threshold` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_mad_term_just_above_poisson_floor_wins` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_poisson_floor_just_above_mad_term_wins` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_edge_to_edge_2px_band_not_flagged_by_design` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_hard_edged_bright_rectangle_corners_only` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/pixels.rs` | `test_detect_hot_pixels_1px_bright_line_flagged_by_design` | Pins the detector heuristic or its declared limitation without an independent labelled-pixel oracle. |
| `crates/nereids-io/src/project.rs` | `test_save_minimal` | test_roundtrip_minimal |
| `crates/nereids-io/src/project.rs` | `test_save_with_results` | test_roundtrip_with_results |
| `crates/nereids-io/src/project.rs` | `test_save_with_intermediate` | test_roundtrip_with_intermediate |
| `crates/nereids-io/src/project.rs` | `test_save_endf_cache` | test_roundtrip_endf_cache |
| `crates/nereids-io/src/project.rs` | `test_save_provenance` | test_roundtrip_provenance |
| `crates/nereids-io/src/project.rs` | `test_save_isotope_config` | `project_isotope_schema_contract`, case `test_roundtrip_isotope_config` |
| `crates/nereids-io/src/project.rs` | `test_save_rois` | test_roundtrip_rois |
| `crates/nereids-io/src/project.rs` | `test_save_beamline_config` | test_roundtrip_minimal |
| `crates/nereids-io/src/project.rs` | `test_embedded_file_size` | Implementation-derived size heuristic; does not verify scientific data preservation. |
| `crates/nereids-io/src/project.rs` | `test_estimate_embedded_size` | Implementation-derived size heuristic; does not verify scientific data preservation. |
| `crates/nereids-io/src/tiff_stack.rs` | `test_glob_match_basic` | Private glob helper cases repeat loader pattern behavior; retain public folder pattern tests. |
| `crates/nereids-io/src/tiff_stack.rs` | `test_glob_match_question_mark` | Private glob helper cases repeat loader pattern behavior; retain public folder pattern tests. |
| `crates/nereids-io/src/tiff_stack.rs` | `test_glob_match_case_insensitive` | Private glob helper cases repeat loader pattern behavior; retain public folder pattern tests. |
| `crates/nereids-io/src/tiff_stack.rs` | `test_glob_match_pattern_longer_than_name` | Private glob helper cases repeat loader pattern behavior; retain public folder pattern tests. |
| `crates/nereids-io/src/tiff_stack.rs` | `test_glob_match_empty_strings` | Private glob helper cases repeat loader pattern behavior; retain public folder pattern tests. |
| `crates/nereids-io/src/tiff_stack.rs` | `test_glob_match_pathological_pattern` | Private glob helper cases repeat loader pattern behavior; retain public folder pattern tests. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `a_crystal_s_temperature_is_read_through_its_lattice` | Self-generated lattice recovery is superseded by independent lattice_thermometry calibration/readout fixture. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `the_fit_is_on_the_finer_grid_of_the_first_pair_both_runs_leave_unchanged` | Replays the implementation halving selection; retain between-node resonance and independent grid-count oracle. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `a_calibrated_pulse_reads_back_from_its_file_bit_for_bit` | Expensive fitted-fixture round-trip repeats pulse_calibration.rs serialization contracts; merge unique fields there. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `exponents_held_at_one_half_move_the_temperature_of_counts_made_with_others` | Pins the bias of a deliberately wrong synthetic model to 2 K/50 deviance; retain as research, not a correctness gate. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `a_temperature_fitted_with_every_pulse_number_keeps_its_error_bar` | Hard-coded uncertainty ratio ceiling 1.3 has no independent Fisher/coverage oracle; other tests check covariance directly. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `a_flight_path_spread_across_the_moderator_face_does_not_move_a_calibrated_temperature` | Parameter-sensitivity study with a fixed 0.2 K bound, not external accuracy evidence or a public API guarantee; retain in research. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `a_map_of_sixteen_alike_patches_is_the_joint_fit_on_the_shared_quantities` | Large map repeats smaller map/joint-fit recovery; move scaling evidence to an on-demand benchmark. |
| `crates/nereids-pipeline/tests/counts_fit.rs` | `a_map_of_sixty_four_patches_recovers_each_one` | Large map repeats smaller map/joint-fit recovery; move scaling evidence to an on-demand benchmark. |
| `crates/nereids-pipeline/tests/open_beam.rs` | `a_smooth_beam_keeps_one_interval_in_most_poisson_draws` | Pins model-selection frequency to 12 of 20 draws without an independent selection law. |
| `crates/nereids-pipeline/tests/reference_simulator.rs` | `repeated_calls_give_identical_counts` | Repeat-call determinism is not an independent count oracle. |
| `apps/gui/src/telemetry.rs` | `test_format_bytes` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/telemetry.rs` | `test_memory_breakdown_empty_state` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/logging.rs` | `compute_log_dir_tail_is_nereids_logs` | Logging detail; no density/temperature result or stable public API contract. |
| `apps/gui/src/logging.rs` | `compute_log_dir_creates_the_directory` | Logging detail; no density/temperature result or stable public API contract. |
| `apps/gui/src/logging.rs` | `compute_log_dir_surfaces_creation_error` | Logging detail; no density/temperature result or stable public API contract. |
| `apps/gui/src/logging.rs` | `log_file_path_uses_dated_filename` | Logging detail; no density/temperature result or stable public API contract. |
| `apps/gui/src/logging.rs` | `current_utc_date_is_yyyy_mm_dd` | Logging detail; no density/temperature result or stable public API contract. |
| `apps/gui/src/logging.rs` | `log_level_hint_mapping_covers_every_level` | Logging detail; no density/temperature result or stable public API contract. |
| `apps/gui/src/file_dialog.rs` | `take_any_is_consume_once` | Trivial internal Option/no-op behavior; retain user-visible dialog outcome regressions. |
| `apps/gui/src/file_dialog.rs` | `dispatch_without_pending_is_noop` | Trivial internal Option/no-op behavior; retain user-visible dialog outcome regressions. |
| `apps/gui/src/pipeline.rs` | `test_stage_ordering` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/pipeline.rs` | `test_stage_order_all_distinct` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/guided/configure.rs` | `failed_keys_collect_failed_entries_only` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/guided/configure.rs` | `failed_keys_include_failed_group_members_and_dedup_across_lists` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/guided/configure.rs` | `isotope_in_selection_matches_entries_and_group_members` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/guided/configure.rs` | `mark_pending_resets_status_and_data_for_entries` | Internal GUI state/format check; no independent result or observed defect is established. |
| `apps/gui/src/guided/configure.rs` | `mark_pending_resets_group_member_status_too` | Internal GUI state/format check; no independent result or observed defect is established. |
| `tests/test_acceptance_thermometry.py` | `test_temperature_within_tolerance` | acceptance-specification.md |
| `tests/test_nereids.py` | `test_parse_isotope_str_various` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_natural_abundance_u235` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_natural_isotopes_iron` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_tof_energy_roundtrip_multiple` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_higher_energy_shorter_tof` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_repr` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_non_negative` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_peak_near_resonance` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_capture_dominates_at_resonance` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_bounded_0_1` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_dip_near_resonance` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_higher_density_lower_transmission` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_broadened_peak_lower` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_broadened_preserves_length` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_broadening_reduces_peak` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_shape_preserved` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_detect_hot_pixels_mad_scale_decides_stage1_threshold` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_bimodal_bright_region_not_flagged` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_bimodal_railed_inside_bright_region_caught` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_railed_blob_fully_caught_fixpoint` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_large_psf_bright_region_not_eroded` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_edge_to_edge_2px_band_not_flagged_by_design` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_nereids.py` | `test_1px_bright_line_flagged_by_design` | Repeats Rust physics/heuristic or shape smoke; keep one binding value/shape/error contract per API. |
| `tests/test_check_public_surface.py` | `test_stub_names_include_public_class_methods` | Direct internal map-policy/name-helper check; no independent scientific oracle or separately established defect. |
| `tests/test_check_public_surface.py` | `test_an_added_name_fails_until_the_map_changes` | Direct internal map-policy/name-helper check; no independent scientific oracle or separately established defect. |
| `tests/test_mcp.py` | `test_iron` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_uranium` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_load_stores_in_registry` | Pins private registry storage; public loaded/not-loaded contracts are sufficient. |
| `tests/test_mcp.py` | `test_loaded_isotope` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_basic` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_basic` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_zero_thickness` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_single_isotope` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |
| `tests/test_mcp.py` | `test_multi_isotope` | Recomputes core lookup/physics through MCP with weak smoke assertions; retain schema, errors and one real route. |

## Merged definitions

| Category | File | Retained test | Merged case labels |
|---|---|---|---|
| c | `crates/nereids-endf/src/parser.rs` | `endf_number_syntax` | `test_parse_endf_float_standard`, `test_parse_endf_float_with_e`, `test_parse_endf_float_negative`, `test_parse_endf_float_spaced_exponent`, `test_parse_endf_int`, `test_parse_endf_int_rejects_non_integral_float` |
| c | `crates/nereids-endf/src/parser.rs` | `checked_count_bounds` | `test_checked_count_negative`, `test_checked_count_upper_bound` |
| c | `crates/nereids-endf/src/parser.rs` | `file2_resolved_range_contract` | `test_bw_negative_l_rejected`, `test_rm_negative_l_rejected`, `test_lru0_nonzero_nls_rejected`, `test_mlbw_nls0_rejected`, `test_mlbw_nrs0_everywhere_rejected`, `test_mlbw_nrs0_plus_resolved_mixed_loads_and_flags`, `test_rm_nls0_rejected`, `test_lru0_nonzero_l1_rejected`, `test_lru0_only_rejected_names_lru0_span`, `test_lru0_plus_resolved_mixed_loads_and_flags_lru0`, `test_bw_n1_nrs_mismatch_rejected` |
| c | `crates/nereids-endf/src/parser.rs` | `file2_unresolved_range_contract` | `test_parse_lrf1_urr_roundtrip`, `test_parse_lrf2_urr_int3_rejected_no_evaluable_ranges`, `test_parse_lrf2_urr_int0_rejected`, `test_lfw1_lrf1_urr_rejected_no_evaluable_ranges`, `test_urr_lrf3_rejected` |
| c | `crates/nereids-endf/src/parser.rs` | `file2_isotope_count_contract` | `test_multi_mat_detection`, `test_parse_endf_rejects_nis_gt_1`, `test_parse_endf_rejects_nis_zero` |
| c | `crates/nereids-endf/src/parser.rs` | `lrf7_particle_pair_contract` | `accepts_pnt_minus_one_on_photon_pair`, `pnt_zero_takes_the_mt_default`, `rejects_undefined_or_fractional_pnt`, `rejects_penetrability_on_photon_pair`, `rejects_penetrating_pair_without_mass`, `accepts_charged_and_rejects_fission_pairs`, `shift_factor_needs_an_open_channel` |
| c | `crates/nereids-endf/src/parser.rs` | `lrf7_channel_contract` | `rejects_unsupported_header_flags`, `finds_photon_channel_by_pair_not_position`, `rejects_missing_or_duplicate_photon_and_entrance_channels`, `rejects_resonance_on_a_penetrating_threshold`, `negative_aj_and_pj_give_negative_parity` |
| c | `crates/nereids-endf/src/parser.rs` | `lrf7_group_background_contract` | `empty_group_keeps_one_filler_line`, `wide_group_reads_two_lines_per_resonance`, `reads_logarithmic_background`, `lbk_zero_adds_no_term`, `rejects_unsupported_or_misplaced_background` |
| b/c | `crates/nereids-core/src/types.rs` | `isotope_domain_contract` | `test_isotope_rejects_z_greater_than_a`, `test_isotope_rejects_zero_mass_number`, `test_isotope_rejects_mass_number_too_large`, `test_isotope_valid`, `test_isotope_neutron` |
| b/c | `crates/nereids-core/src/types.rs` | `isotope_deserialization_contract` | `test_deserialize_rejects_mass_number_too_large`, `test_deserialize_valid_isotope`, `test_deserialize_invalid_isotope_z_greater_than_a`, `test_deserialize_invalid_isotope_zero_mass` |
| c | `crates/nereids-core/src/types.rs` | `sample_component_density_contract` | `test_sample_component_valid`, `test_sample_component_zero_density`, `test_sample_component_rejects_negative_density`, `test_sample_component_rejects_nan_density`, `test_sample_component_rejects_infinite_density` |
| c | `crates/nereids-core/src/types.rs` | `sample_layer_temperature_contract` | `test_sample_layer_valid`, `test_sample_layer_rejects_empty_components`, `test_sample_layer_rejects_nan_temperature`, `test_sample_layer_rejects_infinite_temperature`, `test_sample_layer_rejects_negative_temperature`, `test_sample_layer_zero_temperature_allowed` |
| c | `crates/nereids-core/src/types.rs` | `natural_isotope_group_contract` | `test_natural_group_w`, `test_natural_group_au_monoisotopic`, `test_natural_group_unknown_z` |
| c | `crates/nereids-core/src/types.rs` | `isotope_subset_contract` | `test_subset_group_eu`, `test_subset_group_invalid_a`, `test_subset_group_empty`, `test_subset_group_rejects_duplicate_mass` |
| c | `crates/nereids-core/src/types.rs` | `custom_isotope_group_contract` | `test_custom_group`, `test_custom_group_auto_normalizes`, `test_custom_group_rejects_bad_sum`, `test_custom_group_rejects_negative_ratio`, `test_custom_group_rejects_empty` |
| c | `crates/endf-mat/src/mat.rs` | `endfb_catalogue_contract` | `test_mat_number_known_values`, `test_mat_number_tungsten`, `test_mat_number_tin_expansion`, `test_mat_number_unknown`, `test_has_endf_evaluation`, `test_mat_number_tendl_known_values`, `test_mat_number_tendl_es255_mismatch`, `test_mat_number_cendl_known_values`, `test_mat_number_cendl_br_absent` |
| c | `crates/endf-mat/src/abundances.rs` | `natural_abundance_contract` | `test_natural_abundance_synthetic`, `test_natural_abundance_unknown`, `test_natural_isotopes_iron`, `test_natural_isotopes_tin`, `test_natural_isotopes_tungsten`, `test_natural_isotopes_synthetic`, `test_natural_isotopes_mono_isotopic`, `test_table_sorted` |
| c | `crates/nereids-io/src/pixels.rs` | `chunked_dead_pixel_contract` | `test_detect_dead_pixels_chunked_catches_intermittent`, `test_detect_dead_pixels_chunked_low_count_alive_not_flagged`, `test_detect_dead_pixels_chunked_empty_slice_err`, `test_detect_dead_pixels_chunked_empty_tof_chunk_err`, `test_detect_dead_pixels_chunked_spatial_mismatch_err`, `test_detect_dead_pixels_chunked_nan_err`, `test_detect_dead_pixels_chunked_ragged_n_tof_ok` |
| c | `crates/nereids-io/src/pixels.rs` | `hot_pixel_shape_contract` | `test_detect_hot_pixels_catches_railed`, `test_detect_hot_pixels_low_count_alive_not_flagged`, `test_detect_hot_pixels_uniform_image_poisson_floor_path`, `test_detect_hot_pixels_majority_dead_live_not_flagged`, `test_detect_hot_pixels_all_dead_all_false`, `test_detect_hot_pixels_bimodal_bright_region_not_flagged`, `test_detect_hot_pixels_railed_inside_bright_region_caught`, `test_detect_hot_pixels_railed_column_segment_caught`, `test_detect_hot_pixels_2x2_railed_cluster_fully_caught`, `test_detect_hot_pixels_3x3_railed_blob_fully_caught`, `test_detect_hot_pixels_2px_wide_railed_column_fully_caught`, `test_detect_hot_pixels_2px_band_one_end_on_detector_fully_caught`, `test_detect_hot_pixels_full_railed_column_caught`, `test_detect_hot_pixels_large_psf_bright_region_not_eroded`, `test_detect_hot_pixels_isolated_live_pixel_keeps_global_verdict`, `test_detect_hot_pixels_empty_tof_err`, `test_detect_hot_pixels_nan_err`, `test_detect_hot_pixels_bad_k_err` |
| c | `crates/nereids-io/src/pixels.rs` | `bad_pixel_union_contract` | `test_detect_bad_pixels_union`, `test_detect_bad_pixels_spatial_mismatch_err`, `test_detect_bad_pixels_ragged_n_tof_ok`, `test_detect_bad_pixels_hot_k_mad_none_is_dead_only`, `test_detect_bad_pixels_bad_k_err`, `test_detect_bad_pixels_empty_tof_err`, `test_detect_bad_pixels_nan_err` |
| c | `crates/nereids-io/src/spectrum.rs` | `spectrum_text_contract` | `test_parse_single_column`, `test_parse_two_column_csv`, `test_parse_whitespace_separated`, `test_parse_comments_and_header`, `test_parse_tab_separated`, `test_parse_empty_lines_ignored`, `test_parse_too_few_values`, `test_parse_non_finite_value`, `test_parse_unparseable_after_data`, `test_parse_spectrum_file_not_found` |
| c | `crates/nereids-io/src/spectrum.rs` | `spectrum_frame_count_contract` | `test_validate_frame_count_edges`, `test_validate_frame_count_centers` |
| c | `crates/nereids-io/src/spectrum.rs` | `spectrum_monotonicity_contract` | `test_validate_monotonic_ok`, `test_validate_monotonic_equal`, `test_validate_monotonic_decreasing`, `test_validate_monotonic_nan` |
| c | `crates/nereids-io/src/spectrum.rs` | `tof_sidecar_contract` | `test_sidecar_evidence_shaped_edges`, `test_sidecar_three_rows_exact_edges`, `test_sidecar_header_row_tolerated`, `test_sidecar_frame_count_validation`, `test_sidecar_non_monotonic_rejected`, `test_sidecar_nan_rejected`, `test_sidecar_single_row_rejected`, `test_sidecar_negative_first_start_rejected`, `test_sidecar_shutter_segments_last_width_extrapolation`, `test_sidecar_missing_file` |
| b/c | `crates/nereids-io/src/tof.rs` | `uniform_tof_edges_contract` | `test_linspace_tof_edges`, `test_linspace_tof_edges_rejects_inf`, `test_linspace_tof_edges_rejects_nan`, `test_linspace_tof_edges_rejects_zero_bins`, `test_linspace_tof_edges_rejects_reversed_range`, `test_linspace_tof_edges_rejects_negative` |
| b | `crates/nereids-io/src/tof.rs` | `tof_edge_conversion_rejects_non_finite_inputs` | `test_tof_edges_to_energy_rejects_nan_flight_path`, `test_tof_edges_to_energy_rejects_nan_inf_edges` |
| c | `crates/nereids-io/src/rebin.rs` | `rebin_counts_contract` | `counts_factor_one_is_identity`, `counts_factor_ge_nbins_single_bin`, `counts_empty_array`, `counts_factor_zero_returns_clone`, `counts_nan_propagation` |
| c | `crates/nereids-io/src/rebin.rs` | `rebin_edges_contract` | `edges_even_division`, `edges_remainder`, `edges_factor_one`, `edges_factor_zero_returns_clone` |
| c | `crates/nereids-io/src/tiff_stack.rs` | `tiff_folder_selection_contract` | `test_load_tiff_folder_no_pattern`, `test_load_tiff_folder_with_pattern`, `test_load_tiff_folder_custom_pattern`, `test_load_tiff_folder_no_matching_files`, `test_load_tiff_folder_case_insensitive`, `test_load_tiff_folder_empty_directory`, `test_load_tiff_folder_not_a_directory`, `test_load_tiff_folder_dimension_mismatch`, `test_load_tiff_folder_missing_dir_file_not_found`, `test_load_tiff_folder_rejects_multi_frame` |
| c | `crates/nereids-io/src/tiff_stack.rs` | `tiff_auto_route_contract` | `test_load_tiff_auto_file`, `test_load_tiff_auto_directory`, `test_load_tiff_auto_nonexistent`, `test_load_tiff_auto_chunked_directory` |
| c | `crates/nereids-io/src/tiff_stack.rs` | `tiff_pixel_policy_contract` | `test_pixel_policy_reject_negative_i16`, `test_pixel_policy_clip_to_zero`, `test_pixel_policy_allow_negative`, `test_pixel_policy_reject_nan_f32`, `test_pixel_policy_clip_still_rejects_nan`, `test_pixel_policy_allow_nan_and_negative`, `test_pixel_policy_multi_frame_stack`, `test_pixel_policy_clip_counts_accumulate_across_chunks` |
| c | `crates/nereids-io/src/tiff_stack.rs` | `tiff_chunk_layout_contract` | `test_chunked_two_chunks_summed`, `test_chunked_sum_opt_out`, `test_chunked_single_chunk_matches_legacy`, `test_chunked_ragged_counts_error`, `test_chunked_differing_frame_sets_error`, `test_chunked_mixed_prefixes_legacy`, `test_chunked_duplicate_frame_error`, `test_chunked_ragged_opt_out_loads_concatenation`, `test_chunked_duplicate_opt_out_loads_concatenation`, `test_chunked_numeric_frame_order`, `test_chunked_cross_chunk_dimension_mismatch`, `test_chunked_three_chunks`, `test_chunked_pattern_selects_one_chunk` |
| c | `crates/nereids-io/src/nexus.rs` | `nexus_histogram_axis_contract` | `test_load_nexus_histogram_zero_sibling_axes_rejected`, `test_load_nexus_histogram_rejects_non_monotonic_tof`, `test_load_nexus_histogram_rejects_non_positive_tof`, `test_load_nexus_histogram_rejects_trailing_infinite_tof`, `test_read_tof_axis_rejects_single_nan_or_inf_edge` |
| c | `crates/nereids-io/src/nexus.rs` | `nexus_histogram_mask_contract` | `test_load_nexus_histogram_rejects_mismatched_dead_mask`, `test_load_nexus_histogram_accepts_matching_dead_mask`, `test_load_nexus_histogram_absent_dead_mask_is_none`, `test_load_nexus_histogram_rejects_present_but_invalid_dead_mask` |
| b | `crates/nereids-io/src/nexus.rs` | `nexus_histogram_unit_regression` | `test_load_nexus_histogram_units_ns_explicit`, `test_load_nexus_histogram_units_us_no_rescale`, `test_load_nexus_histogram_units_seconds`, `test_load_nexus_histogram_units_unknown_rejected`, `test_load_nexus_histogram_units_missing_legacy_ns` |
| b | `crates/nereids-io/src/nexus.rs` | `nexus_event_unit_regression` | `test_load_nexus_events_units_us_no_rescale`, `test_load_nexus_events_units_ns_explicit`, `test_load_nexus_events_units_unknown_rejected` |
| b | `crates/nereids-io/src/nexus.rs` | `nexus_multi_angle_regression` | `test_load_nexus_histogram_single_angle`, `test_load_nexus_histogram_multi_angle_errors_by_default`, `test_load_nexus_histogram_multi_angle_sum_mode`, `test_load_nexus_histogram_multi_angle_select_mode`, `test_load_nexus_histogram_single_angle_mode_parity`, `test_load_nexus_histogram_zero_angles_rejected` |
| c | `crates/nereids-io/src/project.rs` | `project_temperature_schema_contract` | `test_save_temperature_map_present`, `test_save_temperature_map_absent`, `test_roundtrip_temperature_uncertainty_map`, `test_load_old_project_without_temperature_uncertainty` |
| c | `crates/nereids-io/src/project.rs` | `project_embedded_data_contract` | `test_roundtrip_embedded_sample_only`, `test_roundtrip_embedded_full`, `test_roundtrip_embedded_preserves_links`, `test_linked_mode_no_embedded_group`, `test_embedded_missing_group_errors`, `test_embedded_wrong_dimensionality_errors` |
| c | `crates/nereids-io/src/project.rs` | `project_version_contract` | `test_load_missing_version`, `test_load_future_version` |
| c | `crates/nereids-io/src/project.rs` | `project_detected_mask_contract` | `test_roundtrip_detected_dead_pixels_independent_of_declared`, `test_load_without_detected_dataset_is_declared_only`, `test_detected_dead_pixels_future_format_version_ignored` |
| c | `crates/nereids-io/src/daslogs.rs` | `run_health_contract` | `test_pause_fraction_basic`, `test_absent_pause_pv_is_none`, `test_single_entry_holds_whole_window`, `test_beam_dip_fraction_and_median`, `test_length_mismatch_errors`, `test_non_ascending_time_errors`, `test_duration_fallback_and_zero_window`, `test_missing_daslogs_group_all_none`, `test_nonpositive_duration_errors`, `test_zero_median_power_dip_is_none`, `test_negative_power_errors_negative_pause_allowed`, `test_empty_pv_is_none_other_pv_survives`, `test_invalid_dip_fraction_rejected` |
| c | `crates/nereids-physics/src/doppler.rs` | `doppler_parameter_domain_contract` | `test_new_negative_temperature_rejected`, `test_new_nan_temperature_rejected`, `test_new_infinity_temperature_rejected`, `test_new_negative_awr_rejected`, `test_new_zero_awr_rejected`, `test_new_nan_awr_rejected` |
| b | `crates/nereids-physics/tests/doppler_validation.rs` | `doppler_rejects_invalid_energy_grids` | `test_doppler_rejects_nan_energy`, `test_doppler_rejects_negative_energy`, `test_doppler_rejects_zero_energy`, `test_doppler_rejects_positive_infinity_energy`, `test_doppler_rejects_unsorted_energies`, `test_doppler_rejects_duplicate_energies` |
| b | `crates/nereids-physics/tests/doppler_validation.rs` | `doppler_derivative_rejects_invalid_energy_grids` | `test_doppler_with_derivative_inherits_validation_nan`, `test_doppler_with_derivative_inherits_validation_unsorted` |
| c | `crates/nereids-physics/src/resolution.rs` | `resolution_parameter_domain_contract` | `test_resolution_params_rejects_zero_flight_path`, `test_resolution_params_rejects_negative_flight_path`, `test_resolution_params_rejects_nan_flight_path`, `test_resolution_params_rejects_negative_delta_t`, `test_resolution_params_rejects_nan_delta_t`, `test_resolution_params_rejects_negative_delta_l`, `test_resolution_params_rejects_inf_delta_l`, `test_resolution_params_rejects_negative_delta_e`, `test_resolution_params_rejects_nan_delta_e`, `test_resolution_params_accepts_zero_delta_e` |
| c | `crates/nereids-physics/src/resolution.rs` | `resolution_plan_entry_point_contract` | `test_apply_resolution_with_plan_tabulated_matches_non_plan_path`, `test_apply_resolution_with_plan_gaussian_returns_none_plan_and_matches`, `test_apply_resolution_with_plan_rejects_same_length_different_grid`, `test_apply_resolution_with_plan_rejects_length_mismatch`, `test_build_resolution_plan_rejects_unsorted_energies_for_gaussian` |
| c | `crates/nereids-physics/src/resolution.rs` | `resolution_matrix_input_contract` | `resolution_matrix_grid_and_length_mismatch_synthetic`, `resolution_matrix_empty_plan`, `resolution_matrix_nonfinite_contract`, `resolution_matrix_large_finite_contract` |
| c | `crates/nereids-physics/src/auxiliary_grid.rs` | `auxiliary_grid_input_contract` | `test_empty_grid`, `test_no_resolution_identity`, `test_data_indices_roundtrip`, `test_grid_is_sorted`, `test_grid_all_positive` |
| c | `crates/nereids-physics/tests/flight_time_grid.rs` | `flight_time_grid_input_contract` | `no_flight_time_outside_the_range_reaches_a_bin`, `a_grid_spanning_two_timing_offsets_covers_every_one_between`, `an_unfolded_pulse_reaches_the_bins_just_inside_both_ends`, `windows_the_synthesis_grid_does_not_cover_are_refused`, `invalid_windows_and_unaffordable_grids_are_refused`, `a_neutron_arrives_between_its_delays_but_for_a_negligible_chance`, `pulses_whose_arrival_can_fall_with_flight_time_are_refused`, `a_falling_beta_without_storage_is_accepted` |
| c | `crates/nereids-physics/tests/tabulated_detector_bins.rs` | `tabulated_detector_bin_input_contract` | `tabulated_bins_reject_invalid_physical_inputs`, `tabulated_bins_support_delta_kernel_and_reject_invalid_flight_path` |
| c | `crates/nereids-fitting/src/parameters.rs` | `parameter_bounds_contract` | `test_parameter_set_free_values`, `test_set_free_values_with_clamping` |
| c | `crates/nereids-pipeline/src/pulse_calibration.rs` | `pulse_calibration_file_contract` | `a_calibration_file_records_the_ranges_its_foil_left_out`, `a_calibration_reads_back_from_its_file_bit_for_bit`, `files_that_are_not_such_a_calibration_are_refused`, `the_file_is_format_version_6_byte_for_byte` |
| c | `crates/nereids-endf/src/sammy.rs` | `sammy_resolution_card_contract` | `test_sammy_to_nereids_resolution_conversion`, `test_sammy_to_nereids_resolution_zero_params` |
| c | `crates/nereids-endf/src/sammy.rs` | `sammy_observation_type_contract` | `test_capture_observation_type_rejected`, `test_dirac_observation_type_rejected` |
| c | `crates/nereids-endf/src/retrieval.rs` | `local_endf_install_contract` | `install_local_endf_accepts_raw_endf_with_matching_isotope`, `install_local_endf_accepts_zip_archive`, `install_local_endf_accepts_extensionless_zip_via_magic_bytes`, `install_local_endf_rejects_isotope_mismatch` |
| c | `crates/nereids-endf/src/resonance.rs` | `scattering_radius_contract` | `test_tab1_clamping`, `test_scattering_radius_at_constant`, `test_scattering_radius_at_energy_dependent` |
| c | `crates/nereids-endf/src/parser.rs` | `lrf7_evaluation_read_contract` | `parses_endf_b_viii_1_lrf7_evaluations`, `parses_sr88_backgrounds`, `parses_cu63_shift_and_boundary`, `parses_fe57_inelastic_pair` |
| c | `crates/nereids-endf/src/parser.rs` | `file32_covariance_contract` | `test_file32_covariance_of_the_resonances_in_a_window`, `test_file32_forms_not_read_are_refused` |
| c | `crates/endf-mat/src/mat.rs` | `known_isotopes_contract` | `test_known_isotopes_plutonium`, `test_known_isotopes_technetium`, `test_known_isotopes_iron`, `test_known_isotopes_unknown`, `test_known_isotopes_superset_of_natural`, `test_known_isotopes_cendl_ba`, `test_known_isotopes_cendl_hf` |
| c | `crates/endf-mat/src/mat.rs` | `mat_reverse_lookup_contract` | `test_isotope_from_mat`, `test_isotope_from_mat_unknown` |
| c | `crates/nereids-core/src/validation.rs` | `count_values_contract` | `empty_is_ok`, `all_finite_non_negative_is_ok`, `rejects_negative_with_index`, `rejects_nan_negative_does_not_bypass`, `rejects_positive_and_negative_infinity`, `reports_first_offender_only` |
| c | `crates/nereids-physics/tests/ic_causal_response.rs` | `ic_detector_parameter_contract` | `probe_outside_synthesis_range_rejects_nonphysical_beta_law`, `invalid_detector_edges_fail_instead_of_being_reordered`, `a_gaussian_burst_is_refused_in_detector_time`, `singular_inverse_lambda_laws_are_rejected`, `non_finite_rate_parameters_return_visible_nan`, `singular_exp_milli_ev_r_law_is_rejected`, `invalid_triangles_and_vanishing_rates_are_refused_in_detector_time` |
| c | `crates/nereids-physics/src/transmission.rs` | `sample_temperature_contract` | `test_sample_params_rejects_negative_temperature`, `test_sample_params_rejects_nan_temperature`, `test_sample_params_rejects_infinite_temperature`, `test_sample_params_rejects_neg_infinite_temperature` |
| c | `crates/nereids-physics/src/resolution.rs` | `tabulated_support_contract` | `test_tabulated_kernel_support_uses_nearest_outside_grid`, `test_tabulated_kernel_support_returns_zero_for_invalid_energy`, `test_tabulated_kernel_support_ignores_zero_weight_entries` |
| c | `crates/nereids-physics/src/resolution.rs` | `tabulated_plan_input_contract` | `test_unsorted_energies_returns_error`, `test_length_mismatch_returns_error`, `test_plan_passthrough_cases`, `test_plan_rejects_unsorted_energies`, `test_plan_apply_is_nan_safe_at_degenerate_bracket`, `test_plan_apply_exact_match_frac_plus_zero_propagates_nan` |
| c | `crates/nereids-io/src/project.rs` | `project_fit_result_contract` | `test_roundtrip_single_fit`, `test_roundtrip_baseline_fields`, `test_malformed_baseline_fails_closed`, `test_roundtrip_no_single_fit` |
| c | `crates/nereids-io/src/project.rs` | `project_isotope_schema_contract` | `test_roundtrip_isotope_config`, `test_roundtrip_empty_isotopes`, `test_roundtrip_isotope_groups` |
| c | `crates/nereids-io/src/runlog.rs` | `run_log_step_contract` | `step_semantics_pause_transition_log`, `last_value_persists_to_duration_and_pre_log_time_excluded`, `adjacent_matching_segments_merge`, `nan_values_never_match_and_bounds_validate`, `corrupt_reconnect_record_dropped_and_counted`, `final_pulse_survives_f32_duration_quantization` |
| c | `crates/nereids-io/src/nexus.rs` | `bank_input_contract` | `non_finite_pulse_time_fails_loud`, `orphan_head_events_fail_loud`, `malformed_inputs_error` |
| c | `crates/nereids-io/src/nexus.rs` | `event_histogram_contract` | `test_histogram_known_events`, `test_filter_out_of_range_events`, `test_empty_events`, `test_nan_xy_coords_dropped` |
| c | `crates/nereids-pipeline/src/pulse_calibration.rs` | `pulse_calibration_provenance_contract` | `a_calibration_keeps_every_fitted_number_with_its_unbounded_uncertainty`, `a_calibration_carries_its_line_span_exactly_when_it_fits_a_number`, `a_calibration_carries_a_fitted_r_high_and_detector_tail`, `a_first_hit_calibration_retains_its_observation_law` |
| c | `crates/nereids-pipeline/src/pulse_calibration.rs` | `pulse_calibration_fit_acceptance_contract` | `a_calibration_without_lines_or_with_a_singular_block_is_refused`, `an_unconverged_fit_is_refused_with_the_rule_that_ended_it`, `a_foil_whose_density_or_temperature_is_not_measured_is_refused`, `first_hit_provenance_cannot_carry_an_estimated_sample_dispersion` |
| c | `crates/nereids-pipeline/src/pulse_calibration.rs` | `foil_transfer_contract` | `a_transfer_compares_every_number_both_foils_fitted`, `a_transfer_needs_another_foil_with_the_same_pulse_model`, `only_a_transfer_that_passes_is_recorded_and_read_back` |
| c | `apps/gui/src/project.rs` | `project_mask_restore_contract` | `test_save_restore_refit_active_mask_without_raw_stacks`, `test_save_restore_refit_active_mask_with_raw_stacks`, `test_restore_with_raw_stacks_warns_on_detection_drift_keeps_saved_mask`, `test_restore_mismatched_mask_pair_drop_notice_survives_provenance_replacement` |
| c | `apps/gui/src/state.rs` | `detected_mask_state_contract` | `test_set_detected_dead_pixels_no_accumulation_across_runs`, `test_set_detected_dead_pixels_failure_keeps_declared_only`, `test_set_detected_dead_pixels_dim_mismatch_uses_detected_and_returns_notice` |
| c | `crates/nereids-fitting/src/poisson.rs` | `poisson_model_input_contract` | `inputs_that_are_not_counts_for_this_model_are_refused`, `a_jacobian_of_the_wrong_shape_is_refused`, `inverted_or_nan_bounds_are_refused` |
| c | `crates/nereids-fitting/src/poisson.rs` | `poisson_prior_contract` | `priors_that_are_not_measurements_of_one_free_parameter_are_refused`, `covariances_that_are_not_symmetric_and_well_conditioned_are_refused` |
| c | `crates/nereids-fitting/src/poisson.rs` | `poisson_stop_diagnostic_contract` | `a_fit_stopped_at_a_jump_of_the_counts_names_the_quantity_that_jumps`, `a_model_that_changes_its_counts_at_the_same_parameters_is_reported`, `a_start_with_a_zero_prediction_is_not_converged`, `a_non_finite_slope_ends_the_fit_unconverged`, `a_fit_whose_step_cannot_lower_the_deviance_is_not_converged`, `a_fit_stopped_at_its_step_limit_names_the_parameters_it_was_moving`, `a_fit_counts_the_trial_steps_it_rejected_by_the_reason` |
| c | `crates/nereids-physics/src/slbw.rs` | `slbw_for_range_panics_on_invalid_energy` | `slbw_for_range_panics_on_zero_energy`, `slbw_for_range_panics_on_negative_energy`, `slbw_for_range_panics_on_nan_energy`, `slbw_for_range_panics_on_infinite_energy` |
| c | `crates/nereids-physics/src/reich_moore.rs` | `cross_sections_at_energy_panics_on_invalid_energy` | `cross_sections_at_energy_panics_on_nan`, `cross_sections_at_energy_panics_on_infinity`, `cross_sections_at_energy_panics_on_zero`, `cross_sections_at_energy_panics_on_negative` |
| c | `crates/nereids-physics/src/reich_moore.rs` | `cross_sections_on_grid_panics_on_invalid_energy` | `cross_sections_on_grid_panics_on_nan`, `cross_sections_on_grid_panics_on_infinity`, `cross_sections_on_grid_panics_on_zero`, `cross_sections_on_grid_panics_on_negative` |

## Validation

- `cargo fmt --all` and workspace clippy pass.
- Rustdoc builds with warnings denied; workspace examples compile.
- All 278 Python/MCP cases pass in the rebuilt `mcp` environment.
- The final local report counts 985 executed cases with zero skips; the ten
  additional Linux GUI cases bring the Ubuntu expectation to 995.
- Actionlint passes for all six workflows.
- Removing the budget guard makes its boundary regression fail.
- The source comparison finds unchanged production declarations and retains
  every assertion token from the 862 retained Rust tests in changed files.
- The complete Rust suite passes: 707 cases, including ignored cases and 14
  documentation tests, with no failures or ignored cases.
- The first local wrapper was edited while its Rust subprocess ran. Bash then
  resumed at an invalid file offset and stopped after Rust. The Python and
  executed-count commands were run separately to finish validation. The final
  wrapper passes Bash syntax checks and ShellCheck. Ubuntu CI runs one immutable
  copy of the wrapper; its result is recorded in the PR.
