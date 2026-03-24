# History Summary

- Generated at: 2026-03-15T03:22:27-05:00
- Historical files indexed: 332
- Historical config/model records: 691
- Experiment families seen: {"amp_focus": 12, "darkgrey_3zone_titerwcwqdistqhc_3mon_newmodel_newbounds": 1, "darkgrey_3zone_titerwcwqdistqhc_first3months": 1, "darkgrey_3zone_titerwcwqdistqhc_first3months_newmodel": 1, "darkgrey_3zone_titerwcwqdistqhc_fullyear_failed": 1, "darkgrey_3zone_titerwcwqdistqhc_fullyear_failed2": 1, "darkgrey_3zone_titerwcwqdistqhc_fullyear_failed3": 1, "darkgrey_3zone_titerwcwqdistqhc_fullyear_final_pynb": 1, "darkgrey_3zone_titerwcwqdistqhc_fullyear_reportready": 1, "darkgrey_3zone_titerwcwqdistqhc_fullyear_reportready_aligned_pynb": 1, "darkgrey_3zone_titerwcwqdistqhc_leastsq": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel2": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel2_leastsq": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel3": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel3_powell": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel4_diffev": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel4_powell": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel_diffev": 1, "darkgrey_3zone_titerwcwqdistqhc_newmodel_leastsq": 1, "darkgrey_3zone_titerwqdistqhc_fullyear": 1, "darkgrey_poc_demo_01": 1, "darkgrey_poc_demo_01_realdata": 1, "darkgrey_poc_demo_01_realdata_jan-march": 1, "darkgrey_poc_demo_01_realdata_te": 1, "darkgrey_poc_demo_02": 1, "darkgrey_poc_demo_03": 1, "darkgrey_poc_demo_03_realdata": 1, "darkgrey_poc_demo_04": 1, "darkgrey_titeqdistqhc_fullyear": 1, "darkgrey_titeqdistqhc_fullyear_reportready": 1, "darkgrey_titeqdistqhc_heating_janmar_5min": 1, "darkgrey_titeqgain_3mo_1mintimestep": 1, "darkgrey_titeqgain_3mo_5min": 1, "darkgrey_titeqgain_cooling": 1, "darkgrey_titeqgain_fullyear": 1, "darkgrey_titeqgainsqhc_fullyear_reportready": 1, "darkgrey_titeqgainsqhc_heating_janmar_5min": 1, "darkgrey_titeqgainsqhc_heating_janmar_5min_dt300_fixed": 1, "darkgrey_titeqgainsqhc_heating_janmar_dt300_controller_fix": 1, "darkgrey_titeqgainsqhc_heating_janmar_dt300_diagnostic_stable": 1, "darkgrey_titeqgainsqhc_heating_janmar_dt300_sol_lag_vent_hvac": 1, "darkgrey_titeqgainsqhc_heating_janmar_dt300_sol_lag_vent_nohvac": 1, "darkgrey_titeqhcgain_fullyear_a2_modesplit": 1, "darkgrey_titeqsolar": 1, "darkgrey_titeqsolar_clean": 1, "darkgrey_titeqsolar_test": 1, "darkgrey_titeqwinqwall": 1, "demo_01_tite_realdata_ready": 1, "experiments": 60, "final": 2, "final_experiment": 6, "final_experiment_-_amp_focus_side_run": 1, "final_experiment_-_staged_multistart_identifiability_constrained": 1, "final_experiment_staged_multistart_identifiability_constrained": 2, "final_final_experiment": 1, "final_notebook": 1, "ghi_solar_baseline_ghi_trial171_from_ida_template_standalone_365days": 1, "ghi_solar_baseline_trial171_single_solar_gain_365days": 1, "grand_moonshot": 25, "meta_runs_v2": 27, "moonshot": 72, "moonshot_aggressive": 24, "nextsteps_staged_multistart_identifiability": 1, "nextsteps_staged_multistart_identifiability_5-state": 1, "nextsteps_staged_multistart_identifiability_6-state": 1, "nextsteps_staged_multistart_identifiability_6-state_lag": 1, "nextsteps_staged_multistart_identifiability_constrained_polished_20260306_171807": 1, "nextsteps_staged_multistart_identifiability_republished": 1, "post_grand_moonshot_confirmation": 40, "results_pdf": 1, "runner_aligned_trial171_repro": 1}
- Model counts: {"A_5state": 92, "B_6state": 188, "C_6state_lag": 411}

## Combined Multihorizon Canonical Memory

- Primary combined rows: 1393
- Primary combined final rows: 696
- Primary combined successful replay rows: 691
- Primary combined source families: {"amp_focus": 73, "grand_moonshot": 192, "moonshot": 480, "moonshot_aggressive": 192, "post_grand_moonshot_confirmation": 456}
- Primary metric coverage: {"rmse_full_replay": 691, "rmse_test_14d": 665, "rmse_test_30d": 665, "rmse_test_365d": 0, "rmse_test_90d": 665}

## Best Historical Configs

```
               experiment_family                         config_name   model_name  best_rmse_test  best_abs_corr_qsolar  best_day_amp_ratio_error  admissible
post_grand_moonshot_confirmation                   rescue_c_with_qbg C_6state_lag        0.341206              0.327323                  0.152189        True
post_grand_moonshot_confirmation           rescue_c_q0_tight_qbg_off C_6state_lag        0.351676              0.213153                  0.535380        True
post_grand_moonshot_confirmation           rescue_c_q0_tight_qbg_off C_6state_lag        0.359438              0.255401                  0.626994        True
post_grand_moonshot_confirmation           rescue_c_q0_tight_qbg_off C_6state_lag        0.360660              0.289797                  0.311829        True
post_grand_moonshot_confirmation           rescue_c_q0_tight_qbg_off C_6state_lag        0.375210              0.203646                  0.345212        True
post_grand_moonshot_confirmation zoom1_confirm_c_locked_high_airfrac C_6state_lag        0.377587              0.362330                  0.293268        True
post_grand_moonshot_confirmation            rescue_c_unlock_oa_local C_6state_lag        0.381241              0.298829                  0.296640        True
post_grand_moonshot_confirmation   zoom3_confirm_c_locked_bias_tight C_6state_lag        0.384498              0.292024                  0.462833        True
post_grand_moonshot_confirmation           rescue_c_q0_tight_qbg_off C_6state_lag        0.385860              0.292348                  0.427797        True
post_grand_moonshot_confirmation zoom1_confirm_c_locked_high_airfrac C_6state_lag        0.387753              0.363815                  0.285494        True
post_grand_moonshot_confirmation   zoom3_confirm_c_locked_bias_tight C_6state_lag        0.389987              0.287321                  0.482440        True
post_grand_moonshot_confirmation           rescue_c_q0_tight_qbg_off C_6state_lag        0.391266              0.520536                  0.107490        True
```

## Hypothesis Tags

```
      hypothesis_tag  n_config_records  best_rmse_test  best_abs_corr_qsolar
        c_6state_lag               435        0.341206              0.000406
        confirmation               225        0.341206              0.000406
         oa_unlocked               559        0.341206              0.000406
            q_bg_air                14        0.341206              0.220131
          qint_split               643        0.341206              0.000406
              rescue                45        0.341206              0.000406
         solar_split               667        0.341206              0.000406
          local_zoom                75        0.351676              0.161858
            ablation                68        0.400007              0.157820
           oa_locked               132        0.720182              0.085168
               split                94        0.755246              0.101817
            b_6state               188        1.331022              0.031577
             control                84        1.331022              0.031577
           nonlinear                36        2.281876              0.031577
           solar_lag                24        2.320494                   NaN
     nonlinear_solar                24        2.655227              0.243059
            a_5state                92        3.393596                   NaN
infiltration_scaling                 0             NaN                   NaN
          oa_scaling                 0             NaN                   NaN
```
