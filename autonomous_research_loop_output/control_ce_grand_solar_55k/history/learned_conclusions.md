# Learned Conclusions

- Generated at: 2026-03-15T07:08:53-05:00
- Best historical RMSE test: n/a
- Best historical multihorizon score: 0.0143
- Best historical long/full replay RMSE proxy: 0.8903
- Alive families: C_6state_lag, B_6state
- Dead families: A_5state

## Confirmed Findings

- A_5state is effectively ruled out as a lead family relative to the current best directions.
- C_6state_lag with explicit solar and internal gain partitioning remains the strongest multi-horizon physics-direction family.
- Some low-RMSE local winners collapse under long-horizon replay, so the loop should not optimize only for the original test window.
- Historically strong C_6state_lag split-gain candidates cluster in a high-storage corner with elevated Ci and Cm.
- Leading split-gain C solutions prefer relatively low Rmi/Rsm once gains are routed explicitly.
- The leading C split-gain solutions favor low-to-moderate tau_solar_h rather than extremely slow solar delivery.

## Weak Or Falsified Directions

- OA lock vs unlock is not decisively separated by the current historical evidence alone.
- Nonlinear solar mapping has been explored historically but has not been the main multi-horizon breakthrough so far.

## Likely Remaining Bottlenecks

- missing_structure_for_long_horizon_generalization
- measurement_or_input_alignment
- sensor_or_measurement_lag
- input_timing_misalignment
- hvac_control_lag_or_hysteresis
- remaining_gain_routing_misspecification
- practical_error_floor_with_current_signals
