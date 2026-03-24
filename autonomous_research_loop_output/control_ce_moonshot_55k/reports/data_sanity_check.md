# Data Sanity Check

- Generated at: 2026-03-14T11:55:28-05:00
- Rows: 10081
- Duplicate index rows: 0
- Missing numeric cells: 0
- dt consistent: True
- dt unique minutes: ['5.000000']
- Train rows: 7057
- Test rows: 3024
- Train days available: 24.50347222222222
- Test days available: 10.5
- Window availability: {"14d": {"test": false, "train": true}, "30d": {"test": false, "train": false}, "365d": {"test": false, "train": false}, "90d": {"test": false, "train": false}}
- Parameter columns available: ["Ce", "Ci", "Cm", "Cs", "Cw", "Ki_ctrl", "Kp_ctrl", "Rea", "Res", "Rie", "Rim", "Riw", "Rmi", "Rsi", "Rsm", "Rwo", "alpha_solar", "f_qint_air", "f_solar_air", "gamma_infil", "gamma_oa", "k_ctrl_err", "k_ctrl_err_lag", "k_ctrl_int", "q0", "q_bg_air", "solar_high_gain", "solar_knee_w", "tau_solar_h"]
- Model family reconstruction: {"A_5state": true, "B_6state": true, "C_6state_lag": true}
- Solar lag suggestion: {"best_lag": -12, "corr": 0.4533051331362461}
- Qint lag suggestion: {"best_lag": -12, "corr": -0.15550153073772785}
- Sensor lag suggestion: {"best_lag": 6, "corr": -0.08812097827909562}
- Dominant alignment bottleneck suspected: True
