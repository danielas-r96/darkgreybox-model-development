import pandas as pd

df = pd.read_csv("moonshot_full_run/moonshot_full_results.csv")

cand = df[(df.test_RMSE <= 0.40) & (df.test_R2 >= 0)]
best = cand.loc[cand.mean_wall_corr.idxmax()]
print(best[["structure","test_RMSE","test_R2","mean_wall_corr","p_Rea","QwallL_corr_test","QwallR_corr_test"]])

# “publishable best”: avoid Rea pinned near min
cand2 = cand[cand.p_Rea.fillna(1e9) > 0.02]
best2 = cand2.loc[cand2.mean_wall_corr.idxmax()]
print(best2[["structure","test_RMSE","test_R2","mean_wall_corr","p_Rea","QwallL_corr_test","QwallR_corr_test"]])