from pathlib import Path
import pandas as pd

def main():
    p = Path("results/dynamic_fc_fingerprinting.csv")
    assert p.exists(), "Run scripts/run_gs06_fingerprinting.py first."
    df = pd.read_csv(p).set_index("method")
    assert df.loc["Arousal_Preserving_Reg", "arousal_state_r2"] > df.loc["Mean_GSR", "arousal_state_r2"], "Expected higher arousal R2 for Arousal_Preserving_Reg vs Mean_GSR."
    assert df.loc["Arousal_Preserving_Reg", "arousal_state_r2"] > df.loc["Lag_Adjusted_GSR", "arousal_state_r2"], "Expected higher arousal R2 for Arousal_Preserving_Reg vs Lag_Adjusted_GSR."
    assert df.loc["Arousal_Preserving_Reg", "vasc_leakage_r2"] < df.loc["No_GSR", "vasc_leakage_r2"], "Expected lower vascular leakage than No_GSR."
    print("ALL GS-06 VERIFICATION GATES PASSED.")

if __name__ == "__main__":
    main()
