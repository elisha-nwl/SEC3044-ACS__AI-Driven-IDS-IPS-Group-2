import sys, joblib
import numpy as np, pandas as pd

MODEL = "/home/vboxuser/Advanced-Network-Security/exports/final_model.joblib"

# model feature name -> cicflowmeter column name
MAP = {
    "Destination Port": "dst_port",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Bwd Packets/s": "bwd_pkts_s",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Max Packet Length": "pkt_len_max",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Flow IAT Std": "flow_iat_std",
    "Fwd IAT Std": "fwd_iat_std",
    "Bwd Header Length": "bwd_header_len",
    "Flow Duration": "flow_duration",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Max": "flow_iat_max",
    "Flow Packets/s": "flow_pkts_s",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Packet Length Mean": "pkt_len_mean",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Packet Length Variance": "pkt_len_var",
    "Fwd Header Length": "fwd_header_len",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Flow Bytes/s": "flow_byts_s",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Flow IAT Min": "flow_iat_min",
    "Active Min": "active_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "PSH Flag Count": "psh_flag_cnt",
    "Min Packet Length": "pkt_len_min",
    "Bwd IAT Mean": "bwd_iat_mean",
}
# seconds in cicflowmeter, microseconds in CIC-IDS2017
TIME_FEATURES = ["Flow Duration", "Flow IAT Mean", "Flow IAT Max", "Flow IAT Min",
                 "Flow IAT Std", "Fwd IAT Mean", "Fwd IAT Min", "Fwd IAT Std",
                 "Bwd IAT Total", "Bwd IAT Mean", "Active Min"]

def load_bundle(path=MODEL):
    return joblib.load(path)

def score(df, bundle):
    X = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce") for k, v in MAP.items()})
    for c in TIME_FEATURES:
        X[c] = X[c] * 1e6
    X = X[bundle["features"]].replace([np.inf, -np.inf], 0).fillna(0).astype("float64")
    Xs = bundle["scaler"].transform(X.values)          # scale first, then model
    return bundle["model"].predict_proba(Xs)[:, 1]

if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1])
    b = load_bundle()
    df["p_attack"] = score(df, b)
    df["verdict"] = np.where(df["p_attack"] >= b["threshold"], "ATTACK", "benign")
    print(df[["src_ip", "dst_ip", "dst_port", "p_attack", "verdict"]].to_string(index=False))
    print("\nFlows per verdict:\n", df["verdict"].value_counts().to_string())
    print("\nAttack flows per source IP:\n",
          df[df.verdict == "ATTACK"]["src_ip"].value_counts().to_string())
