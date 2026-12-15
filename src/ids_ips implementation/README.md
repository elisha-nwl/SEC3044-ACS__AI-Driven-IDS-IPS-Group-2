# SEC3044 Group 2 — AI-Driven Hybrid IDS/IPS

## Directory Structure
- `ips/` — Live intrusion prevention script (`live_detect.py`) and supporting Python modules.
- `models/` — Serialized XGBoost classifier (`lab_model.joblib`) and preprocessing artifacts.
- `configs/` — Custom Suricata rules, `suricata.yaml`, and environment setup.
- `data/` — Suricata logs (`fast.log`, `eve.json`), flow CSVs, packet captures (`.pcap`), and IPS session logs.
- `notebooks/` — Offline model training, evaluation, and SHAP explainability scripts/notebooks.

## Setup & Live Demo Execution
1. Install dependencies: `pip install -r requirements.txt`
2. Verify services on Ubuntu (`10.0.0.20`): `sudo systemctl status suricata ssh apache2`
3. Start live IPS on `enp0s8`: `sudo ~/ids-env/bin/python ~/live_detect.py enp0s8`
4. Monitor Suricata alerts: `sudo tail -f /var/log/suricata/fast.log`
5. Monitor `iptables` rules: `watch -n 0.5 "sudo iptables -L INPUT -n -v"`
