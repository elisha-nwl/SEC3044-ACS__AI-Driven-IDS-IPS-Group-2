import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import sys, subprocess, time, threading
import joblib, numpy as np
from scapy.all import TCP, UDP
import cicflowmeter.flow as flowmod
import cicflowmeter.features.packet_length as pl
import cicflowmeter.features.flow_bytes as fb
from cicflowmeter.sniffer import create_sniffer



_sensor_start_ts = time.time()
_spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
BAD_QUIET_UNBLOCK_SECONDS = 5
last_bad_seen = {}
MODEL = "/home/vboxuser/lab_model.joblib"
LOGFILE = "/home/vboxuser/live_flows.csv"
ALLOWLIST = {"10.0.0.20", "127.0.0.1"}
DROP_COLS = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
BLOCK_SECONDS = 10
REBLOCK_COOLDOWN = 20
last_block_ts = {}
last_unblocked = {}

def payload_len(p):
    if TCP in p: return len(p[TCP].payload)
    if UDP in p: return len(p[UDP].payload)
    return 0

def l4_header_len(p):
    if TCP in p: return p[TCP].dataofs * 4
    if UDP in p: return 8
    return 0

_orig_init = flowmod.Flow.__init__
def _init(self, packet, direction):
    _orig_init(self, packet, direction)
    self.packets = []
flowmod.Flow.__init__ = _init
def get_packet_length(self, packet_direction=None):
    return [payload_len(p) for p, d in self.flow.packets
            if packet_direction is None or d == packet_direction]
pl.PacketLength.get_packet_length = get_packet_length
fb.FlowBytes.get_bytes = lambda self: sum(payload_len(p) for p, _ in self.flow.packets)
fb.FlowBytes._header_size = lambda self, p: l4_header_len(p)

bundle = joblib.load(MODEL)
model, feats, thresh = bundle["model"], bundle["features"], bundle["threshold"]
blocked = {}          # ip -> time blocked
total_flows = {'n': 0}
total_flows = {'n': 0}
scored_keys = set()
lock = threading.Lock()

def block(ip):
    last_bad_seen[ip] = time.time()
    with lock:
        now = time.time()
        if ip in blocked or ip in ALLOWLIST:
            return
        if now - last_unblocked.get(ip, 0) < REBLOCK_COOLDOWN:
            return
        if now - last_block_ts.get(ip, 0) < (BLOCK_SECONDS + REBLOCK_COOLDOWN):
            return
        subprocess.run(["iptables", "-A", "INPUT", "-s", ip, "-j", "DROP"])
        blocked[ip] = now
        last_block_ts[ip] = now
        print(f"\r\033[2K\033[1;31m[BLOCKED {ip}]\033[0m quiet-unblock after {BAD_QUIET_UNBLOCK_SECONDS}s without bad traffic")

def unblock(ip):
    with lock:
        if ip not in blocked:
            return
        subprocess.run(["iptables", "-D", "INPUT", "-s", ip, "-j", "DROP"])
        del blocked[ip]
        last_unblocked[ip] = time.time()
        print(f"\r\033[2K\033[1;33m[UNBLOCKED {ip}]\033[0m traffic quiet for {BAD_QUIET_UNBLOCK_SECONDS}s")

def unblock_loop():
    while True:
        time.sleep(5.0)
        now = time.time()
        for ip in [ip for ip, t in list(blocked.items()) if now - t > BLOCK_SECONDS]:
            unblock(ip)

WATCHED_PAIR = {("10.0.0.10", "10.0.0.20"), ("10.0.0.20", "10.0.0.10")}

def score_data(data):
    pair = (data.get("src_ip"), data.get("dst_ip"))
    if pair not in WATCHED_PAIR:
        return  # ignore broadcast/multicast/background noise outside the lab pair
    row = {k: v for k, v in data.items() if k not in DROP_COLS}
    x = np.array([[row.get(f, 0) for f in feats]], dtype="float64")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    p = model.predict_proba(x)[0, 1]
    src = data.get("src_ip", "?")
    dst = data.get("dst_ip", "?")
    verdict = "ATTACK" if p >= thresh else "benign"
    total_flows["n"] += 1
    if verdict == "ATTACK":
        block(src)
    status = "BLOCKED: " + ", ".join(blocked.keys()) if blocked else "clear"
    now_ui = time.time()
    spin = _spinner_frames[int(now_ui * 10) % len(_spinner_frames)]
    if blocked:
        q_list = [
            f"{ip} ({min(float(BAD_QUIET_UNBLOCK_SECONDS), max(0.0, now_ui - last_bad_seen.get(ip, blocked[ip]))):.3f}s / {float(BAD_QUIET_UNBLOCK_SECONDS):.3f}s quiet)"
            for ip in blocked
        ]
        status_colored = "\033[1;31mBLOCKED: " + ", ".join(q_list) + "\033[0m"
    else:
        idle_sec = max(0.0, now_ui - _sensor_start_ts)
        mins = int(idle_sec // 60)
        secs = idle_sec % 60
        idle_fmt = f"{mins:02d}:{secs:04.1f}s" if mins > 0 else f"{secs:.1f}s"
        status_colored = f"\033[1;32mCLEAR\033[0m \033[0;33m· IDLE/WATCHING {spin} ({idle_fmt})\033[0m"
    print(f"\r\033[1;36mflows: {total_flows['n']:>5}\033[0m  |  {status_colored}                    ", end="", flush=True)

def on_flow(flow):
    score_data(flow.get_data())

iface = sys.argv[1] if len(sys.argv) > 1 else "enp0s8"
sniffer, session = create_sniffer(
    input_file=None, input_interface=iface, output_mode="csv", output=LOGFILE)

orig_garbage = session.garbage_collect
def gc_and_score(latest_time):
    expired = [k for k, f in list(session.flows.items())
               if latest_time is None or (latest_time - f.latest_timestamp) > 1.5]
    for k in expired:
        try:
            fobj = session.flows.get(k)
            if fobj is not None:
                on_flow(fobj)
            scored_keys.discard(k)
            session.flows.pop(k, None)
        except Exception as e:
            print("score error:", e)
    return orig_garbage(latest_time)
session.garbage_collect = gc_and_score

def live_peek_loop():
    while True:
        time.sleep(1.0)
        for k, f in list(session.flows.items()):
            try:
                if len(f.packets) >= 10 and k not in scored_keys:
                    scored_keys.add(k)
                    score_data(f.get_data())
            except Exception:
                pass

threading.Thread(target=live_peek_loop, daemon=True).start()
threading.Thread(target=unblock_loop, daemon=True).start()

sniffer.start()
print(f"Live detection on {iface} (Ctrl+C to stop)")
try:
    sniffer.join()
except KeyboardInterrupt:
    sniffer.stop()
    sniffer.join()
    for f in session.flows.values():
        try: on_flow(f)
        except Exception: pass
    for ip in list(blocked):
        unblock(ip)
    try:
        session.flush_flows()
    except Exception:
        pass
print("Stopped. Blocked IPs:", list(blocked))
