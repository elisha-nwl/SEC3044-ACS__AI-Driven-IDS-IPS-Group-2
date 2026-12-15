import sys
from scapy.all import IP, IPv6, TCP, UDP
import cicflowmeter.flow as flowmod
import cicflowmeter.features.packet_length as pl
import cicflowmeter.features.flow_bytes as fb
from cicflowmeter.sniffer import create_sniffer


def payload_len(p):
    if TCP in p:
        return len(p[TCP].payload)
    if UDP in p:
        return len(p[UDP].payload)
    return 0


def l4_header_len(p):
    if TCP in p:
        dataofs = p[TCP].dataofs
        return int(dataofs) * 4 if dataofs else 20
    if UDP in p:
        return 8
    return 0


_orig_init = flowmod.Flow.__init__


def _init(self, packet, direction):
    _orig_init(self, packet, direction)
    if not hasattr(self, "packets"):
        self.packets = []


flowmod.Flow.__init__ = _init


def get_packet_length(self, packet_direction=None):
    flow_obj = getattr(self, "flow", self)
    packets = getattr(flow_obj, "packets", [])
    return [
        payload_len(p)
        for p, d in packets
        if (IP in p or IPv6 in p) and (packet_direction is None or d == packet_direction)
    ]


pl.PacketLength.get_packet_length = get_packet_length
fb.FlowBytes.get_bytes = lambda self: sum(
    payload_len(p) for p, _ in getattr(getattr(self, "flow", self), "packets", [])
)
fb.FlowBytes._header_size = lambda self, p: l4_header_len(p)


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 capture_flows.py <interface> <output_csv>")
        sys.exit(1)

    iface, out = sys.argv[1], sys.argv[2]
    sniffer, session = create_sniffer(
        input_file=None, input_interface=iface, output_mode="csv", output=out
    )
    sniffer.start()
    print(f"Capturing on {iface} -> press Ctrl+C to stop")
    try:
        sniffer.join()
    except KeyboardInterrupt:
        sniffer.stop()
    finally:
        if hasattr(session, "_gc_stop"):
            session._gc_stop.set()
        if hasattr(session, "_gc_thread") and session._gc_thread is not None:
            session._gc_thread.join(timeout=2.0)
        sniffer.join()
        session.flush_flows()
    print("Saved to", out)


if __name__ == "__main__":
    main()
