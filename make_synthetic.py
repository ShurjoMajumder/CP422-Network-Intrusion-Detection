"""Generate a small synthetic UNSW-NB15-shaped dataset (4 headerless CSVs) for smoke-testing only.

Usage: python make_synthetic.py OUT_DIR [N_ROWS]
Includes the raw-file quirks: hex/'-' ports, blank attack_cat for normal, ' ' in ct_ftp_cmd.
"""
import os
import sys

import numpy as np
import pandas as pd

from schema import COLUMNS

out_dir = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
rng = np.random.default_rng(0)
os.makedirs(out_dir, exist_ok=True)

cats = np.array(["", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance"])
p = [0.85, 0.05, 0.04, 0.03, 0.02, 0.01]
cat = rng.choice(cats, size=n, p=p)
atk = cat != ""

def mix(normal, attack):
    return np.where(atk, attack, normal)

df = pd.DataFrame(index=range(n))
df["srcip"] = [f"59.166.0.{i}" for i in rng.integers(0, 10, n)]
df["srcip"] = np.where(atk, [f"175.45.176.{i}" for i in rng.integers(0, 4, n)], df["srcip"])
df["sport"] = rng.integers(1024, 65535, n).astype(str)
df.loc[rng.random(n) < 0.002, "sport"] = "-"
df["dstip"] = [f"149.171.126.{i}" for i in rng.integers(0, 20, n)]
df["dsport"] = mix(rng.choice([80, 443, 53, 22, 25], n), rng.integers(1, 65535, n)).astype(str)
df.loc[rng.random(n) < 0.002, "dsport"] = "0xc0a8"
df["proto"] = mix(rng.choice(["tcp", "udp"], n, p=[0.8, 0.2]), rng.choice(["tcp", "udp", "icmp", "ospf"], n, p=[0.4, 0.4, 0.1, 0.1]))
df["state"] = mix(rng.choice(["FIN", "CON", "INT"], n, p=[0.7, 0.2, 0.1]), rng.choice(["INT", "REQ", "RST", "FIN"], n))
df["dur"] = mix(rng.exponential(0.5, n), rng.exponential(0.02, n))
df["sbytes"] = mix(rng.lognormal(7, 1.5, n), rng.lognormal(5, 1.2, n)).astype(int)
df["dbytes"] = mix(rng.lognormal(7.5, 2, n), rng.lognormal(2, 2, n)).astype(int)
df["sttl"] = mix(rng.choice([31, 62, 254], n), rng.choice([254, 252, 0], n))
df["dttl"] = mix(rng.choice([29, 60, 252], n), rng.choice([0, 252], n))
df["sloss"] = rng.poisson(0.5, n); df["dloss"] = rng.poisson(0.5, n)
df["service"] = mix(rng.choice(["-", "http", "dns", "ssh", "smtp"], n), rng.choice(["-", "dns", "http"], n))
df["sload"] = mix(rng.lognormal(10, 2, n), rng.lognormal(14, 2, n))
df["dload"] = mix(rng.lognormal(10, 2, n), rng.lognormal(9, 3, n))
df["spkts"] = mix(rng.integers(2, 40, n), rng.integers(1, 400, n))
df["dpkts"] = mix(rng.integers(2, 40, n), rng.integers(0, 6, n))
for c in ["swin", "dwin"]: df[c] = rng.choice([0, 255], n)
for c in ["stcpb", "dtcpb"]: df[c] = rng.integers(0, 2**32, n)
df["smeansz"] = (df["sbytes"] / df["spkts"].clip(lower=1)).astype(int)
df["dmeansz"] = (df["dbytes"] / df["dpkts"].clip(lower=1)).astype(int)
df["trans_depth"] = 0; df["res_bdy_len"] = 0
df["sjit"] = rng.exponential(50, n); df["djit"] = rng.exponential(50, n)
t0 = 1421927414
df["stime"] = t0 + np.sort(rng.integers(0, 7200, n)); df["ltime"] = df["stime"] + 1
df["sintpkt"] = rng.exponential(20, n); df["dintpkt"] = rng.exponential(20, n)
for c in ["tcprtt", "synack", "ackdat"]: df[c] = rng.exponential(0.001, n)
df["is_sm_ips_ports"] = 0; df["ct_state_ttl"] = rng.integers(0, 6, n)
df["ct_flw_http_mthd"] = rng.choice(["", "0", "1"], n)
df["is_ftp_login"] = rng.choice(["", "0"], n)
df["ct_ftp_cmd"] = rng.choice([" ", "0"], n)
for c in ["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm"]:
    df[c] = rng.integers(1, 30, n)
df["attack_cat"] = cat
df["label"] = atk.astype(int)
df = df[COLUMNS]
bounds = np.linspace(0, n, 5, dtype=int)
for i in range(1, 5):
    part = df.iloc[bounds[i - 1]:bounds[i]]
    part.to_csv(os.path.join(out_dir, f"UNSW-NB15_{i}.csv"), header=False, index=False)
print(f"wrote {n} rows to {out_dir}")
