"""Model parameters pinned in docs/SCOPE.md section 5.3, each with its source.

Values tied to a site (PUE, round-trip times) live with the site catalogue in data/sites.py and
data/latency.py.
"""

# Server power per vCPU, Intel Cascade Lake (Cloud Carbon Footprint, GcpFootprintEstimationConstants.ts
# at commit f584c549); a core runs at full load while a step runs (approved 2026-10-06 and 2026-10-08).
SERVER_P_MIN_W = 0.69
SERVER_P_MAX_W = 3.75
UTILISATION = 1.0

# Server core speed: 2.8 GHz Cascade Lake base clock (Google CPU-platforms page) at 1 operation per cycle,
# a convention that cancels out through the job-size multiplier.
SERVER_OPS_PER_S = 2.8e9

# User device: a budget 5G smartphone, with values based on the Samsung Galaxy A13 5G (approved 2026-10-11).
# One core is 1.6x slower than a server core (Geekbench 5 single-core 544 vs 888); 2 fast cores run steps.
DEVICE_SPEED_RATIO = 544 / 888
DEVICE_CORES = 2

# Phone energy (approved 2026-10-11): 1.5 W per busy core (Halpern, Zhu, Janapa Reddi, HPCA 2016); Wi-Fi radio
# 1.536 W transmitting and 1.25 W receiving while data moves (Liu & Choi, POMACS 2023, Table 4); no tail energy.
DEVICE_CPU_W = 1.5
DEVICE_TX_W = 1.536
DEVICE_RX_W = 1.25

# Home broadband over Wi-Fi, 15 Mbps up and 60 Mbps down (Ofcom UK 2022), in bytes per second.
DEVICE_UPLINK_BYTES_PER_S = 15e6 / 8
DEVICE_DOWNLINK_BYTES_PER_S = 60e6 / 8

# Between any two sites: 10 Gbps (Phanekham et al., GLOBECOM 2022 and IEEE ToN 2025), in bytes per second.
SITE_BANDWIDTH_BYTES_PER_S = 10e9 / 8

# Network energy per GB moved, 1 GB = 1e9 bytes: power-model view (Mytton et al. 2024), Cloud Carbon
# Footprint (0.001 kWh per gigabit) and Aslan et al. 2018.
E_NET_KWH_PER_GB = (0.0, 0.008, 0.06)

# Job-size multiplier: HEFT's median makespan is 1 s over E0's jobs, pooled over the three job types, in the
# main setup with 8-core edges (scripts/calibrate_job_size.py, 2026-10-15). Recalibrate if timing inputs change.
JOB_SIZE_MULTIPLIER = 1.0092e-3
