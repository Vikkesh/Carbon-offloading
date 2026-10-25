"""Run the E0 quick checks (docs/SCOPE.md section 7) and save the results with their exact config.

Check A uses daggen jobs from the seed range reserved for E0, scaled to each job type; both checks use
training hours only, and the user device is left out (approved 2026-10-09).

Usage:  .venv/bin/python scripts/run_e0.py [--config configs/e0.json]
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from carbon_offloading import parameters
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.sites import main_setup
from carbon_offloading.experiments import e0
from carbon_offloading.experiments.split import is_training_hour
from carbon_offloading.workloads import daggen
from carbon_offloading.workloads.job_types import JOB_TYPES, scale_to_ccr

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "e0"
TRIGGER_A_SHARE = 0.05  # A fires if moving pays in under 5% of step-hours for every job type at 0.008 kWh/GB
TRIGGER_A_E_NET = 0.008
TRIGGER_B_SHARE = 0.95  # B fires if one site is cleanest in at least 95% of hours


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "e0.json")
    config = json.loads(parser.parse_args().config.read_text())

    carbon = load_carbon()
    training = is_training_hour(carbon.hours)
    servers = [site for site in main_setup() if site.kind != "device"]
    home = next(site for site in servers if site.name == config["home_site"])
    others = [site for site in servers if site != home]

    seeds = range(config["first_seed"], config["first_seed"] + config["jobs"])
    jobs = [daggen.generate(config["steps"], seed) for seed in seeds]

    # daggen sometimes creates a step linked only to the job's start and end: it moves no data under E0's
    # rule and always pays, so the shares are also reported for steps with arrows.
    has_arrows = np.concatenate([[any(step in (p, c) for p, c, _ in job.edges) for step in range(job.n_steps)]
                                 for job in jobs])
    limits = {e_net: e0.break_even(home, others, carbon, training, e_net) for e_net in parameters.E_NET_KWH_PER_GB}
    check_a, check_a_with_arrows = {}, {}
    for job_type, target in JOB_TYPES.items():
        ratios = np.concatenate([e0.data_per_compute_second(scale_to_ccr(job, target)) for job in jobs])
        check_a[job_type] = {str(e): e0.moving_pays_share(ratios, limit) for e, limit in limits.items()}
        check_a_with_arrows[job_type] = {str(e): e0.moving_pays_share(ratios[has_arrows], limit)
                                         for e, limit in limits.items()}

    cleanest = e0.cleanest_sites(servers, carbon, training)
    share_cleanest = {site.name: float(np.mean(cleanest == i)) for i, site in enumerate(servers)}
    training_hours = carbon.hours[training]
    check_b = {"share_of_hours_cleanest": share_cleanest,
               "changes": e0.changes(cleanest, training_hours),
               "training_days": int(len(training_hours) // 24)}

    triggers = {
        "A": all(shares[str(TRIGGER_A_E_NET)] < TRIGGER_A_SHARE for shares in check_a.values()),
        "B": max(share_cleanest.values()) >= TRIGGER_B_SHARE,
    }
    provenance = json.loads((ROOT / "data" / "raw" / "provenance.json").read_text())
    result = {
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "parameters": {name: getattr(parameters, name) for name in dir(parameters) if name.isupper()},
        "sites": {site.name: {"zone": site.zone, "pue": site.pue} for site in servers},
        "job_types": JOB_TYPES,
        "carbon_data_sha256": provenance["data/raw/carbon/combined_carbon.csv"]["sha256"],
        "check_a_share_of_step_hours_where_moving_pays": check_a,
        "check_a_steps_with_arrows_only": check_a_with_arrows,
        "share_of_steps_without_arrows": float(1 - np.mean(has_arrows)),
        "check_b": check_b,
        "triggers_fired": triggers,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    print("Check A: share of step-hours where moving one step from {} pays".format(home.name))
    for title, table in (("all steps", check_a), ("steps with arrows only", check_a_with_arrows)):
        print("  {:22s}".format(title) + "".join("{:>10}".format(e) for e in parameters.E_NET_KWH_PER_GB))
        for job_type, shares in table.items():
            print("    {:20s}".format(job_type) + "".join("{:>9.1%} ".format(v) for v in shares.values()))
    print("  steps without arrows: {:.1%}".format(result["share_of_steps_without_arrows"]))
    print("Check B: share of training hours each site is cleanest per second of computing")
    for name, share in sorted(share_cleanest.items(), key=lambda kv: -kv[1]):
        print("  {:22s} {:6.1%}".format(name, share))
    print("  changes: {} over {} training days".format(check_b["changes"], check_b["training_days"]))
    print("Triggers fired: A={A}, B={B}".format(**triggers))
    print("saved:", (OUT_DIR / "results.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
