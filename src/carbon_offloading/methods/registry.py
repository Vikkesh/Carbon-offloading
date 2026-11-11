"""Every method behind the shared interface, by the name results report (docs/SCOPE.md section 6)."""
from typing import Dict, Type

from ..workloads.job import Job
from .carbon_greedy import carbon_greedy
from .exact import exact_optimum
from .fixed import all_local, all_nearest_cloud, all_nearest_edge, random_placement
from .heft import heft
from .interface import Context, Method, Plan
from .slack_greedy import slack_greedy
from .slack_greedy_whole_job import slack_greedy_whole_job
from .stored import GIPH_METHODS, StoredPlans
from .whole_job import whole_job


class Heft(Method):
    name = "heft"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(heft(job, c.platform))


class SlackGreedy(Method):
    name = "slack-greedy"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(slack_greedy(job, c.platform, c.intensity, c.e_net_kwh_per_gb, c.alpha))


class SlackGreedyWholeJob(Method):
    name = "slack-greedy-whole-job"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(slack_greedy_whole_job(job, c.platform, c.intensity, c.e_net_kwh_per_gb, c.alpha))


class CarbonGreedy(Method):
    name = "carbon-greedy"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(carbon_greedy(job, c.platform, c.intensity, c.e_net_kwh_per_gb))


class WholeJob(Method):
    name = "whole-job"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(whole_job(job, c.platform, c.intensity, c.e_net_kwh_per_gb, c.alpha))


class Random(Method):
    name = "random"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(random_placement(job, c.platform, c.seed))


class AllLocal(Method):
    name = "all-local"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(all_local(job, c.platform))


class AllNearestEdge(Method):
    name = "all-nearest-edge"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(all_nearest_edge(job, c.platform))


class AllNearestCloud(Method):
    name = "all-nearest-cloud"

    def predict(self, job: Job, c: Context) -> Plan:
        return Plan(all_nearest_cloud(job, c.platform))


class ExactOptimum(Method):
    name = "exact-optimum"

    def predict(self, job: Job, c: Context) -> Plan:
        result = exact_optimum(job, c.platform, c.intensity, c.e_net_kwh_per_gb, c.alpha)
        return Plan(result.placement, {"proven_optimal": float(result.proven_optimal),
                                       "carbon_bound_g": result.carbon_bound_g})


def stored(name: str) -> Type[StoredPlans]:
    """A method whose plans scripts/giph_plans.py made under `name`, in GiPH's environment."""
    return type(name.replace("-", "_"), (StoredPlans,), {"name": name,
                                                          "__doc__": "Plans stored as {}.jsonl.".format(name)})


METHODS: Dict[str, Type[Method]] = {cls.name: cls for cls in (
    Heft, SlackGreedy, SlackGreedyWholeJob, CarbonGreedy, WholeJob, Random, AllLocal, AllNearestEdge, AllNearestCloud,
    ExactOptimum, *(stored(name) for name in GIPH_METHODS))}
