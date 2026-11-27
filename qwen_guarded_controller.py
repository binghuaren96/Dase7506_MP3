"""Share one episode: preserve a checked answer, then offer unused calls to the pool."""

from e2 import matches
from probe_qwen_pool import valid
from qwen_pool_agent import load_model
from qwen_pool_model import observation_data
from qwen_repair import QwenRepairAgent, canonical_sql


SETUP = ("schema", "repair_hint")


def missing_setup(history):
    present = {event["tool"] for event in history}
    return [tool for tool in SETUP if tool not in present]


def has_match(history):
    return any(matches(event) for event in history if event["tool"] == "check")


class GuardedController:
    def __init__(self, model):
        self.model = model
        self.parent = QwenRepairAgent(model)
        self.fallback = None
        self.candidates = None

    def act(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        setup = missing_setup(history)
        if self.fallback is None:
            action = self.parent.act(observation)
            if action["tool"] != "submit" or remaining <= len(setup) or has_match(history):
                return action
            self.fallback = action
        if history[-1]["tool"] == "check" and matches(history[-1]):
            return {"tool": "submit", "sql": history[-1]["sql"]}
        if not remaining:
            return self.fallback
        if setup:
            return {"tool": setup[0]}
        if self.candidates is None:
            self.candidates = iter(self.build_candidates(observation))
        sql = next(self.candidates, None)
        return {"tool": "check", "sql": sql} if sql is not None else self.fallback

    def build_candidates(self, observation):
        history = observation["history"]
        data = observation_data(observation, draft_only=True)
        generated = self.model.candidates(observation["task"]["id"], data, 4, "guarded-pool")
        hints = next(event["observation"] for event in history if event["tool"] == "repair_hint")
        checked = {canonical_sql(event["sql"]) for event in history if event["tool"] == "check"}
        options = {key: raw for key, raw in valid([*hints, *generated]).items() if key not in checked}
        prior = self.model.likelihoods(data, sorted(options))
        return [options[key] for key in sorted(prior, key=lambda key: (-prior[key], key))]


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("Set MP3_ADAPTER_DIR in the environment")
    return GuardedController(load_model())
