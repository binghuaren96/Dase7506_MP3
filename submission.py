import json
import os
from pathlib import Path
from policy import propose
from qwen_projection_controller import create_agent as frozen_agent


class LiveRepair:
    def __init__(self, parent):
        self.parent = parent
        self.used = False
        self.pending = False

    def act(self, observation):
        history = observation["history"]
        if self.pending:
            self.pending = False
            if history[-1]["observation"]["matches_example"]:
                return {"tool": "submit", "sql": history[-1]["sql"]}
        action = self.parent.act(observation)
        if self.used or action["tool"] != "check":
            return action
        sql = propose(action["sql"], history)
        if sql is None:
            return action
        self.used = self.pending = True
        with Path(os.environ["REPAIR_LOG"]).open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(id=observation["task"]["id"],step=len(history)+1,
                                         original=action["sql"],replacement=sql))+"\n")
        return {"tool": "check", "sql": sql}


def create_agent(checkpoint=None):
    return LiveRepair(frozen_agent(checkpoint))
