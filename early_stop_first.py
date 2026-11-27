"""Compare E2 with a one-hint check at its matched-draft early stop."""

from e2 import RepairAgent, matches, parse_query
from early_stop import unique_hints


class FirstLegalHintAgent:
    def __init__(self):
        self.baseline = RepairAgent("e2")
        self.reopened = False

    def act(self, observation):
        draft = observation["issue_sql"]
        history = observation["history"]
        remaining = observation["remaining"]
        submit_draft = {"tool": "submit", "sql": draft}

        if not self.reopened:
            action = self.baseline.act(observation)
            if len(history) == 1 and action == submit_draft and matches(history[0]) and remaining >= 2:
                self.reopened = True
                return {"tool": "repair_hint"}
            return action

        if len(history) == 2 and remaining:
            query = parse_query(draft)
            if query is not None:
                candidate = next(unique_hints(query, history[1]["observation"]), None)
                if candidate is not None:
                    return {"tool": "check", "sql": candidate[0]}
        if len(history) == 3 and matches(history[2]):
            return {"tool": "submit", "sql": history[2]["sql"]}
        return submit_draft


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("This experiment does not use a checkpoint")
    return FirstLegalHintAgent()
