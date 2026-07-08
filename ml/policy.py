import json
import random
from dataclasses import dataclass, field


@dataclass
class TabularQPolicy:
    alpha: float = 0.15
    gamma: float = 0.95
    q_table: dict[str, dict[str, float]] = field(default_factory=dict)

    def value(self, state_key: str, action_key: str) -> float:
        return self.q_table.get(state_key, {}).get(action_key, 0.0)

    def has_state(self, state_key: str) -> bool:
        return state_key in self.q_table

    def best_action(self, state_key: str, legal_action_keys: list[str], rng: random.Random) -> str:
        if not legal_action_keys:
            msg = "No legal actions available"
            raise ValueError(msg)

        best_value = None
        best_keys: list[str] = []
        for action_key in legal_action_keys:
            q_val = self.value(state_key, action_key)
            if best_value is None or q_val > best_value:
                best_value = q_val
                best_keys = [action_key]
            elif q_val == best_value:
                best_keys.append(action_key)

        return rng.choice(best_keys)

    def choose_action(
        self,
        state_key: str,
        legal_action_keys: list[str],
        rng: random.Random,
        epsilon: float,
    ) -> str:
        if not legal_action_keys:
            msg = "No legal actions available"
            raise ValueError(msg)

        if rng.random() < epsilon:
            return rng.choice(legal_action_keys)
        return self.best_action(state_key, legal_action_keys, rng)

    def update(
        self,
        state_key: str,
        action_key: str,
        reward: float,
        next_state_key: str | None,
        next_legal_action_keys: list[str] | None,
    ):
        current_q = self.value(state_key, action_key)

        if next_state_key is None or not next_legal_action_keys:
            target = reward
        else:
            next_best = max(self.value(next_state_key, action_key) for action_key in next_legal_action_keys)
            target = reward + (self.gamma * next_best)

        new_q = current_q + self.alpha * (target - current_q)
        self.q_table.setdefault(state_key, {})[action_key] = new_q

    def save(self, path: str, metadata: dict | None = None):
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "q_table": self.q_table,
            "metadata": metadata or {},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "TabularQPolicy":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)

        policy = cls(alpha=payload.get("alpha", 0.15), gamma=payload.get("gamma", 0.95))
        policy.q_table = {
            str(state): {str(action): float(value) for action, value in action_map.items()}
            for state, action_map in payload.get("q_table", {}).items()
        }
        return policy
