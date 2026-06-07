"""
oracle.py - Wraps the plasma-surrogate MLP as a callable black-box function.

The surrogate predicts etch rate given [x, y, pressure, power, flow, temp].
For BO we fix wafer position at center (0, 0) and expose a simple
query(pressure, power, flow, temp) interface for the optimization loop.
"""

import torch
import torch.nn as nn

PRESSURE_MIN, PRESSURE_MAX = 10.0, 100.0    # mTorr
POWER_MIN,    POWER_MAX    = 500.0, 2000.0  # Watts
FLOW_MIN,     FLOW_MAX     = 20.0, 200.0    # sccm
TEMP_MIN,     TEMP_MAX     = 20.0, 80.0     # Celsius


class PlasmaEtchSurrogate(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlasmaOracle:
    def __init__(self, model_path: str = "lam_plasma_model.pth"):
        self.model = PlasmaEtchSurrogate()
        try:
            self.model.load_state_dict(
                torch.load(model_path, map_location="cpu", weights_only=True)
            )
            print(f"loaded surrogate from {model_path}")
        except FileNotFoundError:
            print(f"{model_path} not found, training from scratch...")
            self.model = _train_surrogate()
            torch.save(self.model.state_dict(), model_path)
            print(f"surrogate trained and saved to {model_path}")
        self.model.eval()
        self.query_count = 0

    def query(self, pressure: float, power: float,
              flow: float = 100.0, temp: float = 50.0) -> float:
        inp = torch.tensor(
            [[0.0, 0.0, pressure, power, flow, temp]],
            dtype=torch.float32
        )
        with torch.no_grad():
            rate = self.model(inp).item()
        self.query_count += 1
        return rate


def _train_surrogate(n_samples: int = 5000, epochs: int = 2000) -> PlasmaEtchSurrogate:
    import numpy as np
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    pos      = rng.uniform(-1, 1, (n_samples, 2))
    pressure = rng.uniform(PRESSURE_MIN, PRESSURE_MAX, (n_samples, 1))
    power    = rng.uniform(POWER_MIN,    POWER_MAX,    (n_samples, 1))
    flow     = rng.uniform(FLOW_MIN,     FLOW_MAX,     (n_samples, 1))
    temp     = rng.uniform(TEMP_MIN,     TEMP_MAX,     (n_samples, 1))
    x, y     = pos[:, 0:1], pos[:, 1:2]
    r2       = x**2 + y**2

    etch_rate = (
        power * 0.5
        + pressure * 2.0
        + np.sin(x * 3) * 50
        - r2 * 30
        + (power / 1000.0) * (pressure * 0.3)
        - ((pressure - 55) ** 2) * 0.08
        - ((power - 1250) ** 2) * 0.0001
        - r2 * (power / 500.0)
        + flow * 0.8
        - ((flow - 110) ** 2) * 0.003
        + temp * 1.2
        - ((temp - 50) ** 2) * 0.05
    )
    etch_rate += rng.normal(0, etch_rate.std() * 0.03, etch_rate.shape)

    X = torch.tensor(
        np.hstack([pos, pressure, power, flow, temp]),
        dtype=torch.float32
    )
    Y = torch.tensor(etch_rate, dtype=torch.float32)

    model   = PlasmaEtchSurrogate()
    opt     = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X), Y)
        loss.backward()
        opt.step()
        if (epoch + 1) % 300 == 0:
            print(f"  epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")

    model.eval()
    return model
