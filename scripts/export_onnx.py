"""Export the trained DQN Q-network to ONNX for framework-agnostic inference.

See DECISION.md [PHASE-7-01] for why ONNX over serving raw PyTorch.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from agents.dqn import DQNAgent, QNetwork
from training.utils import setup_logging

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DQN_MODEL_PATH = PROJECT_ROOT / "models" / "dqn_best.pt"
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "dqn_policy.onnx"

OBS_DIM = 11
N_ACTIONS = 4
TOLERANCE = 1e-5


def _load_agent() -> DQNAgent:
    """Build a DQNAgent shell for pure inference and load `models/dqn_best.pt` into it.

    Hyperparameters other than `obs_dim`/`n_actions` are inert here (only
    `load()`'s weight-loading is exercised), matching the same pattern
    `evaluation/eval.py::_build_agent()` and `training/train_ppo.py::
    _evaluate_dqn()` already use.
    """
    agent = DQNAgent(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        lr=0.001,
        gamma=0.99,
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay=1.0,
        batch_size=64,
        buffer_capacity=10000,
        target_update_freq=100,
        device="cpu",
    )
    agent.load(str(DQN_MODEL_PATH))
    return agent


def _build_export_network(agent: DQNAgent) -> QNetwork:
    """Build a fresh `QNetwork` and copy `agent`'s online-network weights into it.

    Exporting this standalone copy (rather than `agent.online_network`
    directly) keeps the ONNX export path decoupled from `DQNAgent`'s own
    state (optimizer, epsilon, replay buffer) — only the weights travel.
    """
    network = QNetwork(input_dim=OBS_DIM, n_actions=N_ACTIONS)
    network.load_state_dict(agent.online_network.state_dict())
    network.eval()
    return network


def export_to_onnx(network: QNetwork, output_path: Path) -> None:
    """Export `network` to ONNX at `output_path` with a dynamic batch dimension.

    Args:
        network: An evaluation-mode `QNetwork` to export.
        output_path: Destination `.onnx` file path.
    """
    dummy_input = torch.zeros((1, OBS_DIM), dtype=torch.float32)

    torch.onnx.export(
        network,
        dummy_input,
        str(output_path),
        input_names=["obs"],
        output_names=["q_values"],
        dynamic_axes={"obs": {0: "batch_size"}, "q_values": {0: "batch_size"}},
        opset_version=17,
        # dynamo=False: forces torch's classic TorchScript-based tracing
        # exporter. The newer "dynamo" exporter (this torch version's
        # default) doesn't honor `dynamic_axes` (it wants `dynamic_shapes`
        # instead), silently upgrades the requested opset_version, and hit
        # an unrelated UnicodeEncodeError crash in its own verbose-print
        # path on this Windows console. `dynamic_axes` is the legacy
        # exporter's parameter, so that's the one this export is written
        # for.
        dynamo=False,
    )
    logger.info("Exported ONNX model to %s", output_path)


def verify_onnx(network: QNetwork, onnx_path: Path) -> float:
    """Compare PyTorch and ONNX Runtime outputs on the same dummy input.

    Args:
        network: The same evaluation-mode `QNetwork` that was exported.
        onnx_path: Path to the exported `.onnx` file.

    Returns:
        The maximum absolute deviation between the two outputs.
    """
    dummy_input = torch.zeros((1, OBS_DIM), dtype=torch.float32)

    with torch.no_grad():
        torch_output = network(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_output = session.run(
        ["q_values"], {"obs": dummy_input.numpy().astype(np.float32)}
    )[0]

    max_diff = float(np.max(np.abs(torch_output - onnx_output)))
    return max_diff


def main() -> None:
    """Load the trained DQN checkpoint, export it to ONNX, and verify numerical parity."""
    setup_logging()

    agent = _load_agent()
    network = _build_export_network(agent)

    ONNX_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    export_to_onnx(network, ONNX_MODEL_PATH)

    max_diff = verify_onnx(network, ONNX_MODEL_PATH)
    assert max_diff < TOLERANCE, (
        f"ONNX output deviates from PyTorch by {max_diff:.2e}, "
        f"exceeding the {TOLERANCE:.0e} tolerance"
    )
    logger.info("ONNX export verified. Max deviation: %.2e", max_diff)


if __name__ == "__main__":
    main()
