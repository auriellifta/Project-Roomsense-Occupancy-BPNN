"""
Konfigurasi Eksperimen BPNN (CP-05) — Project 3 Data Sains (ROOMSENSE)
Rancangan arsitektur tiga konfigurasi utama BPNN (4 fitur) dan skenario komparatif 5 fitur.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple


RANDOM_SEED: int = 42
DECISION_THRESHOLD: float = 0.50
EARLY_STOPPING_PATIENCE: int = 15
EARLY_STOPPING_MONITOR: str = "val_loss"
RESTORE_BEST_WEIGHTS: bool = True

MAIN_FEATURES_4: Tuple[str, ...] = ("Temperature", "Humidity", "Light", "CO2")
COMP_FEATURES_5: Tuple[str, ...] = (
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio",
)
TARGET_NAME: str = "Occupancy"


@dataclass(frozen=True)
class BPNNExperimentSpec:
    experiment_id: str
    display_name: str
    description: str
    feature_schema: str  # "main_4_features" atau "comparative_5_features"
    features: Tuple[str, ...]
    hidden_units: Tuple[int, ...]
    hidden_activation: str
    output_units: int
    output_activation: str
    optimizer_name: str
    learning_rate: float
    loss_name: str
    batch_size: int
    max_epochs: int
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    restore_best_weights: bool = RESTORE_BEST_WEIGHTS
    random_seed: int = RANDOM_SEED
    threshold: float = DECISION_THRESHOLD

    def to_dict(self) -> dict:
        d = asdict(self)
        d["features"] = list(self.features)
        d["hidden_units"] = list(self.hidden_units)
        d["n_input_features"] = len(self.features)
        d["n_hidden_layers"] = len(self.hidden_units)
        return d


MAIN_EXPERIMENTS: Tuple[BPNNExperimentSpec, ...] = (
    BPNNExperimentSpec(
        experiment_id="experiment_01",
        display_name="Model 1 — BPNN (4 -> 8 -> 1, lr=0.01)",
        description="1 hidden layer (8 neuron, ReLU), Adam lr=0.01, batch=16, max_epochs=100",
        feature_schema="main_4_features",
        features=MAIN_FEATURES_4,
        hidden_units=(8,),
        hidden_activation="relu",
        output_units=1,
        output_activation="sigmoid",
        optimizer_name="Adam",
        learning_rate=0.01,
        loss_name="binary_crossentropy",
        batch_size=16,
        max_epochs=100,
    ),
    BPNNExperimentSpec(
        experiment_id="experiment_02",
        display_name="Model 2 — BPNN (4 -> 16 -> 8 -> 1, lr=0.01)",
        description="2 hidden layers (16, 8 neuron, ReLU), Adam lr=0.01, batch=16, max_epochs=100",
        feature_schema="main_4_features",
        features=MAIN_FEATURES_4,
        hidden_units=(16, 8),
        hidden_activation="relu",
        output_units=1,
        output_activation="sigmoid",
        optimizer_name="Adam",
        learning_rate=0.01,
        loss_name="binary_crossentropy",
        batch_size=16,
        max_epochs=100,
    ),
    BPNNExperimentSpec(
        experiment_id="experiment_03",
        display_name="Model 3 — BPNN (4 -> 32 -> 16 -> 1, lr=0.001)",
        description="2 hidden layers (32, 16 neuron, ReLU), Adam lr=0.001, batch=16, max_epochs=200",
        feature_schema="main_4_features",
        features=MAIN_FEATURES_4,
        hidden_units=(32, 16),
        hidden_activation="relu",
        output_units=1,
        output_activation="sigmoid",
        optimizer_name="Adam",
        learning_rate=0.001,
        loss_name="binary_crossentropy",
        batch_size=16,
        max_epochs=200,
    ),
)


def make_comparative_5feat_spec(best_main_spec: BPNNExperimentSpec) -> BPNNExperimentSpec:
    """Membangun spesifikasi eksperimen tambahan 5 fitur (+HumidityRatio) dari konfigurasi terbaik 4 fitur."""
    arch_str = " -> ".join(str(u) for u in best_main_spec.hidden_units)
    return BPNNExperimentSpec(
        experiment_id="experiment_04_5feat",
        display_name=f"Eksperimen Tambahan 5 Fitur — BPNN (5 -> {arch_str} -> 1, lr={best_main_spec.learning_rate})",
        description=(
            f"Komparasi penambahan HumidityRatio menggunakan arsitektur terbaik validasi "
            f"({best_main_spec.experiment_id}: hidden={list(best_main_spec.hidden_units)}, "
            f"lr={best_main_spec.learning_rate}, max_epochs={best_main_spec.max_epochs})"
        ),
        feature_schema="comparative_5_features",
        features=COMP_FEATURES_5,
        hidden_units=best_main_spec.hidden_units,
        hidden_activation=best_main_spec.hidden_activation,
        output_units=best_main_spec.output_units,
        output_activation=best_main_spec.output_activation,
        optimizer_name=best_main_spec.optimizer_name,
        learning_rate=best_main_spec.learning_rate,
        loss_name=best_main_spec.loss_name,
        batch_size=best_main_spec.batch_size,
        max_epochs=best_main_spec.max_epochs,
        early_stopping_patience=best_main_spec.early_stopping_patience,
        restore_best_weights=best_main_spec.restore_best_weights,
        random_seed=best_main_spec.random_seed,
        threshold=best_main_spec.threshold,
    )
