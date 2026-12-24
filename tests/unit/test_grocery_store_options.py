# SPDX-License-Identifier: Apache-2.0
"""``grocery_store``'s ``GroceryStoreOptions``: the shipped scene, round-trip and JSON Schema."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from openral_core import SimEnvironment, SimScene, VLASpec
from openral_core.exceptions import ROSConfigError
from openral_sim import SCENES
from openral_sim.backends.grocery_store import GroceryStoreOptions
from pydantic import ValidationError

_ROOT = Path(__file__).resolve().parents[2]
_FINITE = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False)
_POSITIVE = st.floats(min_value=1e-3, max_value=10.0, allow_nan=False)


def test_shipped_scene_validates_against_the_registered_options_model() -> None:
    sc = SimScene.from_yaml(str(_ROOT / "scenes/sim/openamrobot_v2_upstream_grocery_store.yaml"))
    opts = SCENES.validate_options(sc.scene.id, sc.scene.backend_options)
    assert isinstance(opts, GroceryStoreOptions)
    assert (opts.lift_height_m, opts.hold_s) == (0.03, 1.0)


@settings(max_examples=50, deadline=None)
@given(
    pose=st.none() | st.tuples(*[_FINITE] * 7),
    nominal=st.tuples(_FINITE, _FINITE, _FINITE),
    x_offset=st.tuples(_FINITE, _FINITE),
    yaw=st.tuples(_FINITE, _FINITE),
    lift=_POSITIVE,
    hold=_POSITIVE,
    settle=st.floats(min_value=0.0, max_value=5.0, allow_nan=False),
)
def test_options_round_trip_through_json(
    pose: tuple[float, ...] | None,
    nominal: tuple[float, float, float],
    x_offset: tuple[float, float],
    yaw: tuple[float, float],
    lift: float,
    hold: float,
    settle: float,
) -> None:
    opts = GroceryStoreOptions(
        product_pose=pose,
        nominal_position=nominal,
        x_offset=x_offset,
        yaw=yaw,
        lift_height_m=lift,
        hold_s=hold,
        settle_s=settle,
    )
    assert GroceryStoreOptions.model_validate_json(opts.model_dump_json()) == opts


def test_json_schema_names_every_field_and_forbids_extras() -> None:
    schema = GroceryStoreOptions.model_json_schema()
    assert set(schema["properties"]) == set(GroceryStoreOptions.model_fields)
    assert schema["additionalProperties"] is False
    with pytest.raises(ValidationError):
        GroceryStoreOptions.model_validate({"hold_s": 0.0})
    with pytest.raises(ValidationError):
        GroceryStoreOptions.model_validate({"unknown": 1})


@pytest.mark.parametrize("field", ["hold_s", "settle_s", "lift_height_m"])
def test_infinity_is_refused_before_any_twin_loads(field: str) -> None:
    with pytest.raises(ValidationError):
        GroceryStoreOptions.model_validate({field: float("inf")})


def test_another_robot_is_refused_before_any_twin_loads() -> None:
    """The store is composed around upstream's robot; the restock robot's rows do not fit it."""
    sc = SimScene.from_yaml(str(_ROOT / "scenes/sim/openamrobot_v2_upstream_grocery_store.yaml"))
    env = SimEnvironment(
        robot_id="openamrobot_v2",
        scene=sc.scene,
        task=sc.task,
        vla=VLASpec(id="zero", weights_uri="zero", device="cpu"),
        seed=0,
    )
    with pytest.raises(ROSConfigError, match=r"needs the openamrobot_v2_upstream manifest.*_v2'"):
        SCENES.get("grocery_store")(env)
