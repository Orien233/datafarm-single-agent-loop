"""CPU unit tests for the Isaac Lab 3.0 PhysX simulation backend migration.

These tests verify IR backend identifiers, PhysX SimulationCfg / solver configuration,
PhysX contact report parsing, USD PhysX variant/schema authoring, and IK backend defaults
without starting Kit or claiming GPU PhysX execution.
"""
from __future__ import annotations

from types import ModuleType, SimpleNamespace
import sys

import pytest

from datafarm.adapters.sim import isaac_scene, scene_runtime
from datafarm.ir import scene_graph
from datafarm.simulation import tcp_control


def test_scene_graph_default_backend_is_isaaclab_physx():
    assert scene_graph.PHYSX_BACKEND == {
        "name": "isaaclab",
        "version": "3.0.0",
        "physics": "physx",
    }
    assert scene_graph.BACKEND == scene_graph.PHYSX_BACKEND
    assert scene_graph.NATIVE_MUJOCO_BACKEND["physics"] == "mujoco_native"


def test_tcp_control_default_backend_is_physx_ik():
    import inspect
    source = inspect.getsource(tcp_control.TCPMotionService.capabilities)
    assert '"isaaclab_physx_differential_ik"' in source
    assert "newton_differential_ik" not in source


def test_make_and_resolve_physx_simulation_cfg(monkeypatch):
    captured: dict = {}

    class FakePhysxCfg:
        def __init__(self, **kwargs):
            captured["physx_kwargs"] = kwargs
            for k, v in kwargs.items():
                setattr(self, k, v)

    class FakeSimulationCfg:
        def __init__(self, **kwargs):
            captured["sim_kwargs"] = kwargs
            for k, v in kwargs.items():
                setattr(self, k, v)

    for name, attrs in {
        "isaaclab": {},
        "isaaclab.sim": {"SimulationCfg": FakeSimulationCfg},
        "isaaclab_physx": {},
        "isaaclab_physx.physics": {"PhysxCfg": FakePhysxCfg},
    }.items():
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = isaac_scene.make_physx_simulation_cfg(
        dt=1.0 / 120.0,
        device="cuda:0",
        solver_type=1,
        min_position_iteration_count=6,
        min_velocity_iteration_count=2,
        enable_ccd=True,
    )
    assert cfg.dt == pytest.approx(1.0 / 120.0)
    assert cfg.device == "cuda:0"
    assert cfg.physics.solver_type == 1
    assert cfg.physics.min_position_iteration_count == 6
    assert cfg.physics.min_velocity_iteration_count == 2
    assert cfg.physics.enable_ccd is True

    # Fallback when robot package's make_simulation_cfg does not recognize 'physx'
    def legacy_make_sim(asset, backend):
        if backend != "newton_mjwarp":
            raise ValueError(f"unsupported backend: {backend}")
        return "unexpected"

    resolved = isaac_scene.resolve_physx_simulation_cfg(legacy_make_sim, "airbot_single")
    assert isinstance(resolved, FakeSimulationCfg)
    assert resolved.physics.solver_type == 1

    # Fallback when robot package's make_robot_cfg only accepts 1 arg or rejects 'physx'
    def legacy_make_robot(asset, backend="default"):
        if backend == "physx":
            raise ValueError("physx not listed")
        return {"asset": asset, "backend": backend}

    assert isaac_scene.resolve_physx_robot_cfg(legacy_make_robot, "airbot_single") == {
        "asset": "airbot_single",
        "backend": "default",
    }


def test_physx_contacts_with_coverage_parses_contact_report(monkeypatch):
    headers = [
        SimpleNamespace(
            actor0="/World/envs/env_0/ObjectPlate/body",
            actor1="/World/envs/env_0/ObjectTable/top",
            contact_data_offset=0,
            num_contact_data=2,
        ),
        SimpleNamespace(
            actor0="/World/envs/env_0/ObjectPlate/body",
            actor1="/World/ground",
            contact_data_offset=2,
            num_contact_data=1,
        ),
    ]
    data = [
        SimpleNamespace(separation=-0.0012),
        SimpleNamespace(separation=0.0005),
        SimpleNamespace(separation=-0.0004),
    ]
    iface = SimpleNamespace(get_contact_report=lambda: (headers, data))
    omni_mod = ModuleType("omni")
    physx_mod = ModuleType("omni.physx")
    physx_mod.get_physx_contact_report_interface = lambda: iface
    omni_mod.physx = physx_mod
    monkeypatch.setitem(sys.modules, "omni", omni_mod)
    monkeypatch.setitem(sys.modules, "omni.physx", physx_mod)

    result = isaac_scene.contacts_with_coverage(["object.plate", "object.table"])
    assert result["coverage"] == "complete"
    assert result["detected"] == 2
    assert result["capacity"] == 2
    assert len(result["rows"]) == 2
    first = result["rows"][0]
    assert first["a"] == "object.plate"
    assert first["b"] == "object.table"
    assert first["body_a"] == "usd:/World/envs/env_0/ObjectPlate/body"
    assert first["body_b"] == "usd:/World/envs/env_0/ObjectTable/top"
    assert first["dist_m"] == pytest.approx(-0.0012)
    second = result["rows"][1]
    assert second["a"] == "object.plate"
    assert second["b"] is None
    assert second["dist_m"] == pytest.approx(-0.0004)


def test_configure_and_verify_physx_solver_settings():
    sim_cfg = SimpleNamespace(
        physics=SimpleNamespace(
            solver_type=0,
            min_position_iteration_count=4,
            min_velocity_iteration_count=1,
        )
    )
    runtime = {
        "backend": "physx",
        "solver": {
            "solver_type": 1,
            "min_position_iteration_count": 8,
            "min_velocity_iteration_count": 2,
            "num_substeps": 4,
        },
    }
    scene_runtime.configure_solver_substeps(sim_cfg, runtime)
    assert sim_cfg.physics.solver_type == 1
    assert sim_cfg.physics.min_position_iteration_count == 8
    assert sim_cfg.physics.min_velocity_iteration_count == 2

    # PhysX SimulationContext has solver_type on cfg.physics and no Newton _num_substeps
    fake_sim = SimpleNamespace(cfg=sim_cfg, physics_manager=SimpleNamespace())
    scene_runtime.verify_solver_substeps(fake_sim, runtime)
