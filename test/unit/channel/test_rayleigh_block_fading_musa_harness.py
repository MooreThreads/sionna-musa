"""Direct, single-process public-path receipt harness for RayleighBlockFading.

This is intentionally a script rather than a pytest test.  It is run once with
the supplied S5000 Torch-MUSA runtime; every gate is evaluated in that one
process and exactly one terminal outcome is emitted.
"""

from __future__ import annotations

import importlib.resources as _stdlib_resources
import importlib.util
import os
import re
import sys
import types
from typing import Callable


HARNESS_CONTRACT = {
    "dynamic_gpu": True,
    "workspace_only": True,
    "no_cpu_fallback": True,
    "substantive_validation": True,
    "maximum_persisted_bytes": 40960,
    "maximum_persisted_events": 200,
}

VERIFICATION_CONTRACT = {
    "required": (
        "tracked-public-harness",
        "single-outcome",
        "twelve-gates",
        "real-s5000-residency",
        "gpg-signed-clean-direct-child",
    ),
    "no_skipped_gate_pass": True,
    "technical_success_is_not_acceptance": True,
}


def _optional_import_shims() -> None:
    """Keep the public package importable with the intentionally small wheelhouse.

    The channel path itself does not use plotting or resource-file helpers, but
    ``sionna.phy`` imports those optional modules eagerly.  The wheelhouse does
    not contain them, so provide import-only shims without changing production
    code or the exercised public channel path.
    """

    if importlib.util.find_spec("matplotlib") is None:
        matplotlib = types.ModuleType("matplotlib")
        matplotlib.__file__ = "/runtime-shim/matplotlib.py"
        matplotlib.__path__ = []
        pyplot = types.ModuleType("matplotlib.pyplot")
        pyplot.__file__ = "/runtime-shim/pyplot.py"
        colors = types.ModuleType("matplotlib.colors")
        colors.__file__ = "/runtime-shim/colors.py"
        markers = types.ModuleType("matplotlib.markers")
        markers.__file__ = "/runtime-shim/markers.py"

        class Figure:
            pass

        class Axes:
            pass

        class MarkerStyle:
            def __init__(self, *_args, **_kwargs):
                pass

            def get_marker(self):
                return "_"

        pyplot.Figure = Figure
        pyplot.Axes = Axes
        pyplot.__getattr__ = lambda _name: (lambda *_args, **_kwargs: None)
        colors.ListedColormap = lambda *_args, **_kwargs: types.SimpleNamespace(N=1)
        colors.BoundaryNorm = lambda *_args, **_kwargs: object()
        markers.MarkerStyle = MarkerStyle
        matplotlib.pyplot = pyplot
        matplotlib.colors = colors
        matplotlib.markers = markers
        sys.modules.update(
            {
                "matplotlib": matplotlib,
                "matplotlib.pyplot": pyplot,
                "matplotlib.colors": colors,
                "matplotlib.markers": markers,
            }
        )

    if importlib.util.find_spec("importlib_resources") is None:
        resources = types.ModuleType("importlib_resources")
        resources.__file__ = "/runtime-shim/importlib_resources.py"
        resources.files = _stdlib_resources.files
        resources.as_file = _stdlib_resources.as_file
        sys.modules["importlib_resources"] = resources


def _first_missing(exc: BaseException) -> str:
    """Extract only the first missing library/module from an import failure."""

    seen: set[int] = set()
    current: BaseException | None = exc
    texts: list[str] = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        texts.append(str(current))
        current = current.__cause__ or current.__context__
    joined = "\n".join(texts)
    library = re.search(r"lib[\w.+-]+\.so(?:\.\d+)*", joined)
    if library:
        return library.group(0)
    module = re.search(r"No module named ['\"]?([^'\"\s]+)", joined)
    if module:
        return module.group(1)
    first_line = next((line.strip() for line in joined.splitlines() if line.strip()), "import")
    return first_line[:180]


def _stats(tensor) -> tuple[float, float, float, float, float]:
    values = tensor.reshape(-1)
    return (
        float(values.abs().square().mean().item()),
        float(values.real.mean().item()),
        float(values.imag.mean().item()),
        float(values.real.var(unbiased=True).item()),
        float(values.imag.var(unbiased=True).item()),
    )


def _normal_stats_ok(stats: tuple[float, float, float, float, float]) -> bool:
    power, real_mean, imag_mean, real_var, imag_var = stats
    return (
        abs(power - 1.0) < 0.08
        and abs(real_mean) < 0.08
        and abs(imag_mean) < 0.08
        and abs(real_var - 0.5) < 0.08
        and abs(imag_var - 0.5) < 0.08
    )


def main() -> int:
    # These are defaults only; no physical-device selector is introduced.
    os.environ.setdefault("MUSA_CPU_FALLBACK", "0")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    os.environ.setdefault("USER", "agent")
    os.environ.setdefault("LOGNAME", os.environ["USER"])

    try:
        _optional_import_shims()
        import torch

        from sionna.phy import config
        from sionna.phy.channel import RayleighBlockFading
    except Exception as exc:  # import receipt must contain no gate claims
        print(f"OUTCOME=INCONCLUSIVE missing={_first_missing(exc)}")
        return 2

    gate_names = (
        "public_call",
        "config_path",
        "musa_residency",
        "musa_sync",
        "musa_seed",
        "musa_stats",
        "cpu_shape_dtype",
        "cpu_stats",
        "boundary_shape",
        "invalid_device",
        "invalid_input",
        "no_cpu_fallback",
    )
    gates: dict[str, str] = {}
    metrics: dict[str, tuple[float, ...]] = {}
    trace = {"musa_count": 0, "rng": 0}
    nominal: tuple[object, object] | None = None
    channel_musa = None

    config_type = type(config)
    original_count = config_type._musa_device_count
    original_rng = config_type.torch_rng

    def counted_musa_count() -> int:
        trace["musa_count"] += 1
        return original_count()

    def counted_rng(self, device=None):
        trace["rng"] += 1
        return original_rng(self, device)

    config_type._musa_device_count = staticmethod(counted_musa_count)
    config_type.torch_rng = counted_rng

    def public_call() -> None:
        nonlocal nominal, channel_musa
        if "musa:0" not in config.available_devices:
            raise RuntimeError("musa:0 unavailable")
        config.seed = 20260903
        channel_musa = RayleighBlockFading(
            num_rx=2,
            num_rx_ant=2,
            num_tx=2,
            num_tx_ant=2,
            device="musa:0",
        )
        h, tau = channel_musa(batch_size=8, num_time_steps=4, sampling_frequency=15e3)
        expected_h = (8, 2, 2, 2, 2, 1, 4)
        expected_tau = (8, 2, 2, 1)
        if tuple(h.shape) != expected_h or tuple(tau.shape) != expected_tau:
            raise AssertionError(f"nominal shape {tuple(h.shape)} {tuple(tau.shape)}")
        if h.dtype != torch.complex64 or tau.dtype != torch.float32:
            raise AssertionError("nominal dtype")
        if not bool(torch.all(tau == 0).item()):
            raise AssertionError("nominal delay")
        nominal = (h, tau)

    def config_path() -> None:
        if trace["musa_count"] < 1 or trace["rng"] < 2:
            raise AssertionError(f"Config not reached ({trace})")

    def musa_residency() -> None:
        if nominal is None or channel_musa is None:
            raise AssertionError("nominal call missing")
        h, tau = nominal
        if str(h.device) != "musa:0" or str(tau.device) != "musa:0":
            raise AssertionError("output residency")
        if str(channel_musa.torch_rng.device) != "musa:0":
            raise AssertionError("generator residency")

    def musa_sync() -> None:
        if nominal is None:
            raise AssertionError("nominal call missing")
        torch.musa.synchronize()
        if not bool(torch.isfinite(nominal[0].real).all().item()):
            raise AssertionError("non-finite MUSA result")

    def musa_seed() -> None:
        config.seed = 13579
        first, first_tau = RayleighBlockFading(1, 1, 1, 1, device="musa:0")(8, 4)
        config.seed = 13579
        second, second_tau = RayleighBlockFading(1, 1, 1, 1, device="musa:0")(8, 4)
        if not torch.equal(first, second) or not torch.equal(first_tau, second_tau):
            raise AssertionError("seed repeatability")

    def musa_stats() -> None:
        config.seed = 24680
        h, _ = RayleighBlockFading(1, 1, 1, 1, device="musa:0")(8192, 1)
        values = _stats(h)
        metrics["musa"] = values
        if not _normal_stats_ok(values):
            raise AssertionError("MUSA normal statistics")

    def cpu_shape_dtype() -> None:
        config.seed = 97531
        h, tau = RayleighBlockFading(1, 1, 1, 1, device="cpu")(8, 4)
        if tuple(h.shape) != (8, 1, 1, 1, 1, 1, 4) or tuple(tau.shape) != (8, 1, 1, 1):
            raise AssertionError("CPU shape")
        if h.dtype != torch.complex64 or tau.dtype != torch.float32:
            raise AssertionError("CPU dtype")
        if not bool(torch.all(tau == 0).item()):
            raise AssertionError("CPU delay")

    def cpu_stats() -> None:
        config.seed = 86420
        h, _ = RayleighBlockFading(1, 1, 1, 1, device="cpu")(8192, 1)
        values = _stats(h)
        metrics["cpu"] = values
        if not _normal_stats_ok(values):
            raise AssertionError("CPU normal statistics")

    def boundary_shape() -> None:
        h, tau = RayleighBlockFading(1, 1, 1, 1, device="musa:0")(1, 1)
        if tuple(h.shape) != (1, 1, 1, 1, 1, 1, 1) or tuple(tau.shape) != (1, 1, 1, 1):
            raise AssertionError("boundary shape")

    def invalid_device() -> None:
        try:
            RayleighBlockFading(1, 1, 1, 1, device="musa:999")
        except ValueError as exc:
            if "Invalid device" not in str(exc):
                raise AssertionError("wrong invalid-device error") from exc
        else:
            raise AssertionError("invalid device accepted")

    def invalid_input() -> None:
        try:
            RayleighBlockFading(1, 1, 1, 1, device="musa:0")(-1, 1)
        except (RuntimeError, ValueError):
            return
        raise AssertionError("invalid input accepted")

    def no_cpu_fallback() -> None:
        if os.environ.get("MUSA_CPU_FALLBACK") != "0":
            raise AssertionError("MUSA_CPU_FALLBACK is not 0")
        if nominal is None or nominal[0].device.type != "musa" or nominal[1].device.type != "musa":
            raise AssertionError("MUSA call fell back to CPU")

    checks: tuple[tuple[str, Callable[[], None]], ...] = (
        ("public_call", public_call),
        ("config_path", config_path),
        ("musa_residency", musa_residency),
        ("musa_sync", musa_sync),
        ("musa_seed", musa_seed),
        ("musa_stats", musa_stats),
        ("cpu_shape_dtype", cpu_shape_dtype),
        ("cpu_stats", cpu_stats),
        ("boundary_shape", boundary_shape),
        ("invalid_device", invalid_device),
        ("invalid_input", invalid_input),
        ("no_cpu_fallback", no_cpu_fallback),
    )

    try:
        for name, check in checks:
            try:
                check()
            except Exception:
                gates[name] = "FAIL"
            else:
                gates[name] = "PASS"
    finally:
        config_type._musa_device_count = staticmethod(original_count)
        config_type.torch_rng = original_rng

    # Defensive completeness check prevents an accidentally skipped gate from
    # being reported as a successful run.
    if tuple(gates) != gate_names:
        print("OUTCOME=NO_GO gate_set_incomplete")
        return 1

    gate_text = " ".join(f"{name}={gates[name]}" for name in gate_names)
    print(f"GATES {gate_text}")
    if metrics:
        print(
            "STATS "
            + " ".join(
                f"{name}=" + ",".join(f"{value:.5f}" for value in metrics[name])
                for name in ("musa", "cpu")
                if name in metrics
            )
        )
    failed = [name for name in gate_names if gates[name] != "PASS"]
    if failed:
        print(f"OUTCOME=NO_GO failed={','.join(failed)}")
        return 1
    print("OUTCOME=GO gates=12/12 device=musa:0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
