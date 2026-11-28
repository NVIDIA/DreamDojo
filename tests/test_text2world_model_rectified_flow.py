# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


def _ensure_torch_runtime():
    """Import torch, falling back to a minimal numpy shim only if numpy is broken."""
    try:
        import numpy as np

        if not hasattr(np, "ndarray"):
            raise ImportError("broken numpy installation")
    except ImportError:

        class _NumpyShim(types.ModuleType):
            __version__ = "2.0.0"
            ndarray = type("ndarray", (), {})
            bool_ = bool
            number = (int, float, complex)
            object_ = object
            generic = object

            def __getattr__(self, name: str):
                if name.startswith("__"):
                    raise AttributeError(name)
                return lambda *args, **kwargs: None

        sys.modules["numpy"] = _NumpyShim("numpy")

    import torch

    return torch


def _load_rectified_flow_cls():
    """Load Text2WorldModelRectifiedFlow directly when full CUDA deps are absent."""
    _ensure_torch_runtime()
    try:
        from cosmos_predict2._src.predict2.models import (
            text2world_model_rectified_flow,
        )

        return text2world_model_rectified_flow.Text2WorldModelRectifiedFlow
    except (ImportError, RuntimeError, AttributeError):
        pass

    class _StubModule(types.ModuleType):
        def __init__(self, name: str) -> None:
            super().__init__(name)
            self.__path__ = []

        def __getattr__(self, name: str):
            if name.startswith("__"):
                raise AttributeError(name)

            class _Dummy:
                def __init__(self, *args, **kwargs) -> None:
                    pass

                def __call__(self, *args, **kwargs):
                    return _Dummy()

                def __getattr__(self, attr: str):
                    return _Dummy()

                def __mro_entries__(self, bases):
                    return (object,)

            return _Dummy()

    stub_names = [
        "megatron",
        "megatron.core",
        "megatron.core.parallel_state",
        "cosmos_predict2",
        "cosmos_predict2._src",
        "cosmos_predict2._src.imaginaire",
        "cosmos_predict2._src.imaginaire.flags",
        "cosmos_predict2._src.imaginaire.lazy_config",
        "cosmos_predict2._src.imaginaire.model",
        "cosmos_predict2._src.imaginaire.utils",
        "cosmos_predict2._src.imaginaire.utils.checkpointer",
        "cosmos_predict2._src.imaginaire.utils.context_parallel",
        "cosmos_predict2._src.imaginaire.utils.count_params",
        "cosmos_predict2._src.imaginaire.utils.denoise_prediction",
        "cosmos_predict2._src.imaginaire.utils.ema",
        "cosmos_predict2._src.imaginaire.utils.fsdp_helper",
        "cosmos_predict2._src.imaginaire.utils.optim_instantiate",
        "cosmos_predict2._src.predict2",
        "cosmos_predict2._src.predict2.conditioner",
        "cosmos_predict2._src.predict2.datasets",
        "cosmos_predict2._src.predict2.datasets.utils",
        "cosmos_predict2._src.predict2.models",
        "cosmos_predict2._src.predict2.models.fm_solvers_unipc",
        "cosmos_predict2._src.predict2.models.text2world_model",
        "cosmos_predict2._src.predict2.modules",
        "cosmos_predict2._src.predict2.modules.denoiser_scaling",
        "cosmos_predict2._src.predict2.networks",
        "cosmos_predict2._src.predict2.networks.model_weights_stats",
        "cosmos_predict2._src.predict2.schedulers",
        "cosmos_predict2._src.predict2.schedulers.rectified_flow",
        "cosmos_predict2._src.predict2.text_encoders",
        "cosmos_predict2._src.predict2.text_encoders.text_encoder",
        "cosmos_predict2._src.predict2.tokenizers",
        "cosmos_predict2._src.predict2.tokenizers.base_vae",
        "cosmos_predict2._src.predict2.utils",
        "cosmos_predict2._src.predict2.utils.dtensor_helper",
        "external",
        "external.lam",
        "external.lam.model",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for name in stub_names:
            sys.modules[name] = _StubModule(name)
        repo_root = Path(__file__).resolve().parents[1]
        module_path = (
            repo_root / "cosmos_predict2" / "_src" / "predict2" / "models" / "text2world_model_rectified_flow.py"
        )
        spec = importlib.util.spec_from_file_location("_rf_model_under_test", module_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Text2WorldModelRectifiedFlow
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def _build_model_with_predictions(torch, rf_cls, vt_pred, vt_target):
    model = rf_cls.__new__(rf_cls)
    model.config = SimpleNamespace(
        text_encoder_config=None,
        use_high_sigma_strategy=False,
    )
    model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
    model.tensor_kwargs_fp32 = {"device": "cpu", "dtype": torch.float32}
    model.lam = SimpleNamespace(
        lam=lambda lam_input: {"z_rep": torch.ones((lam_input["videos"].shape[0], 1, 1, 32), dtype=torch.float32)}
    )
    x0 = torch.zeros_like(vt_target)
    condition = SimpleNamespace()
    model.get_data_and_condition = lambda batch: (None, x0, condition)
    model.broadcast_split_for_model_parallelsim = lambda x, c, eps, t: (x, c, eps, t)
    model.rectified_flow = SimpleNamespace(
        sample_train_time=lambda bs: torch.full((bs,), 0.5, dtype=torch.float32),
        get_discrete_timestamp=lambda t, kwargs: t.squeeze(-1),
        get_sigmas=lambda ts, kwargs: ts,
        get_interpolation=lambda eps, x, sigmas: (x, vt_target),
        train_time_weight=lambda ts, kwargs: torch.ones((ts.shape[0],), dtype=torch.float32),
    )
    model.denoise = lambda noise, xt_B_C_T_H_W, timesteps_B_T, condition: vt_pred
    return model


def _make_batch(torch, batch_size: int = 1):
    return {
        "lam_video": torch.zeros((batch_size, 4, 2, 2, 3), dtype=torch.float32),
        "action": torch.ones((batch_size, 2, 384), dtype=torch.float32),
    }


def test_temporal_consistency_loss_ignores_channel_diffs_when_constant_in_time():
    torch = _ensure_torch_runtime()
    rf_cls = _load_rectified_flow_cls()

    vt_target = torch.zeros((1, 4, 3, 2, 2), dtype=torch.float32)
    vt_pred = torch.zeros((1, 4, 3, 2, 2), dtype=torch.float32)
    for c in range(4):
        vt_pred[:, c] = float(c)

    model = _build_model_with_predictions(torch, rf_cls, vt_pred, vt_target)
    _, loss = model.forward(_make_batch(torch))

    expected_velocity_mse = torch.mean((vt_pred - vt_target) ** 2)
    torch.testing.assert_close(loss, expected_velocity_mse)


def test_temporal_consistency_loss_penalizes_temporal_diffs_when_constant_in_channel():
    torch = _ensure_torch_runtime()
    rf_cls = _load_rectified_flow_cls()

    vt_target = torch.zeros((1, 4, 3, 2, 2), dtype=torch.float32)
    vt_pred = torch.zeros((1, 4, 3, 2, 2), dtype=torch.float32)
    for t in range(3):
        vt_pred[:, :, t] = float(t) * 2.0

    model = _build_model_with_predictions(torch, rf_cls, vt_pred, vt_target)
    _, loss = model.forward(_make_batch(torch))

    expected_velocity_mse = torch.mean((vt_pred - vt_target) ** 2)
    pred_diff = vt_pred[:, :, 1:] - vt_pred[:, :, :-1]
    target_diff = vt_target[:, :, 1:] - vt_target[:, :, :-1]
    expected_temporal_mse = torch.mean((pred_diff - target_diff) ** 2)
    expected = expected_velocity_mse + 0.1 * expected_temporal_mse
    torch.testing.assert_close(loss, expected)


def test_temporal_consistency_loss_handles_single_frame_without_nan():
    torch = _ensure_torch_runtime()
    rf_cls = _load_rectified_flow_cls()

    vt_target = torch.zeros((1, 4, 1, 2, 2), dtype=torch.float32)
    vt_pred = torch.full((1, 4, 1, 2, 2), 2.0, dtype=torch.float32)

    model = _build_model_with_predictions(torch, rf_cls, vt_pred, vt_target)
    _, loss = model.forward(_make_batch(torch))

    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, torch.tensor(4.0, dtype=torch.float32))
