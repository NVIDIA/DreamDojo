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

import pytest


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


def _build_minimal_model(torch, rf_cls, batch_size: int, num_frames: int = 2):
    model = rf_cls.__new__(rf_cls)
    model.config = SimpleNamespace(
        text_encoder_config=None,
        use_high_sigma_strategy=False,
    )
    model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
    model.tensor_kwargs_fp32 = {"device": "cpu", "dtype": torch.float32}

    def _fake_lam(lam_input):
        videos = lam_input["videos"]  # (B*P, 2, H, W, C)
        token_ids = videos[:, 0, 0, 0, :1]
        z_rep = token_ids.reshape(-1, 1, 1, 1).expand(-1, 1, 1, 32).clone()
        return {"z_rep": z_rep}

    model.lam = SimpleNamespace(lam=_fake_lam)
    x0 = torch.zeros((batch_size, 16, num_frames, 2, 2), dtype=torch.float32)
    condition = SimpleNamespace()
    model.get_data_and_condition = lambda batch: (None, x0, condition)
    model.broadcast_split_for_model_parallelsim = lambda x, c, eps, t: (x, c, eps, t)
    model.rectified_flow = SimpleNamespace(
        sample_train_time=lambda bs: torch.full((bs,), 0.5, dtype=torch.float32),
        get_discrete_timestamp=lambda t, kwargs: t.squeeze(-1),
        get_sigmas=lambda ts, kwargs: ts,
        get_interpolation=lambda eps, x, sigmas: (x, torch.zeros_like(x)),
        train_time_weight=lambda ts, kwargs: torch.ones((ts.shape[0],), dtype=torch.float32),
    )
    model.denoise = lambda noise, xt_B_C_T_H_W, timesteps_B_T, condition: torch.zeros_like(xt_B_C_T_H_W)
    return model


@pytest.mark.parametrize("batch_size,num_steps", [(2, 3), (3, 4), (1, 1)])
def test_forward_preserves_batch_and_time_order_for_lam_actions(batch_size: int, num_steps: int) -> None:
    torch = _ensure_torch_runtime()
    rf_cls = _load_rectified_flow_cls()
    model = _build_minimal_model(torch, rf_cls, batch_size=batch_size)

    lam_video = torch.zeros((batch_size, num_steps * 2, 2, 2, 3), dtype=torch.float32)
    expected = torch.zeros((batch_size, num_steps, 32), dtype=torch.float32)
    for b in range(batch_size):
        for t in range(num_steps):
            val = float(b * 100 + t + 1)
            lam_video[b, t * 2 : (t + 1) * 2] = val
            expected[b, t] = val

    data_batch = {
        "lam_video": lam_video,
        "action": torch.ones((batch_size, num_steps, 384), dtype=torch.float32),
    }

    model.forward(data_batch)
    torch.testing.assert_close(data_batch["action"][:, :, -32:], expected)


def test_forward_lam_actions_are_isolated_across_batch_samples() -> None:
    torch = _ensure_torch_runtime()
    rf_cls = _load_rectified_flow_cls()
    model = _build_minimal_model(torch, rf_cls, batch_size=2)

    def _make_batch(sample1_offset: float):
        lam_video = torch.zeros((2, 6, 2, 2, 3), dtype=torch.float32)
        for t in range(3):
            lam_video[0, t * 2 : (t + 1) * 2] = float(t + 1)
            lam_video[1, t * 2 : (t + 1) * 2] = sample1_offset + float(t + 1)
        return {
            "lam_video": lam_video,
            "action": torch.ones((2, 3, 384), dtype=torch.float32),
        }

    batch_a = _make_batch(100.0)
    batch_b = _make_batch(500.0)
    model.forward(batch_a)
    model.forward(batch_b)

    torch.testing.assert_close(batch_a["action"][0, :, -32:], batch_b["action"][0, :, -32:])
