"""ModelScope Studio & standalone ASGI entrypoint for Cool Breeze dual-mode dashboard.

Defaults to safe zero-GPU `demo_replay` mode on `0.0.0.0:7860` (standard ModelScope
Studio port) with per-visitor session isolation and local capture access disabled.

When `COOL_BREEZE_MODE=local_live` is selected, host defaults strictly to loopback
(`127.0.0.1`) unless `COOL_BREEZE_ALLOW_NON_LOOPBACK=1` is explicitly set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze import __version__  # noqa: E402
from cool_breeze.web import DashboardConfig, create_app  # noqa: E402

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_mode = os.environ.get("COOL_BREEZE_MODE", "demo_replay").strip()
if _mode not in ("demo_replay", "local_live"):
    _mode = "demo_replay"

_allow_non_loopback = os.environ.get("COOL_BREEZE_ALLOW_NON_LOOPBACK", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
_trusted_hosts: list[str] = []
if _allow_non_loopback:
    _env_h = os.environ.get("COOL_BREEZE_HOST", "").strip()
    if _env_h and _env_h not in ("0.0.0.0", "::", "*"):
        _trusted_hosts.append(_env_h)
_cfg_kwargs: dict[str, object] = {
    "mode": _mode,
    "repo_root": REPO_ROOT,
    "allow_local_captures": False,
    "allow_non_loopback": _allow_non_loopback,
    "trusted_hosts": _trusted_hosts,
}
if env_base_url := os.environ.get("COOL_BREEZE_BASE_URL", "").strip():
    _cfg_kwargs["local_base_url"] = env_base_url
if env_model := os.environ.get("COOL_BREEZE_MODEL", "").strip():
    _cfg_kwargs["local_model"] = env_model

# Optional ModelScope Studio free API-Inference switch (`demo_replay` only; default stays zero-cost Sim)
if _mode == "demo_replay":
    _ms_api_key = (
        os.environ.get("MODELSCOPE_API_KEY")
        or os.environ.get("MODELSCOPE_ACCESS_TOKEN")
        or os.environ.get("COOL_BREEZE_API_INFERENCE_KEY")
        or ""
    ).strip()
    if _ms_api_key:
        _cfg_kwargs["api_inference_api_key"] = _ms_api_key
    if env_api_base := os.environ.get("COOL_BREEZE_API_INFERENCE_BASE_URL", "").strip():
        _cfg_kwargs["api_inference_base_url"] = env_api_base
    if env_api_model := os.environ.get("COOL_BREEZE_API_INFERENCE_MODEL", "").strip():
        _cfg_kwargs["api_inference_model"] = env_api_model
    if env_api_cap := os.environ.get("COOL_BREEZE_API_INFERENCE_MAX_CALLS", "").strip():
        try:
            _cfg_kwargs["api_inference_max_calls_per_session"] = max(1, min(500, int(env_api_cap)))
        except ValueError:
            pass

app = create_app(DashboardConfig(**_cfg_kwargs))  # type: ignore[arg-type]

if _mode == "demo_replay":
    from fastapi.responses import JSONResponse

    @app.api_route("/config", methods=["GET", "HEAD"], include_in_schema=False)
    async def _studio_gradio_config_probe() -> JSONResponse:
        """Stateless readiness probe shim for ModelScope Studio `sdk=gradio` launcher."""
        return JSONResponse(
            {
                "version": __version__,
                "mode": _mode,
                "status": "ok",
                "components": [],
                "dependencies": [],
            }
        )

    @app.api_route("/invoke", methods=["GET", "POST"], include_in_schema=False)
    async def _studio_fc_invoke_probe() -> JSONResponse:
        """Stateless readiness/invoke probe shim for Aliyun FC / ModelScope Studio."""
        return JSONResponse({"status": "ok", "mode": _mode, "version": __version__})


def resolve_bind_host(mode: str, env_host: str | None, *, allow_non_loopback: bool) -> str:
    """Resolve bind host safely: `local_live` defaults to loopback and rejects public bind without opt-in."""
    default_host = "127.0.0.1" if mode == "local_live" else "0.0.0.0"
    host = (env_host or default_host).strip() or default_host
    if mode == "local_live" and not allow_non_loopback and host.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind local_live dashboard to non-loopback host {host!r} "
            "without COOL_BREEZE_ALLOW_NON_LOOPBACK=1"
        )
    return host


if __name__ == "__main__":
    import uvicorn

    host = resolve_bind_host(
        _mode,
        os.environ.get("COOL_BREEZE_HOST"),
        allow_non_loopback=_allow_non_loopback,
    )
    port = int(
        os.environ.get("COOL_BREEZE_PORT")
        or os.environ.get("GRADIO_SERVER_PORT")
        or os.environ.get("PORT")
        or "7860"
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        proxy_headers=(_mode == "demo_replay"),
        forwarded_allow_ips="*" if _mode == "demo_replay" else "127.0.0.1",
    )
