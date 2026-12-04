"""Kết nối MongoDB Atlas. Dữ liệu lớp, ảnh, báo cáo và camera không ghi ra đĩa khi đã cấu hình."""

from __future__ import annotations

import os
import threading
from pathlib import Path

_ENV_LOADED = False
_client = None
_lock = threading.Lock()
# True khi URI có nhưng kết nối/TLS thất bại → app chạy local, không crash lúc khởi động
_mongo_failed = False
_mongo_fail_msg = ""


def load_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def enabled() -> bool:
    """Có MONGODB_URI trong .env (chưa chắc đã kết nối được)."""
    load_env()
    return bool((os.environ.get("MONGODB_URI") or "").strip())


def available() -> bool:
    """URI có và lần kết nối gần nhất thành công."""
    if not enabled() or _mongo_failed:
        return False
    return get_db() is not None


def database_name() -> str:
    load_env()
    return (os.environ.get("MONGODB_DB") or "luanvan").strip() or "luanvan"


def _ca_file() -> str | None:
    """Gói chứng chỉ gốc (certifi) — tránh CERTIFICATE_VERIFY_FAILED trên macOS."""
    try:
        import certifi

        return certifi.where()
    except Exception:
        return None


def _patch_tls_for_libressl(client) -> None:
    """Python 3.9 trên macOS dùng LibreSSL 2.8. PyMongo tái sử dụng TLS session
    và lần kết nối sau lỗi BAD_PSK_IDENTITY. Giữ TLS 1.2 và không gửi session cũ."""
    import ssl

    if "LibreSSL" not in getattr(ssl, "OPENSSL_VERSION", ""):
        return
    pool = client.options.pool_options
    getter = pool._ssl_context
    ctx = getter() if callable(getter) else getter
    if ctx is None or getattr(ctx, "_luanvan_tls_patched", False):
        return
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    original = ctx.wrap_socket

    def wrap_socket(*args, **kwargs):
        kwargs.pop("session", None)
        return original(*args, **kwargs)

    ctx.wrap_socket = wrap_socket
    ctx._luanvan_tls_patched = True


def _mark_failed(exc: BaseException) -> None:
    global _client, _mongo_failed, _mongo_fail_msg
    _mongo_failed = True
    _mongo_fail_msg = str(exc).split("\n", 1)[0][:200]
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    _client = None
    print(
        f"[MongoDB] Không kết nối được — chạy chế độ local. "
        f"({_mongo_fail_msg})"
    )


def get_db():
    """Database Atlas, hoặc None khi chưa có URI / kết nối thất bại."""
    global _client, _mongo_failed
    if not enabled() or _mongo_failed:
        return None
    with _lock:
        if _mongo_failed:
            return None
        if _client is None:
            from pymongo import MongoClient

            uri = os.environ["MONGODB_URI"].strip()
            kwargs = dict(
                serverSelectionTimeoutMS=8000,
                connectTimeoutMS=10000,
                socketTimeoutMS=20000,
                maxPoolSize=20,
                tz_aware=True,
            )
            ca = _ca_file()
            if ca:
                kwargs["tlsCAFile"] = ca
            try:
                _client = MongoClient(uri, **kwargs)
                _patch_tls_for_libressl(_client)
                # Kiểm tra sớm để tránh crash sâu trong CameraRegistry / load_config
                _client.admin.command("ping")
            except Exception as exc:  # noqa: BLE001
                _mark_failed(exc)
                return None
        return _client[database_name()]


def ping() -> str:
    db = get_db()
    if db is None:
        if _mongo_failed:
            raise RuntimeError(f"MongoDB lỗi: {_mongo_fail_msg or 'không kết nối được'}")
        raise RuntimeError("Chưa có MONGODB_URI trong file .env")
    db.command("ping")
    return database_name()
