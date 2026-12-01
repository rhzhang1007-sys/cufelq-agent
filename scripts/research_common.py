"""本地研究配置与连接；凭据仅从私人 .env 读取，不写入日志。"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import socket
import ssl
from urllib.parse import urlsplit

from arena_remote import RemoteResources
from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]
BEIJING = timezone(timedelta(hours=8))


class ResearchError(RuntimeError):
    """只携带不含凭据的错误编号。"""


MESSAGES = {
    "MISSING_CREDENTIALS": "请先在本机 .env 填写课程账号和密码。",
    "PRIVATE_FILE_PERMISSIONS": "请把 .env 权限设为仅自己可读写（Mac: chmod 600 .env）。",
    "INVALID_CONFIGURATION": "研究服务配置不完整或地址格式不正确。",
    "MISSING_CA": "未找到课程 CA 证书；请完整放置学生包。",
    "NETWORK_TIMEOUT": "研究服务器连接超时。请连接校园网或学校 VPN；也可能是服务暂未启动。",
    "NETWORK_PERMISSION_DENIED": "当前执行环境不允许网络连接；这不是账号错误。",
    "NETWORK_UNREACHABLE": "研究服务器无法连接，请核对校园网/VPN和服务状态。",
    "TLS_ERROR": "课程证书校验未通过；不要关闭验证，请向管理员核对证书和地址。",
    "REMOTE_AUTHENTICATION_FAILED": "服务器未接受账号密码，请核对课程通知或改密后的密码。",
    "REMOTE_AUTHORIZATION_DENIED": "账号没有该课程的研究权限，请联系管理员。",
    "REMOTE_RATE_LIMITED": "登录或请求被限流，请停止重试并稍后再试。",
    "REMOTE_SERVICE_UNAVAILABLE": "研究服务或授权服务暂不可用。",
    "REMOTE_CONNECTION_FAILED": "研究连接未完成，请核对网络和服务器状态。",
    "DATA_NOT_AVAILABLE": "请求区间没有可用快照，请核对日期和课程数据覆盖。",
    "DATA_ACCESS_DENIED": "资源、字段或查询范围未获授权，请核对数据字典。",
    "DATA_RESULT_TOO_LARGE": "单次结果过大，请缩小区间。",
    "EMPTY_CALENDAR": "没有找到截止点前的已收盘交易日。",
    "INVALID_DATES": "查询起止日期不合法或超过可用截止点。",
    "DATA_QUALITY_ERROR": "返回数据的字段、日期、股票代码或唯一键不符合请求。",
}


def error_code(exc: Exception) -> str:
    info = getattr(exc, "error_info", None)
    code = getattr(info, "code", None) or getattr(exc, "code", None)
    if isinstance(exc, ResearchError):
        code = str(exc)
    return code if isinstance(code, str) and re.fullmatch(r"[A-Z0-9_]+", code) else type(exc).__name__


def explain_error(exc: Exception) -> str:
    code = error_code(exc)
    return f"{code}：{MESSAGES.get(code, '操作未完成；请核对配置、课程权限和数据覆盖。')}"


def settings() -> dict[str, str]:
    path = ROOT / ".env"
    if not path.is_file():
        raise ResearchError("MISSING_CREDENTIALS")
    import os
    if os.name != "nt" and path.stat().st_mode & 0o077:
        raise ResearchError("PRIVATE_FILE_PERMISSIONS")
    values = {k: v for k, v in dotenv_values(path, interpolate=False).items() if v is not None}
    if not values.get("ARENA_USERNAME") or not values.get("ARENA_PASSWORD"):
        raise ResearchError("MISSING_CREDENTIALS")
    url = urlsplit(values.get("ARENA_BASE_URL", ""))
    try:
        port = url.port or 443
    except ValueError:
        raise ResearchError("INVALID_CONFIGURATION") from None
    if (url.scheme != "https" or not url.hostname or url.username or url.password
            or url.query or url.fragment or not 1 <= port <= 65535
            or not values.get("ARENA_COURSE_ID")):
        raise ResearchError("INVALID_CONFIGURATION")
    ca = Path(values.get("ARENA_CA_FILE", ""))
    if not values.get("ARENA_CA_FILE"):
        raise ResearchError("MISSING_CA")
    if not ca.is_absolute():
        ca = ROOT / ca
    if not ca.is_file():
        raise ResearchError("MISSING_CA")
    values["ARENA_CA_FILE"] = str(ca)
    return values


def preflight(values: dict[str, str], timeout: float = 5.0) -> None:
    """先验证网络及证书，成功前不发送任何账号密码。"""
    url = urlsplit(values["ARENA_BASE_URL"])
    try:
        context = ssl.create_default_context(cafile=values["ARENA_CA_FILE"])
        with socket.create_connection((url.hostname, url.port or 443), timeout=timeout) as connection:
            with context.wrap_socket(connection, server_hostname=url.hostname):
                pass
    except (socket.timeout, TimeoutError):
        raise ResearchError("NETWORK_TIMEOUT") from None
    except ssl.SSLError:
        raise ResearchError("TLS_ERROR") from None
    except PermissionError:
        raise ResearchError("NETWORK_PERMISSION_DENIED") from None
    except OSError:
        raise ResearchError("NETWORK_UNREACHABLE") from None


def connect(values: dict[str, str], *, timeout_seconds: float = 20) -> RemoteResources:
    return RemoteResources(
        values["ARENA_BASE_URL"], course_id=values["ARENA_COURSE_ID"],
        username=values["ARENA_USERNAME"], password=values["ARENA_PASSWORD"],
        ca_file=Path(values["ARENA_CA_FILE"]), timeout_seconds=timeout_seconds,
    )


def last_closed_date(calendar, cutoff=None):
    # 保守使用截止点日期之前的完整交易日，避免把尚未完成的当天数据当作完整数据。
    upper = datetime.now(BEIJING).date()
    if cutoff is not None:
        upper = min(upper, cutoff.astimezone(BEIJING).date())
    days = [row.cal_date for row in calendar.itertuples(index=False)
            if row.exchange == "SSE" and str(row.is_open) == "1" and row.cal_date < upper]
    if not days:
        raise ResearchError("EMPTY_CALENDAR")
    return max(days)
