"""Connection settings for OpenSearch and Neptune.

Fill in your own values in `.env` (copy `.env.example` to `.env`; `.env` is
git-ignored, so real passwords never reach GitHub). Every value can also be
set as an environment variable. Two modes, as in the Sprint 6 lab notebooks:

  OPENSEARCH_MODE = aws    -> AWS OpenSearch domain: https://OPENSEARCH_HOST:443,
                              login OPENSEARCH_USER / OPENSEARCH_PASSWORD
                              (or IAM signing with OPENSEARCH_AWS_SIGV4=true)
  OPENSEARCH_MODE = local  -> local Docker OpenSearch on http://localhost:9200

  NEPTUNE_MODE = aws       -> wss://NEPTUNE_ENDPOINT:8182/gremlin (run from EC2 /
                              Workbench inside the Neptune VPC). Neptune has no
                              username/password: access is by VPC, plus IAM if
                              NEPTUNE_IAM_AUTH=true.
  NEPTUNE_MODE = local     -> local Gremlin Server on ws://localhost:8182/gremlin
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
CONNECTION_KEYS = ("OPENSEARCH_MODE", "OPENSEARCH_URL", "OPENSEARCH_HOST", "OPENSEARCH_USER",
                   "OPENSEARCH_PASSWORD", "OPENSEARCH_AWS_SIGV4", "OPENSEARCH_LOCAL_HOST",
                   "OPENSEARCH_LOCAL_PORT", "NEPTUNE_MODE", "NEPTUNE_ENDPOINT", "NEPTUNE_PORT",
                   "NEPTUNE_LOCAL_HOST", "NEPTUNE_IAM_AUTH", "AWS_REGION")


def reload_env():
    """Re-read .env (values in .env win), e.g. after you edit it while the app runs."""
    try:  # optional: pip install python-dotenv
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE, override=True)
    except ImportError:  # pragma: no cover
        pass


try:  # load .env once at import, without overriding real environment variables
    from dotenv import load_dotenv
    load_dotenv(ENV_FILE)
except ImportError:  # pragma: no cover
    pass

# Placeholders used until you fill in .env. Anything starting with REPLACE_WITH_
# or containing "xxxx" is treated as "not filled in" and gives a clear error.
PLACEHOLDERS = {
    "OPENSEARCH_HOST": "search-team1-xxxx.ap-south-1.es.amazonaws.com",
    "OPENSEARCH_USER": "REPLACE_WITH_OPENSEARCH_USERNAME",
    "OPENSEARCH_PASSWORD": "REPLACE_WITH_OPENSEARCH_PASSWORD",
    "NEPTUNE_ENDPOINT": "team1-neptune.cluster-xxxx.ap-south-1.neptune.amazonaws.com",
    "NEPTUNE_S3_BUCKET": "REPLACE_WITH_S3_BUCKET_NAME",
    "NEPTUNE_LOAD_ROLE_ARN": "arn:aws:iam::REPLACE_WITH_ACCOUNT_ID:role/NeptuneLoadFromS3",
}
DEFAULT_REGION = "ap-south-1"


def env(name, default=None):
    v = os.environ.get(name)
    return default if v in (None, "") else v


def env_bool(name, default=False):
    return str(env(name, default)).lower() in ("1", "true", "yes")


def is_placeholder(value):
    return value is None or str(value).startswith("REPLACE_WITH_") or "xxxx" in str(value) \
        or "REPLACE_WITH_" in str(value)


def require(*names):
    """Values for names; raise a readable error if any is still a placeholder."""
    vals = [env(n, PLACEHOLDERS.get(n)) for n in names]
    missing = [n for n, v in zip(names, vals) if is_placeholder(v)]
    if missing:
        raise RuntimeError(
            f"Fill in {', '.join(missing)} in .env (copy .env.example to .env first). "
            "They still hold placeholder values.")
    return vals


def fingerprint():
    """Hashable snapshot of the connection settings (for caching status checks)."""
    import hashlib
    raw = "|".join(f"{k}={os.environ.get(k, '')}" for k in CONNECTION_KEYS)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def region():
    return env("AWS_REGION", DEFAULT_REGION)


# ---------------------------------------------------------------- OpenSearch
def opensearch_mode():
    if env("OPENSEARCH_URL"):            # explicit URL (older .env files) wins
        return "url"
    return env("OPENSEARCH_MODE", "local").lower()


def opensearch_client(timeout=60):
    from opensearchpy import OpenSearch, RequestsHttpConnection

    mode = opensearch_mode()
    kw = dict(timeout=timeout, connection_class=RequestsHttpConnection)
    if mode == "aws":
        (host,) = require("OPENSEARCH_HOST")
        kw.update(hosts=[{"host": host.replace("https://", "").rstrip("/"), "port": 443}],
                  use_ssl=True, verify_certs=True, ssl_show_warn=False)
        if env_bool("OPENSEARCH_AWS_SIGV4"):
            import boto3
            from opensearchpy import AWSV4SignerAuth
            kw["http_auth"] = AWSV4SignerAuth(boto3.Session().get_credentials(), region(),
                                              env("OPENSEARCH_AWS_SERVICE", "es"))
        else:
            user, pwd = require("OPENSEARCH_USER", "OPENSEARCH_PASSWORD")
            kw["http_auth"] = (user, pwd)
    elif mode == "url":
        url = env("OPENSEARCH_URL")
        kw.update(hosts=[url], verify_certs=env_bool("OPENSEARCH_VERIFY_CERTS", url.startswith("https")))
        user = env("OPENSEARCH_USER")
        if user and not is_placeholder(user):
            kw["http_auth"] = (user, env("OPENSEARCH_PASSWORD", ""))
    else:  # local docker
        kw.update(hosts=[{"host": env("OPENSEARCH_LOCAL_HOST", "localhost"),
                          "port": int(env("OPENSEARCH_LOCAL_PORT", 9200))}],
                  use_ssl=False, verify_certs=False)
    return OpenSearch(**kw)


def opensearch_index():
    return env("OPENSEARCH_INDEX", "team1_ads")


# ------------------------------------------------------------------- Neptune
def neptune_mode():
    return env("NEPTUNE_MODE", "local").lower()


def neptune_http_url():
    """Base URL of the Neptune cluster (aws) or local Gremlin Server (local)."""
    port = env("NEPTUNE_PORT", "8182")
    if neptune_mode() == "aws":
        (host,) = require("NEPTUNE_ENDPOINT")
        return f"https://{host}:{port}"
    host = env("NEPTUNE_LOCAL_HOST", env("NEPTUNE_ENDPOINT", "localhost"))
    if is_placeholder(host):
        host = "localhost"
    scheme = "https" if env_bool("NEPTUNE_USE_SSL", False) else "http"
    return f"{scheme}://{host}:{port}"


def neptune_ws_url():
    return neptune_http_url().replace("https://", "wss://").replace("http://", "ws://") + "/gremlin"


def neptune_sigv4_headers(method, url, body=None):
    """SigV4 headers for Neptune clusters with IAM auth enabled; {} otherwise."""
    if not env_bool("NEPTUNE_IAM_AUTH"):
        return {}
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    req = AWSRequest(method=method, url=url, data=body)
    SigV4Auth(boto3.Session().get_credentials(), "neptune-db", region()).add_auth(req)
    return dict(req.headers)


def gremlin_traversal():
    """Return (g, connection) for the configured Gremlin endpoint."""
    from gremlin_python.driver.driver_remote_connection import DriverRemoteConnection
    from gremlin_python.process.anonymous_traversal import traversal

    import asyncio

    url = neptune_ws_url()
    http_url = url.replace("wss://", "https://").replace("ws://", "http://")
    kw = {"headers": neptune_sigv4_headers("GET", http_url) or None}
    try:  # inside Jupyter an event loop is already running
        asyncio.get_running_loop()
        from gremlin_python.driver.aiohttp.transport import AiohttpTransport
        kw["transport_factory"] = lambda: AiohttpTransport(call_from_event_loop=True)
    except RuntimeError:
        pass
    conn = DriverRemoteConnection(url, "g", **kw)
    return traversal().with_remote(conn), conn
