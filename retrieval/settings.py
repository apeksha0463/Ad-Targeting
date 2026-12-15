"""Connection settings for OpenSearch and Neptune, read from the environment.

Values come from environment variables, optionally loaded from a local `.env`
file (never committed; copy `.env.example`). Nothing secret lives in the code.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional: pip install python-dotenv
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:  # pragma: no cover
    pass


def env(name, default=None):
    v = os.environ.get(name)
    return default if v in (None, "") else v


def env_bool(name, default=False):
    return str(env(name, default)).lower() in ("1", "true", "yes")


# ---------------------------------------------------------------- OpenSearch
def opensearch_client():
    from opensearchpy import OpenSearch, RequestsHttpConnection

    url = env("OPENSEARCH_URL", "http://localhost:9200")
    kw = dict(hosts=[url], timeout=60, connection_class=RequestsHttpConnection,
              verify_certs=env_bool("OPENSEARCH_VERIFY_CERTS", url.startswith("https")))
    if env_bool("OPENSEARCH_AWS_SIGV4"):
        import boto3
        from opensearchpy import AWSV4SignerAuth
        creds = boto3.Session().get_credentials()
        kw["http_auth"] = AWSV4SignerAuth(creds, env("AWS_REGION", "us-east-1"),
                                          env("OPENSEARCH_AWS_SERVICE", "es"))
    elif env("OPENSEARCH_USER"):
        kw["http_auth"] = (env("OPENSEARCH_USER"), env("OPENSEARCH_PASSWORD", ""))
    return OpenSearch(**kw)


def opensearch_index():
    return env("OPENSEARCH_INDEX", "team1_ads")


# ------------------------------------------------------------------- Neptune
def neptune_http_url():
    """Base HTTPS URL of the Neptune cluster (or a local Gremlin Server)."""
    host = env("NEPTUNE_ENDPOINT", "localhost")
    port = env("NEPTUNE_PORT", "8182")
    scheme = "https" if env_bool("NEPTUNE_USE_SSL", host != "localhost") else "http"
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
    SigV4Auth(boto3.Session().get_credentials(), "neptune-db",
              env("AWS_REGION", "us-east-1")).add_auth(req)
    return dict(req.headers)


def gremlin_traversal():
    """Return (g, connection) for the configured Gremlin endpoint."""
    from gremlin_python.driver.driver_remote_connection import DriverRemoteConnection
    from gremlin_python.process.anonymous_traversal import traversal

    url = neptune_ws_url()
    http_url = url.replace("wss://", "https://").replace("ws://", "http://")
    conn = DriverRemoteConnection(url, "g", headers=neptune_sigv4_headers("GET", http_url) or None)
    return traversal().with_remote(conn), conn
