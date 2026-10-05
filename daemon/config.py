from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DSCP_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Identity
    node_id: str = ""

    # Network
    port: int = 31337
    api_port: int = 8000
    dashboard_port: int = 3000
    bootstrap_peers: list[str] = []
    # Shared ID prefixes DHT keys — separate network_ids don't cross-discover
    network_id: str = "dscp-mainnet"
    # node_id allowlist for pipeline participation (empty = open, allow all)
    trusted_peers: list[str] = []
    # URL that remote peers use to reach this node's API. Advertised to the DHT.
    # Empty = auto-detect from hostname. Never advertise 0.0.0.0: it is not routable
    # from another host and would make peers call back into themselves.
    advertise_url: str = ""
    # Persist the libp2p private key here so this node keeps a stable DHT PeerID
    # across restarts. Required to pin a /p2p/<PeerID> bootstrap multiaddr.
    dht_identity_path: Path | None = None

    # Model settings
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    model_cache_dir: Path = Path("~/.cache/dscp/models").expanduser()
    max_vram_gb: float = 5.5
    quantization: Literal["4bit", "8bit", "none"] = "4bit"

    # Storage
    db_path: Path = Path("./dscp_ledger.db")
    # Where the *training* surface keeps jobs, curves, credits and adapters.
    # Separate from `db_path`, which is the inference-era ledger and meters
    # GPU-seconds - precisely what D14 rejects for training.
    orchestrator_db: Path = Path("./data/orchestrator.db")

    # Incentives
    price_per_gpu_second: float = 0.001  # DSCP credits earned per GPU-second served

    # Rate limiting / timeouts
    max_requests_per_minute: int = 60  # per caller_node_id; 0 = unlimited
    max_concurrent_tasks: int = 4  # cap in-flight inference/shard tasks; 0 = unlimited
    inference_timeout_s: float = 120.0  # server-side wall-clock limit per request
    # Peer readiness: hold inference requests until at least N peers join (0 = no wait)
    min_peers: int = 0

    # API security
    # Comma-separated origins for CORS; "*" allows all (open for LAN use)
    cors_origins: list[str] = ["*"]

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # "text" for a person watching a terminal, "json" for anything that ships
    # logs. The file, when set, is always JSON lines whichever this is: it
    # exists to be queried later, not read.
    log_format: Literal["text", "json"] = "text"

    # Security. Both empty means every endpoint is open to anyone who can reach
    # it, which is a legitimate way to run this on one laptop and is reported by
    # `/health` rather than assumed. See `daemon/api/auth.py`.
    #
    # The enrolment secret is the one thing a person types when installing a
    # worker; it buys the right to register and be given a token, and nothing
    # else accepts it. The operator token is for the dashboard and the CLI.
    enrolment_secret: str = ""
    operator_token: str = ""
    # Requests one enrolled machine may make of the API in a minute; 0 is no
    # limit. Far above what a machine at work asks, so it stops only a loop.
    machine_rpm: int = 6000
    log_file: Path | None = None

    @field_validator("node_id", mode="before")
    @classmethod
    def generate_node_id(cls, v: str) -> str:
        return v or str(uuid4())

    @field_validator("bootstrap_peers", "trusted_peers", "cors_origins", mode="before")
    @classmethod
    def parse_peers(cls, v: object) -> list[str]:
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else []

    @field_validator("model_cache_dir", mode="before")
    @classmethod
    def expand_cache_dir(cls, v: object) -> Path:
        return Path(str(v)).expanduser()

    def ensure_dirs(self) -> None:
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        (self.model_cache_dir / "checkpoints").mkdir(exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.orchestrator_db.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
