"""AWS Bedrock defaults for DEFAULT_CONFIG (moved out of config_defaults for size).

Pure-data leaf module — must not import from hermes_cli.config. Comments are the user-facing
docs of config.yaml.
"""

#: AWS Bedrock; only used when model.provider is "bedrock".
_BEDROCK_DEFAULTS = {
    "region": "",  # empty = AWS_REGION env var → us-east-1
    "discovery": {
        "enabled": True,           # auto-discover models via ListFoundationModels
        "provider_filter": [],     # restrict to these providers, e.g. ["anthropic", "amazon"]
        "refresh_interval": 3600,  # cache discovery results (seconds)
    },
    # Bedrock Guardrails: create one in the console, then set ID and version.
    # https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html
    "guardrail": {
        "guardrail_identifier": "",  # e.g. "abc123def456"
        "guardrail_version": "",     # e.g. "1" or "DRAFT"
        "stream_processing_mode": "async",  # "sync" | "async"
        "trace": "disabled",         # "enabled" | "disabled" | "enabled_full"
    },
}
