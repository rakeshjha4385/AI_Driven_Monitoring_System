import logging
import logging.config
import os
import yaml


_LOGGING_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "../../configs/logging.yaml"
)
_LOG_DIR = "logs"
_configured = False


def _configure_logging():
    """
    Load logging.yaml once and apply it globally.
    Creates the log directory if it does not exist.
    """
    global _configured
    if _configured:
        return

    os.makedirs(_LOG_DIR, exist_ok=True)

    config_path = os.path.normpath(_LOGGING_CONFIG_PATH)
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)
    else:
        # Fallback: basic config if yaml is missing
        logging.basicConfig(level=logging.INFO)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger for *name* that writes to both the console and
    logs/pipeline.log (rotating, max 5 MB, 5 backups).
    """
    _configure_logging()
    return logging.getLogger(name)