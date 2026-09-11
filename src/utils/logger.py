import logging
import os

_fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

_logger = logging.getLogger("medfeat")
_logger.setLevel(logging.DEBUG)
_logger.propagate = False

_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.INFO)
_console_handler.setFormatter(_fmt)
_logger.addHandler(_console_handler)


def set_log_file(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_handler = logging.FileHandler(path)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(_fmt)
    _logger.addHandler(file_handler)


def log_info(message):
    _logger.info(message)


def log_debug(message):
    _logger.debug(message)