import functools
import logging
from typing import Callable, Optional

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
    before_sleep_log,
)

logger = logging.getLogger(__name__)

def api_retry(
    max_attempts: int = 5,
    should_retry: Optional[Callable[[BaseException], bool]] = None,
):
    """
    tenacity based API retry decorator.

    - in situtation of an error, it waits using exponential backoff (4s, 8s, 16s… up to 60s).
    - logs a WARNING-level message before each retry attempt.
    - when the maximum number of attempts is exceeded, it logs an ERROR and throws the original exception.
    - should_retry (optional): predicate deciding whether an exception is retried.
      If it returns False, the exception is raised immediately without retrying.
      Default: every exception is retried (previous behavior).
    """
    predicate = should_retry or (lambda exc: True)

    def decorator(func):
        retrying_func = retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=2, min=4, max=60),
            retry=retry_if_exception(predicate),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,  # raise the original exception, not tenacity.RetryError
        )(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return retrying_func(*args, **kwargs)
            except Exception as exc:
                logger.error(
                    f"The API call '{func.__name__}' failed (max {max_attempts} attempts). "
                    f"Last exception: {exc}"
                )
                raise
        return wrapper
    return decorator