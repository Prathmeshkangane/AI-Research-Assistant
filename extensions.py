
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address


# Protect POST, PUT, PATCH and DELETE requests
# against cross-site request forgery.
csrf = CSRFProtect()


# Rate limiting.
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[],
    storage_uri="memory://",
)
