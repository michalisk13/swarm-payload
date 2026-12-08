# The development and test image: Python 3.13 (the Pi's version), the pinned dev tools, and the
# dependencies of the swarm repo's conformance node (its source is mounted at run time, never copied).
FROM python:3.13-slim
RUN pip install --no-cache-dir pytest==9.2.0 ruff==0.17.6 mypy==2.4.1 types-PyYAML==6.0.12.20261206 \
        PyYAML==6.0.2 \
    && pip install --no-cache-dir "pymavlink>=2.4.50" "pyserial>=3.5" "jsonschema>=4.26" "Flask>=3.1" "cryptography>=42"
WORKDIR /w
