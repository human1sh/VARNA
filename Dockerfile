FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY cpp ./cpp
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
COPY main.py Makefile Readme.md ./

RUN pip install --no-cache-dir -e ".[dev]" pybind11 && \
    cmake -B cpp/build -S cpp && \
    cmake --build cpp/build -j2 && \
    cp cpp/build/varna_kernel*.so cpp/

CMD ["pytest", "-v"]
