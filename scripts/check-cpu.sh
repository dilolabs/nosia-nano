#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset NANO_API_KEY_FILE NANO_CLIENT_KEYS_FILE NANO_BASE_URL
for client in agents compatibility performance prefix_bench cache_diag sparkmodelbench agent_tasks endurance context; do
    python3 "tests/$client.py" --self-test
done
python3 tools/bench_sweep.py --self-test
python3 tools/bench_streams.py --self-test
python3 tools/spark_pdl.py --self-test
python3 tools/spark_decode.py --self-test
python3 tools/plot_bench.py --self-test
python3 tools/plot_decode.py --self-test
python3 tools/bench_cpu.py --self-test
python3 tools/bench_load.py --self-test
python3 tools/plot_cpu.py --self-test
python3 -B -m unittest tests.test_fidelity_compare
shellcheck scripts/*.sh scripts/nosia-nano install.sh check.sh tests/*.sh tools/check-spark.sh
bash tests/install.sh
