"""Exercise both evaluation clients against a Rust Tekken fixture on loopback.

Only src/sdk_tests.rs starts this test. Replies are fixtures, never benchmark data.
"""

import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import agent_tasks as tasks
import endurance


def main(port, key):
    test = unittest.TestCase()
    test.assertRegex(key, r"^[0-9a-f]{64}$")
    with TemporaryDirectory() as work:
        path = Path(work) / "key"
        path.write_text(key)
        os.environ["NANO_API_KEY_FILE"] = str(path)
        os.environ["NANO_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
        send = tasks.live_sender()
        case = {
            "order_id": "O-2923456789",
            "sku": "S-12345678",
            "quantity": 3,
            "tracking": "TR-123456789abc",
            "receipt": "Q-987654321def",
            "unit_cents": 23,
        }
        total = 0
        for api in tasks.ROUTES:
            for task in tasks.EXTENDED_TASKS:
                row = tasks.evaluate(api, task, case, send)
                test.assertTrue(row["success"], (api, task, row["failure"]))
                turns = row["requests"]
                total += len(turns)
                test.assertTrue(all(0 < t["ttft_ms"] <= t["latency_ms"] for t in turns))
                if task == "recovery":
                    test.assertNotIn("result", turns[0])
                    test.assertEqual(turns[0]["usage"]["output_tokens"], 8)
                    test.assertEqual(turns[1]["result"]["sku"], case["sku"])
        test.assertEqual(total, 26)
        client = endurance.Server(71, smoke=True)
        with patch.object(
            endurance, "nvidia_smi", side_effect=["71, 320\n72, 400", "45"]
        ):
            probe = client.probe()
        test.assertEqual((probe["pid"], probe["mib"], probe["watts"]), (71, 320, None))
        test.assertEqual(probe["stats"]["running"], 0)
        test.assertEqual(probe["stats"]["waiting"], 0)
        for agent, index in (
            ("schema", 0),
            ("tool", 0),
            ("code", 0),
            ("prose", 0),
            ("prose", 1),
            ("prose", 2),
            ("prose", 3),
        ):
            body = endurance.payload(agent, index, "0" * 32)
            row = client.request(
                agent, endurance.canonical(body).encode(), time.monotonic_ns()
            )
            mode = endurance.workload(agent, index)
            endurance.check_request(
                dict(row, index=index, agent=agent, mode=mode), index, None
            )
            if index:
                test.assertEqual(row["prompt_tokens"], 45090)
                test.assertEqual(row["cached_tokens"], (0, 0, 45090, 18432)[index])
        print(
            "Fixture only: 10 tool tasks, 26 HTTP turns, 7 endurance requests and 1 metrics probe"
        )


if __name__ == "__main__":
    main(int(sys.argv[1]), os.environ.pop("NANO_SOCKET_FIXTURE"))
