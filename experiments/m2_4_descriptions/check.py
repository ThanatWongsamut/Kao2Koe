"""Compare project fixture results only. Keep private development records local."""

import argparse
from collections import Counter
import json
from pathlib import Path

from kao2koe.descriptions import BANK, SCHEMA, prompts
from kao2koe.features import document
from kao2koe.preprocess import require


def check(reports):
    bank, digest = document(BANK)
    voices = {d["id"]: d["voice"] for d in bank["directions"]}
    results, winners = {}, Counter()
    for path in reports:
        data, _ = document(path)
        require(data["schema"] == SCHEMA and data["split"] == "fixture"
                and data["bank_sha256"] == digest, "expected project fixtures")
        for case in data["cases"]:
            key = case["character_id"] + "/" + case["condition"]
            require(key not in results, "duplicate fixture")
            choices = case["choices"]
            require(len(choices) == 3 and len({c["register"] for c in choices}) == 3,
                    "expected three registers")
            for choice in choices:
                require(choice["prompts"] == prompts(voices[choice["id"]], bank["lines"]),
                        "unexpected VoxCPM2 target text")
            winners[choices[0]["id"]] += 1
            results[key] = [c["id"] for c in choices]
    return {"bank_sha256": digest, "cases": len(results), "prompt_entries": len(results) * 9,
            "first_choices": dict(winners), "ranked_directions": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    print(json.dumps(check(parser.parse_args().reports), indent=2))
