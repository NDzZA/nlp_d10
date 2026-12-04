"""Render one combined human-review form from a locked JSON packet."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

from nlp_final.config import resolve_path
from nlp_final.io import digest, read_json, write_json
from nlp_final.review import render_review_form


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    packet_path = resolve_path(args.packet)
    output_path = resolve_path(args.output)
    manifest_path = output_path.with_suffix(".manifest.json")
    if output_path.exists() or manifest_path.exists():
        parser.error("Refusing to overwrite human-review evidence")

    packet = read_json(packet_path)
    rendered = render_review_form(packet)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    write_json(
        manifest_path,
        {
            "version": "combined-human-review-v1",
            "created_at": datetime.now(UTC).isoformat(),
            "parent_packet": str(packet_path),
            "parent_packet_hash": digest(packet),
            "sample_n": len(packet["samples"]),
            "question_ids": [sample["question_id"] for sample in packet["samples"]],
            "review_form": {"path": str(output_path), "content_hash": digest(rendered)},
        },
    )
    print(f"Wrote {output_path} and {manifest_path}")


if __name__ == "__main__":
    main()
