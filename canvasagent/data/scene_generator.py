"""Deterministic synthetic scene and instruction generation."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from canvasagent.dsl.constants import (
    CONNECTION_COLORS,
    CONNECTION_STYLES,
    OBJECT_COLORS,
    SHAPES,
)
from canvasagent.dsl.tokenizer import tokenize_program
from canvasagent.schema import (
    CanvasSpec,
    Color,
    Connection,
    ConnectionStyle,
    GameObject,
    Program,
    Shape,
)

SPATIAL_RELATIONS = ("left_of", "right_of", "above", "below", "near")
OPENERS = (
    "Draw exactly {n} {object_word} on a nine by nine grid.",
    "Create a nine by nine scene with exactly {n} {object_word}.",
    "Place exactly {n} {object_word} on the nine by nine canvas.",
)
OBJECT_TEMPLATES = (
    "Object {index} is a {color} {shape} at x {x}, y {y}, size {size}.",
    "The {color} {shape} for object {index} is at x {x}, y {y}, size {size}.",
    "Object {index}: {color} {shape}, x {x}, y {y}, size {size}.",
)
CONNECTION_TEMPLATES = (
    "Connect object {source} to object {target} with a {color} {style}.",
    "Draw a {color} {style} from object {source} to object {target}.",
)


@dataclass(frozen=True)
class GenerationConfig:
    dataset_version: str
    schema_version: str
    generator_seed: int
    seed_policy: dict[str, int]
    splits: dict[str, dict[str, Any]]
    scene_distribution: dict[str, Any]
    compositional_holdout: dict[str, Any]
    record_contract: dict[str, Any]
    leakage_guards: list[str]


def load_generation_config(path: str | Path) -> GenerationConfig:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return GenerationConfig(
        dataset_version=value["dataset_version"],
        schema_version=value["schema_version"],
        generator_seed=value["generator_seed"],
        seed_policy=value["seed_policy"],
        splits=value["splits"],
        scene_distribution=value["scene_distribution"],
        compositional_holdout=value["compositional_holdout"],
        record_contract=value["record_contract"],
        leakage_guards=value["leakage_guards"],
    )


def _weighted_object_count(
    rng: random.Random,
    distribution: dict[str, float],
    minimum: int = 1,
) -> int:
    items = sorted(
        (
            (int(count), float(weight))
            for count, weight in distribution.items()
            if int(count) >= minimum
        ),
        key=lambda item: item[0],
    )
    total = sum(weight for _, weight in items)
    threshold = rng.random() * total
    cumulative = 0.0
    for count, weight in items:
        cumulative += weight
        if threshold <= cumulative:
            return count
    return items[-1][0]


def _sample_object_pairs(
    rng: random.Random,
    count: int,
    forbidden_pairs: set[tuple[str, str]],
    required_pair: tuple[str, str] | None,
) -> list[tuple[str, str]]:
    pairs = [
        (shape, color)
        for shape in SHAPES
        for color in OBJECT_COLORS
        if (shape, color) not in forbidden_pairs
    ]
    if required_pair is not None:
        if required_pair not in pairs:
            raise ValueError("required compositional pair is forbidden")
        remaining = [pair for pair in pairs if pair != required_pair]
        return [required_pair] + rng.sample(remaining, count - 1)
    return rng.sample(pairs, count)


def _sample_positions(rng: random.Random, count: int) -> list[tuple[int, int]]:
    cells = rng.sample([(x, y) for y in range(9) for x in range(9)], count)
    return cells


def _choose_relation(
    rng: random.Random,
    left: tuple[int, int],
    right: tuple[int, int],
) -> str:
    dx = right[0] - left[0]
    dy = right[1] - left[1]
    candidates = []
    if dx > 0:
        candidates.append("left_of")
    if dx < 0:
        candidates.append("right_of")
    if dy > 0:
        candidates.append("above")
    if dy < 0:
        candidates.append("below")
    if abs(dx) + abs(dy) <= 2:
        candidates.append("near")
    if not candidates:
        raise ValueError("scene pair has no valid relation")
    return rng.choice(candidates)


def _make_constraints(
    program: Program,
    rng: random.Random,
) -> list[dict[str, Any]]:
    constraints: list[dict[str, Any]] = [
        {
            "constraint_id": f"count_{len(program.objects)}",
            "kind": "object_count",
            "arguments": {"equals": len(program.objects)},
        }
    ]
    for obj in program.objects:
        index = obj.id.removeprefix("obj_")
        constraints.extend(
            [
                {
                    "constraint_id": f"shape_obj_{index}",
                    "kind": "shape",
                    "arguments": {
                        "object": obj.id,
                        "shape": obj.shape.value,
                    },
                },
                {
                    "constraint_id": f"color_obj_{index}",
                    "kind": "color",
                    "arguments": {
                        "object": obj.id,
                        "color": obj.color.value,
                    },
                },
                {
                    "constraint_id": f"size_obj_{index}",
                    "kind": "size",
                    "arguments": {"object": obj.id, "size": obj.size},
                },
                {
                    "constraint_id": f"position_obj_{index}",
                    "kind": "position",
                    "arguments": {
                        "object": obj.id,
                        "x": obj.x,
                        "y": obj.y,
                    },
                },
            ]
        )

    if len(program.objects) >= 2:
        pair = rng.sample(program.objects, 2)
        relation = _choose_relation(
            rng,
            (pair[0].x, pair[0].y),
            (pair[1].x, pair[1].y),
        )
        constraints.append(
            {
                "constraint_id": f"spatial_{pair[0].id}_{pair[1].id}_{relation}",
                "kind": "spatial_relation",
                "arguments": {
                    "subject": pair[0].id,
                    "object": pair[1].id,
                    "relation": relation,
                },
            }
        )

    for connection in program.connections:
        constraints.append(
            {
                "constraint_id": (
                    f"connection_{connection.source_id}_{connection.target_id}_"
                    f"{connection.color.value}_{connection.style.value}"
                ),
                "kind": "connection",
                "arguments": {
                    "source": connection.source_id,
                    "target": connection.target_id,
                    "color": connection.color.value,
                    "style": connection.style.value,
                },
            }
        )
    return constraints


def record_to_instruction(
    program: Program,
    constraints: list[dict[str, Any]],
    rng: random.Random,
) -> str:
    object_word = "object" if len(program.objects) == 1 else "objects"
    sentences = [
        rng.choice(OPENERS).format(
            n=len(program.objects),
            object_word=object_word,
        )
    ]
    for index, obj in enumerate(program.objects, start=1):
        sentences.append(
            rng.choice(OBJECT_TEMPLATES).format(
                index=index,
                color=obj.color.value,
                shape=obj.shape.value,
                x=obj.x,
                y=obj.y,
                size=obj.size,
            )
        )
    for relation in (
        item for item in constraints if item["kind"] == "spatial_relation"
    ):
        args = relation["arguments"]
        source_index = int(args["subject"].split("_")[-1]) + 1
        target_index = int(args["object"].split("_")[-1]) + 1
        sentences.append(
            f"Object {source_index} is {str(args['relation']).replace('_', ' ')} "
            f"object {target_index}."
        )
    for item in constraints:
        if item["kind"] != "connection":
            continue
        args = item["arguments"]
        source_index = int(args["source"].split("_")[-1]) + 1
        target_index = int(args["target"].split("_")[-1]) + 1
        sentences.append(
            rng.choice(CONNECTION_TEMPLATES).format(
                source=source_index,
                target=target_index,
                color=args["color"],
                style=args["style"],
            )
        )
    return " ".join(sentences)


def _program_fingerprint(program: Program) -> str:
    encoded = json.dumps(
        program.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _make_scene(
    rng: random.Random,
    *,
    minimum_objects: int,
    forbidden_pairs: set[tuple[str, str]],
    required_pair: tuple[str, str] | None,
    object_count_distribution: dict[str, float],
    sizes: list[int],
) -> tuple[Program, list[dict[str, Any]], str]:
    count = _weighted_object_count(
        rng,
        object_count_distribution,
        minimum=minimum_objects,
    )
    shape_colors = _sample_object_pairs(
        rng,
        count,
        forbidden_pairs,
        required_pair,
    )
    positions = _sample_positions(rng, count)
    objects = tuple(
        GameObject(
            id=f"obj_{index}",
            shape=Shape(shape),
            color=Color(color),
            x=position[0],
            y=position[1],
            size=rng.choice(sizes),
        )
        for index, ((shape, color), position) in enumerate(
            zip(shape_colors, positions, strict=True)
        )
    )

    possible_edges = [
        (left, right) for left in range(count) for right in range(left + 1, count)
    ]
    connection_count = 0
    if possible_edges:
        connection_count = rng.choices(
            [0, 1, min(2, len(possible_edges))],
            weights=[0.2, 0.6, 0.2],
            k=1,
        )[0]
    selected_edges = (
        rng.sample(possible_edges, connection_count) if connection_count else []
    )
    connections = tuple(
        Connection(
            id=f"rel_{index}",
            source_id=f"obj_{left}",
            target_id=f"obj_{right}",
            color=Color(rng.choice(CONNECTION_COLORS)),
            style=ConnectionStyle(rng.choice(CONNECTION_STYLES)),
        )
        for index, (left, right) in enumerate(selected_edges)
    )
    program = Program(
        canvas=CanvasSpec(),
        objects=objects,
        connections=connections,
    )
    constraints = _make_constraints(program, rng)
    instruction = record_to_instruction(program, constraints, rng)
    return program, constraints, instruction


def generate_split_records(
    config: GenerationConfig,
    split_name: str,
    *,
    seen_instructions: set[str],
    seen_programs: set[str],
) -> list[dict[str, Any]]:
    if split_name not in config.splits:
        raise KeyError(f"unknown split {split_name!r}")
    if split_name not in config.seed_policy:
        raise KeyError(f"split {split_name!r} has no seed")

    split = config.splits[split_name]
    rng = random.Random(config.seed_policy[split_name])
    count = int(split["count"])
    holdout = config.compositional_holdout
    heldout_pairs = {
        (str(shape), str(color)) for shape, color in holdout["unseen_shape_color_pairs"]
    }
    forbidden_pairs: set[tuple[str, str]] = set()
    minimum_objects = 1
    if split_name in {"train", "validation", "id_test"}:
        forbidden_pairs = heldout_pairs
    if split_name == "compositional":
        minimum_objects = int(holdout["minimum_object_count"])

    prefix = {
        "train": "train",
        "validation": "val",
        "id_test": "idtest",
        "compositional": "comp",
    }[split_name]
    records: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = count * 100
    while len(records) < count and attempts < max_attempts:
        attempts += 1
        required_pair: tuple[str, str] | None = None
        if split_name == "compositional" and holdout["require_unseen_shape_color_pair"]:
            sampled_pair = rng.choice(sorted(heldout_pairs))
            required_pair = (str(sampled_pair[0]), str(sampled_pair[1]))
        program, constraints, instruction = _make_scene(
            rng,
            minimum_objects=minimum_objects,
            forbidden_pairs=forbidden_pairs,
            required_pair=required_pair,
            object_count_distribution=config.scene_distribution["object_count"],
            sizes=[int(value) for value in config.scene_distribution["object_size"]],
        )
        normalized_instruction = " ".join(instruction.lower().split())
        program_hash = _program_fingerprint(program)
        if normalized_instruction in seen_instructions or program_hash in seen_programs:
            continue
        seen_instructions.add(normalized_instruction)
        seen_programs.add(program_hash)
        index = len(records)
        ood_tags: list[str] = []
        if split_name == "compositional":
            for obj in program.objects:
                pair = (obj.shape.value, obj.color.value)
                if pair in heldout_pairs:
                    ood_tags.append(f"unseen_shape_color:{pair[0]}_{pair[1]}")
        records.append(
            {
                "case_id": f"{prefix}_{index:06d}",
                "instruction": instruction,
                "constraints": constraints,
                "program": program.to_dict(),
                "tokens": list(tokenize_program(program)),
                "ood_tags": ood_tags,
            }
        )

    if len(records) != count:
        raise RuntimeError(
            f"could only generate {len(records)} of {count} {split_name} records"
        )
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    return target.as_posix()
