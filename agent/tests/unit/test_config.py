import json

import pytest

from assistant_agent.config import Config


def test_init_01():
    """辞書・JSON から Config を構築できること.

    観点1: model_validate に辞書を渡して構築でき、mode、agents の値が保持されること
    観点2: model_validate_json に JSON を渡しても同じ内容で構築できること
    """
    # 試験準備
    data = {"mode": "MULTI", "agents": {"holo": {"key": "val"}, "rune": {}}}

    # 試験実施
    from_dict = Config.model_validate(data)
    from_json = Config.model_validate_json(json.dumps(data))

    # 結果検証
    # 観点1: model_validate に辞書を渡して構築でき、mode、agents の値が保持されること
    assert from_dict.mode == "MULTI"
    assert from_dict.agents == {"holo": {"key": "val"}, "rune": {}}
    # 観点2: model_validate_json に JSON を渡しても同じ内容で構築できること
    assert from_json == from_dict


def test_init_02():
    """不正な内容の Config が ValueError となること.

    観点1: mode が SAMPLE、MULTI 以外（小文字を含む）、未知のキー、agents が空、
        記号を含む agent_id、大文字を含む agent_id のいずれも ValueError になること
    """
    # 試験準備
    invalid_data = [
        {"mode": "OTHER", "agents": {"sample": {}}},
        {"mode": "sample", "agents": {"sample": {}}},
        {"mode": "SAMPLE", "agents": {"sample": {}}, "unknown": 1},
        {"mode": "SAMPLE", "agents": {}},
        {"mode": "SAMPLE", "agents": {"sample-1": {}}},
        {"mode": "SAMPLE", "agents": {"sample_1": {}}},
        {"mode": "SAMPLE", "agents": {"Sample": {}}},
    ]

    # 試験実施、結果検証
    # 観点1
    for data in invalid_data:
        with pytest.raises(ValueError):
            Config.model_validate(data)
