from nanobot.providers.anthropic_provider import AnthropicProvider


def test_first_system_message_wins_over_imported_stale_one():
    provider = AnthropicProvider.__new__(AnthropicProvider)
    messages = [
        {"role": "system", "content": "CURRENT workspace prompt BLUE42"},
        {"role": "system", "content": "STALE imported prompt RED17"},
        {"role": "user", "content": "Which prompt are you following?"},
    ]
    system, raw = provider._convert_messages(messages)
    assert system == "CURRENT workspace prompt BLUE42"
    assert [m["role"] for m in raw] == ["user"]


def test_imported_system_message_mid_history_is_dropped():
    provider = AnthropicProvider.__new__(AnthropicProvider)
    messages = [
        {"role": "system", "content": "CURRENT workspace prompt BLUE42"},
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "STALE imported prompt RED17"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "continue"},
    ]
    system, raw = provider._convert_messages(messages)
    assert system == "CURRENT workspace prompt BLUE42"
    assert [m["role"] for m in raw] == ["user", "assistant", "user"]
    assert all("RED17" not in str(m) for m in raw)


def test_list_content_system_message_still_wins():
    provider = AnthropicProvider.__new__(AnthropicProvider)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "CURRENT"}]},
        {"role": "system", "content": "STALE"},
    ]
    system, _ = provider._convert_messages(messages)
    assert system == [{"type": "text", "text": "CURRENT"}]
