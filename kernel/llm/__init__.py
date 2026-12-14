"""LLM orchestration, DSML recovery, Prompt Cache builder, and structured output parser."""

from kernel.llm.client import LLMClient, extract_json_object, extract_usage_counts
from kernel.llm.dsml import contains_dsml, parse_dsml_tool_calls, strip_dsml_markup
from kernel.llm.output_parser import (
    StreamingActionSanitizer,
    extract_action_tag,
    infer_action_from_emotion,
    parse_structured_output,
)
from kernel.llm.prompt_builder import (
    DynamicContext,
    build_chat_messages,
    build_history_messages,
    build_static_system_prompt,
    compute_bucketed_history_limit,
    slice_bucketed_history,
)

__all__ = [
    "DynamicContext",
    "LLMClient",
    "StreamingActionSanitizer",
    "build_chat_messages",
    "build_history_messages",
    "build_static_system_prompt",
    "compute_bucketed_history_limit",
    "contains_dsml",
    "extract_action_tag",
    "extract_json_object",
    "extract_usage_counts",
    "infer_action_from_emotion",
    "parse_dsml_tool_calls",
    "parse_structured_output",
    "slice_bucketed_history",
    "strip_dsml_markup",
]
