"""Ergo JSON tool calls between control tokens."""

from .json_tools import parse_tool_call

__all__ = ["parse_tool_call"]

tool_call_start = "<ctrl3>"
tool_call_end = "<ctrl4>"
