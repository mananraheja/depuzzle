import pytest

from depuzzle.backends.ollama import OllamaBackend


def test_parse_ollama_ps():

    output = """
NAME            ID              SIZE     PROCESSOR          CONTEXT     UNTIL
llama3.2:3b     a80c4f17acd5    23 GB    72%/28% CPU/GPU    131072      2 minutes from \
    now
"""

    backend = OllamaBackend("llama3.2:3b")

    info = backend._parse_ollama_ps(output)

    assert info.backend == "ollama"
    assert info.processor == "72%/28% CPU/GPU"
    assert info.context_length == 131072


def test_parse_ollama_ps_selects_matching_model():
    output = """
NAME            ID              SIZE     PROCESSOR          CONTEXT   UNTIL
qwen2.5:7b      111111111111    4.7 GB   100% GPU           32768     4 minutes from now
llama3.2:3b     a80c4f17acd5    2.0 GB   72%/28% CPU/GPU    131072    2 minutes from now
"""

    backend = OllamaBackend("llama3.2:3b")

    info = backend._parse_ollama_ps(output)

    assert info.backend == "ollama"
    assert info.processor == "72%/28% CPU/GPU"
    assert info.context_length == 131072


def test_parse_ollama_ps_raises_when_model_not_listed():
    output = """
NAME            ID              SIZE     PROCESSOR          CONTEXT   UNTIL
qwen2.5:7b      111111111111    4.7 GB   100% GPU           32768     4 minutes from now
"""

    backend = OllamaBackend("llama3.2:3b")

    with pytest.raises(RuntimeError, match="llama3.2:3b"):
        backend._parse_ollama_ps(output)


def test_parse_ollama_ps_matches_untagged_model_to_latest():
    output = """
NAME            ID              SIZE     PROCESSOR          CONTEXT   UNTIL
qwen2.5:7b      111111111111    4.7 GB   100% GPU           32768     4 minutes from now
llama3:latest   a80c4f17acd5    4.7 GB   72%/28% CPU/GPU    131072    2 minutes from now
"""

    backend = OllamaBackend("llama3")

    info = backend._parse_ollama_ps(output)

    assert info.backend == "ollama"
    assert info.processor == "72%/28% CPU/GPU"
    assert info.context_length == 131072


def test_parse_ollama_ps_matches_untagged_registry_model_to_latest():
    output = """
NAME                           ID           SIZE   PROCESSOR       CONTEXT UNTIL
localhost:5000/team/m:latest   a80c4f17acd5 4.7 GB 72%/28% CPU/GPU 131072  2m
"""

    backend = OllamaBackend("localhost:5000/team/m")

    info = backend._parse_ollama_ps(output)

    assert info.backend == "ollama"
    assert info.processor == "72%/28% CPU/GPU"
    assert info.context_length == 131072
