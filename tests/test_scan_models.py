import struct

from chatbot.tools.scan_models import main, scan


def _gguf(path, name, arch, ftype):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = [(s("general.architecture"), 8, s(arch)), (s("general.name"), 8, s(name)),
          (s("general.file_type"), 4, struct.pack("<I", ftype)),
          (s(f"{arch}.context_length"), 4, struct.pack("<I", 8192))]
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, t, v in kv:
        data += k + struct.pack("<I", t) + v
    path.write_bytes(data + b"\0" * 1024)


def test_scan_classifies_models(tmp_path, capsys):
    _gguf(tmp_path / "Qwen-7B-Instruct-Q4_K_M.gguf", "Qwen 7B Instruct", "qwen2", 15)
    _gguf(tmp_path / "Big-70B-Instruct-Q4_K_M.gguf", "Big 70B Instruct", "llama", 15)
    _gguf(tmp_path / "nomic-embed-text-v1.5.f16.gguf", "nomic-embed-text-v1.5", "nomic-bert", 1)
    roles = {m.name: (m.role, m.quantization, m.params_b, m.context_length) for m in scan(tmp_path)}
    assert roles["Qwen 7B Instruct"] == ("small tier", "Q4_K_M", 7.0, 8192)
    assert roles["Big 70B Instruct"][0] == "large tier"
    assert roles["nomic-embed-text-v1.5"][0] == "embedder"
    assert main([str(tmp_path)]) == 0
    assert "local-small" in capsys.readouterr().out
