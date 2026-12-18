"""Read-only scanner for a folder of local models (e.g. D:\\backup\\models).

Lists every model it finds (GGUF files and Hugging Face style folders), reads their metadata,
estimates the memory each needs and suggests a role in the cascade: embedder, small tier or
large tier. It never modifies, moves or uploads anything.

    python -m chatbot.tools.scan_models "D:\\backup\\models"
    python -m chatbot.tools.scan_models "D:\\backup\\models" --json > models.json
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

WEIGHT_EXT = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".ggml"}
EMBED_HINTS = re.compile(r"embed|bge|e5[-_]|gte|minilm|mpnet|nomic|instructor|sentence|arctic-embed", re.I)
EMBED_ARCH = {"bert", "nomic-bert", "xlm-roberta", "roberta", "jina-bert-v2", "mpnet", "t5encoder"}

GGUF_FTYPE = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
              10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
              16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 23: "IQ3_XXS",
              24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 28: "IQ2_S", 29: "IQ4_XS", 30: "IQ1_M",
              32: "BF16"}
BITS = {"F32": 32, "F16": 16, "BF16": 16, "Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5,
        "Q5_0": 5.5, "Q5_1": 6, "Q4_K_M": 4.8, "Q4_K_S": 4.6, "Q4_0": 4.5, "Q4_1": 5,
        "Q3_K_L": 4.3, "Q3_K_M": 3.9, "Q3_K_S": 3.5, "Q2_K": 3.4, "IQ4_XS": 4.3, "IQ4_NL": 4.5}


@dataclass
class ModelInfo:
    path: str
    format: str
    size_gb: float
    name: str = ""
    architecture: str = ""
    params_b: float | None = None
    quantization: str = ""
    context_length: int | None = None
    est_memory_gb: float = 0.0
    role: str = ""
    notes: list[str] = field(default_factory=list)


# ---------------- GGUF ----------------
def _read_gguf_meta(path: Path, max_keys: int = 400) -> dict:
    """Parse GGUF key/value metadata, stopping before the (large) tokenizer arrays."""
    meta: dict = {}
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        _tensors, kv_count = struct.unpack("<QQ", f.read(16))
        scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                  10: "<Q", 11: "<q", 12: "<d"}

        def rstr() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > 1 << 24:
                raise ValueError("corrupt string length")
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int):
            if t in scalar:
                fmt = scalar[t]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if t == 8:
                return rstr()
            if t == 9:
                at, n = struct.unpack("<IQ", f.read(12))
                if at in scalar and n > 64:  # skip long numeric arrays
                    f.seek(n * struct.calcsize(scalar[at]), 1)
                    return f"<array of {n}>"
                vals = [rval(at) for _ in range(n)]
                return vals if n <= 64 else f"<array of {n}>"
            raise ValueError(f"unknown GGUF type {t}")

        for _ in range(min(kv_count, max_keys)):
            key = rstr()
            (t,) = struct.unpack("<I", f.read(4))
            if key.startswith("tokenizer.") and t == 9:
                break  # vocab arrays come last and are huge; nothing we need after them
            meta[key] = rval(t)
    return meta


def _params_from_name(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[xX]?\s*(\d+(?:\.\d+)?)?\s*([bBmM])(?![a-zA-Z])", text)
    if not m:
        return None
    if m.group(2):  # MoE like 8x7B
        val = float(m.group(1)) * float(m.group(2))
    else:
        val = float(m.group(1))
    return val / 1000 if m.group(3).lower() == "m" else val


def inspect_gguf(path: Path, size_gb: float) -> ModelInfo:
    info = ModelInfo(str(path), "gguf", size_gb)
    try:
        meta = _read_gguf_meta(path)
    except (ValueError, struct.error, OSError) as exc:
        info.notes.append(f"could not read metadata: {exc}")
        meta = {}
    arch = str(meta.get("general.architecture", ""))
    info.architecture = arch
    info.name = str(meta.get("general.name") or path.stem)
    ft = meta.get("general.file_type")
    info.quantization = GGUF_FTYPE.get(ft, str(ft) if ft is not None else "")
    if not info.quantization:
        m = re.search(r"(IQ\d_\w+|Q\d_K(?:_[SML])?|Q\d_\d|F16|BF16|F32)", path.name, re.I)
        info.quantization = m.group(1).upper() if m else ""
    ctx = meta.get(f"{arch}.context_length")
    info.context_length = int(ctx) if isinstance(ctx, int) else None
    label = meta.get("general.size_label") or ""
    info.params_b = (_params_from_name(str(label)) or _params_from_name(info.name)
                     or _params_from_name(path.name))
    if info.params_b is None and info.quantization in BITS:
        info.params_b = round(size_gb * 8 / BITS[info.quantization], 1)
        info.notes.append("parameter count estimated from file size")
    if meta.get("general.type") == "mmproj" or "mmproj" in path.name.lower():
        info.notes.append("vision projector (mmproj): companion file for a multimodal model, not usable alone")
    return info


# ---------------- Hugging Face folders ----------------
def inspect_hf_dir(folder: Path, files: list[Path]) -> ModelInfo:
    size_gb = round(sum(p.stat().st_size for p in files) / 1e9, 2)
    info = ModelInfo(str(folder), "hf-" + files[0].suffix.lstrip("."), size_gb, name=folder.name)
    cfg_path = folder / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            info.architecture = cfg.get("model_type", "") or ",".join(cfg.get("architectures", []))
            info.context_length = cfg.get("max_position_embeddings")
            info.quantization = (cfg.get("quantization_config") or {}).get("quant_method", "") \
                or str(cfg.get("torch_dtype", ""))
        except (ValueError, OSError) as exc:
            info.notes.append(f"config.json unreadable: {exc}")
    else:
        info.notes.append("no config.json next to the weights")
    info.params_b = _params_from_name(folder.name)
    if info.params_b is None:
        bytes_per = 2 if info.quantization in ("float16", "bfloat16", "") else 4 if info.quantization == "float32" else 0.6
        info.params_b = round(size_gb / bytes_per, 1)
        info.notes.append("parameter count estimated from file size")
    if (folder / "modules.json").exists() or (folder / "sentence_bert_config.json").exists():
        info.notes.append("sentence-transformers model")
    return info


# ---------------- classification ----------------
def classify(info: ModelInfo) -> None:
    text = f"{info.name} {info.path} {info.architecture}"
    info.est_memory_gb = round(info.size_gb * 1.15 + 0.5, 1)  # weights + KV cache/runtime overhead
    if any("mmproj" in n for n in info.notes):
        info.role = "skip"
    elif info.architecture.split(",")[0] in EMBED_ARCH or EMBED_HINTS.search(text) \
            or any("sentence-transformers" in n for n in info.notes):
        info.role = "embedder"
    elif info.params_b is not None and info.params_b <= 9:
        info.role = "small tier"
    elif info.params_b is not None:
        info.role = "large tier"
    else:
        info.role = "unknown"
    if re.search(r"\bbase\b|-base\b|_base\b", text, re.I) and not re.search(r"instruct|chat|-it\b", text, re.I):
        info.notes.append("looks like a base (non-instruct) model: prefer an instruct/chat variant for answering")
    if re.search(r"coder|code", text, re.I):
        info.notes.append("code-specialised model: usually weaker for customer-support answers")


def scan(root: Path) -> list[ModelInfo]:
    found: list[ModelInfo] = []
    hf_dirs: dict[Path, list[Path]] = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in WEIGHT_EXT:
            continue
        if p.suffix.lower() == ".gguf":
            found.append(inspect_gguf(p, round(p.stat().st_size / 1e9, 2)))
        else:
            hf_dirs.setdefault(p.parent, []).append(p)
    for folder, files in hf_dirs.items():
        found.append(inspect_hf_dir(folder, files))
    for m in found:
        classify(m)
    return sorted(found, key=lambda m: (m.role, m.params_b or 0))


def config_snippet(models: list[ModelInfo]) -> str:
    small = [m for m in models if m.role == "small tier"]
    large = [m for m in models if m.role == "large tier"]
    emb = [m for m in models if m.role == "embedder"]
    lines = ["# Suggested config/models.yaml entries. Check that NEEDS GB fits your GPU/RAM first.",
             "providers:"]
    picks = []
    if small:
        picks.append(("gguf-small", max(small, key=lambda m: m.params_b or 0), 400))
    if large:
        picks.append(("gguf-large", min(large, key=lambda m: m.est_memory_gb), 600))
    for label, m, max_tokens in picks:
        if m.format == "gguf":
            lines += [f"  {label}:", "    type: gguf", f"    model_path: \"{Path(m.path).as_posix()}\"",
                      f"    n_ctx: {min(m.context_length or 8192, 8192)}", "    n_gpu_layers: -1",
                      f"    max_tokens: {max_tokens}"]
        else:
            lines += [f"  # {label}: {m.path} is not GGUF; serve it with vLLM and use openai_compatible"]
    if picks:
        names = [p[0] for p in picks]
        lines += ["tiers:", f"  small: [{names[0]}, extractive]",
                  f"  large: [{', '.join(reversed(names))}, extractive]"]
    if emb and emb[0].format == "gguf":
        lines += ["embedder:   # after switching, re-tune the thresholds (start: cache_direct 0.92, cache_near 0.85)",
                  "  type: gguf", f"  model_path: \"{Path(emb[0].path).as_posix()}\""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args(argv)
    if not args.folder.is_dir():
        print(f"not a folder: {args.folder}", file=sys.stderr)
        return 2
    models = scan(args.folder)
    if args.json:
        print(json.dumps([asdict(m) for m in models], indent=2))
        return 0
    if not models:
        print("No model weight files found.")
        return 0
    print(f"{'ROLE':<11} {'PARAMS':>7} {'QUANT':<8} {'SIZE GB':>8} {'NEEDS GB':>9} {'CTX':>7}  NAME / PATH")
    for m in models:
        params = f"{m.params_b:g}B" if m.params_b else "?"
        print(f"{m.role:<11} {params:>7} {m.quantization[:8]:<8} {m.size_gb:>8.2f} {m.est_memory_gb:>9.1f} "
              f"{m.context_length or '':>7}  {m.name}\n{'':>57}{m.path}")
        for n in m.notes:
            print(f"{'':>57}- {n}")
    print("\nNEEDS GB ~ VRAM (GPU) or RAM (CPU) to load the model with a modest context window.\n")
    print(config_snippet(models))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
