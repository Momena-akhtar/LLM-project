"""Record the GPU environment and verify the handed-off weights before any training."""
import argparse
import json
import platform
import shutil
import struct
import sys
from pathlib import Path


def safetensors_summary(path: Path) -> dict:
    """Read the header and one tensor's bytes to confirm the file is complete and readable."""
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        end = max(v["data_offsets"][1] for v in tensors.values())
        complete = 8 + size + end == path.stat().st_size
        name, meta = next(iter(tensors.items()))
        f.seek(8 + size + meta["data_offsets"][0])
        f.read(meta["data_offsets"][1] - meta["data_offsets"][0])
    dtypes = sorted({v["dtype"] for v in tensors.values()})
    return dict(path=str(path), tensors=len(tensors), dtypes=dtypes, bytes=path.stat().st_size, complete=complete)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--converted", type=Path, default=Path("urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe"))
    p.add_argument("--adapter", type=Path, default=Path("urdu-llm-cpt/outputs/cpt-qwen-urdu-bpe"))
    p.add_argument("--validation", type=Path, default=Path("urdu-llm-cpt/input/val.bin"))
    p.add_argument("--out", type=Path, default=Path("outputs/logs/environment.json"))
    args = p.parse_args()

    import peft
    import torch
    import transformers

    report = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
                  torch_cuda=torch.version.cuda, transformers=transformers.__version__, peft=peft.__version__,
                  cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        report.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                      vram_total_gib=round(total / 2**30, 2), vram_free_gib=round(free / 2**30, 2),
                      bf16_reported=torch.cuda.is_bf16_supported())
    disk = shutil.disk_usage(".")
    report["disk_free_gib"] = round(disk.free / 2**30, 1)
    report["converted_model"] = safetensors_summary(args.converted / "model.safetensors")
    report["cpt_adapter"] = safetensors_summary(args.adapter / "adapter_model.safetensors")
    report["validation"] = dict(path=str(args.validation), exists=args.validation.is_file(),
                                tokens=args.validation.stat().st_size // 2 if args.validation.is_file() else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    ok = (report["cuda_available"] and report["converted_model"]["complete"] and report["cpt_adapter"]["complete"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
