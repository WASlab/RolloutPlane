"""Generate Python gRPC bindings reproducibly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proto_dir = root / "src" / "rolloutplane" / "contracts" / "proto"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"--proto_path={proto_dir}",
            f"--python_out={proto_dir}",
            f"--pyi_out={proto_dir}",
            f"--grpc_python_out={proto_dir}",
            str(proto_dir / "rolloutplane.proto"),
        ],
        check=True,
    )
    grpc_file = proto_dir / "rolloutplane_pb2_grpc.py"
    generated = grpc_file.read_text(encoding="utf-8")
    generated = generated.replace(
        "import rolloutplane_pb2 as rolloutplane__pb2",
        "from . import rolloutplane_pb2 as rolloutplane__pb2",
    )
    grpc_file.write_text(generated, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
