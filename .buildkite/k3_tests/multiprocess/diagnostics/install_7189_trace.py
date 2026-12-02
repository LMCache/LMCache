# SPDX-License-Identifier: Apache-2.0
from importlib.util import find_spec
from pathlib import Path
import ast
import shutil

root = Path(find_spec("vllm").origin).parent
shutil.copyfile(Path(__file__).with_name("rr7189_trace.py"), root / "v1" / "rr7189_trace.py")
files = [
    ("v1/core/sched/scheduler.py", "Scheduler", "schedule_trace"),
    ("v1/worker/cpu/standalone_model_runner.py", "StandaloneCPUModelRunner", "worker_trace"),
    ("v1/worker/cpu/model_runner.py", "CPUModelRunner", "worker_trace"),
    ("v1/attention/backends/cpu_attn.py", "CPUAttentionBackendImpl", "attention_trace"),
]
for name, cls, hook in files:
    path = root / name
    code = path.read_text()
    assert any(isinstance(node, ast.ClassDef) and node.name == cls for node in ast.parse(code).body), name
    code += f'\nimport os as _rr7189_os\nif _rr7189_os.getenv("RR_7189_DIR"):\n    from vllm.v1.rr7189_trace import {hook}\n    {hook}({cls})\n'
    compile(code, name, "exec")
    path.write_text(code)
