"""Start the bundled Metal server with scratch owned by the CLI supervisor."""
import os
import runpy
import sys
from pathlib import Path

launcher, model, scratch, quant, yarn, port = sys.argv[1:]
root = Path(launcher).resolve().parents[1]
assets = root / "share" / "millie2"
model = Path(model)
tokenizer = runpy.run_path(launcher)["tokenizer_tables"](model, assets, "Darwin")
server = root / "bin" / "millie-serve"
weights = {"q3": "Millie-2-Q3.gguf", "ternary": "Millie-2-Ternary.gguf"}[quant]
args = [
    server, model / weights, assets, tokenizer, model / "chat_template.jinja",
    scratch, quant, yarn, port, "streamed",
]
os.execv(server, list(map(str, args)))
