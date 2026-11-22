"""Measure the peak resident memory of one real text update in fresh processes."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def measure(documents,mode):
    from axl.cli import command,options
    from axl.framework import peak_rss
    from axl.starter import init
    with TemporaryDirectory() as folder:
        root = Path(folder)
        init(root,"text")
        with (root/"train.jsonl").open("w",encoding="utf-8") as stream:
            for i in range(documents):
                stream.write(json.dumps(dict(message=f"document {i:08d}"))+"\n")
        args = ["build",str(root/"model.axl"),"--max-steps","1","--model-out",str(root/"out.axlw")]
        if mode=="stream":
            args.append("--stream-text")
        result = command(options(args))
        return dict(mode=mode,documents=documents,windows=result["training_rows"],input_bytes=(root/"train.jsonl").stat().st_size,
                    steps=result["step"],peak_process_bytes=peak_rss(),environment=result["environment"])


if __name__=="__main__":
    if len(sys.argv)==3:
        print(json.dumps(measure(int(sys.argv[1]),sys.argv[2])))
    else:
        results = [json.loads(subprocess.check_output([sys.executable,__file__,str(n),mode]))
                   for n,mode in ((1000,"dense"),(1000,"stream"),(50000,"stream"))]
        print(json.dumps(results,indent=2))
