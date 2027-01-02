# Reproduce the local-dependency suite

From a fresh Git checkout with Docker installed, prepare the image once while connected. The image installs Python 3.12, Git and the PyTorch 2.7.1 CPU wheel. Then execute the tests with only the loopback network device. Git is used by the fresh-checkout archive test.

```sh
docker build -t axl-verify -f verification/Dockerfile .
docker run --rm --network none -v "${PWD}:/src:ro" axl-verify sh -ec 'cp -a /src /tmp/checkout && cd /tmp/checkout && git config --global --add safe.directory /tmp/checkout && python verification/offline.py'
```

Use a normal checkout with its own .git directory. On PowerShell the same commands work with Docker Desktop in Linux-container mode. The private copy lets tests create temporary files and protects the checkout. Python socket attempts are denied and logged with the active test and traceback. The network namespace also isolates native subprocesses and interpreters run with site initialization disabled. Native connection attempts are isolated but are outside the Python audit log. The final JSON includes test counts, skips, failures, errors and recorded attempts. Optional vendor-reference tests use the separately declared qwen-text and qwen-reference extras and their local assets. Install these only for a separate optional verification run.

For the synthetic full-vocabulary native CPU training memory comparison (not CUDA or pretrained-model qualification), see [Native CPU Memory Qualification](../design/Native_CPU_Memory_Qualification.md).
For frozen BF16 packed storage and bounded FP32 projection on a synthetic CPU matrix (not a runtime mode), see [Frozen Storage Qualification](../design/Frozen_Storage_Qualification.md).
For the separate tied embedding and vocabulary-head CPU storage/tiling proof, see [Tied Storage Qualification](../design/Tied_Storage_Qualification.md).

For the complete reduced-width Qwen graph mixed frozen-storage policy (verification only), see [Mixed Storage Qualification](../design/Mixed_Storage_Qualification.md).

The optional [selected-adapter PEFT runtime qualification](../design/Selected_Adapter_PEFT_Qualification.md) uses the pinned `qwen-peft-reference` extra, a tiny mixed-storage base and the public selected-factor export, and an explicit test-only PEFT folder. It requires no external model download.

The [native Qwen3.5 GGUF vocabulary qualification](../design/Native_GGUF_Vocabulary_Qualification.md) uses an externally built pinned CPU llama.cpp converter/library with exact publisher metadata only. It records native token IDs, capacity, template bytes, NFC tokenization and native EOG differences; it is not model inference or a public GGUF export.

The same gate accepts `--nfc-experiment` for the explicit caller NFC
and separate stop-decision comparison. This is a verification-only
experiment; six literal FIM/control-marker cases still differ, and
there is no qualified production normalization or native generation mode.
