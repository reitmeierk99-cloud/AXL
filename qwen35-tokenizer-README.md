# Qwen3.5-4B tokenizer fixture

This fixture checks the pinned tokenizer. The [language reference](AXL_REFERENCE.md) gives the separate evidence for model execution and training.

`tokenizer.json`, `tokenizer_config.json` and `LICENSE` come from the Qwen3.5-4B repository at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. [Pinned upstream files](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

The reference vectors were encoded with Hugging Face Tokenizers 0.22.2 from that JSON and decoded with special tokens retained. Each row records the original text, special-token mode, IDs, and decoded bytes. The independent live-oracle test recomputes every value. AXL supplies the BPE implementation in both modes. Normalization and Unicode segmentation precede ordinary BPE. No BOS is inserted. The fixture exercises tokenization of chat boundaries already present in the input.
