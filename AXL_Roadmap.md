# AXL roadmap

The [language reference](AXL_REFERENCE.md) tracks what an author can use in implementation 0.39.0. This page identifies open engineering work and the evidence that would close it.

| Open work | Starting point | Evidence needed |
|---|---|---|
| Expand portable training coverage | Both CPU backends now complete the numeric SGD starter and jobs AdamW example with matched updates, mid-epoch restart and held-out predictions. | Add a portable classifier operator family with an independent update and restart comparison. |
| Scale the text window store | The CPU text trainer supports disk-backed windows with a fixed page cache, deterministic shuffling and mid-epoch restart. | Reuse indexes between processes, measure disk and startup costs at corpus scale, and extend the supported evaluation reductions. |
| Run training on an accelerator | Target planning and update inspection exist on CPU. | Run a representative recipe on an actual device, verify selected and frozen weights, compare gradients with a CPU reference, record peak device memory, and resume from a checkpoint. |
| Establish pretrained Qwen3.5-4B parity and adaptation | The text graph compiles at official dimensions and reduced-width CPU fixtures have reference comparisons. | Load the pinned full-size weights, compare fixed-prompt logits, then measure a real adapter update, held-out improvement, retention, and reload. |

These are acceptance criteria for future work. The [original design](design/AXL_Language_Specification_v0.2.md) covers a broader language vision. [Historical roadmap decisions](ROADMAP_HISTORY.md) and [release measurements](TEST_RESULTS.json) preserve how the project reached this baseline.
