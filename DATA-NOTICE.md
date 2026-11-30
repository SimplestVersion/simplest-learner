# Dataset attribution

The [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original `.npy` files are not distributed here. The experiment code downloads the bitmaps and verifies their SHA-256 checksums.

`results/e2_paint_canvases.npz` and `results/e2_paint.json` include a cat doodle from that dataset and experiment outputs based on it. The cat was selected from the training split, resized by pixel averaging for smaller canvases, and used as the painting target. The included doodle and its adaptations remain under CC BY 4.0, not the code license.

The MIT license applies to the companion software, not to third-party data or episode media.
