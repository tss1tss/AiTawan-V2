# RGB to Grayscale (example AiTawan plugin)

Converts the color image arriving on the input (`msg.img`) to grayscale and outputs it.

## Install

Copy this whole folder into the plugin directory (default `C:\AiTawan-Plugins`):

```
C:\AiTawan-Plugins\rgb_to_grayscale\
├── plugin.json                  manifest (id must equal the folder name)
├── nodes.py                     entry module ("entry": "nodes")
├── icons\RgbToGrayscaleNode.svg icon (file name == node_type)
└── README.md
```

In AiTawan Platform click **⟳ Reload** in the Plugins tab (or restart). The node appears in the Node Library under **Plugins → Image Processing**.

Tip: new boxes are easier to start with the Node Builder (Plugins tab → **+ New box**).

## Use

`Trigger → Camera Input → RGB to Grayscale → Debug`, and wire Camera Input back into the Trigger input to stream.

| Setting | Values | Default |
|---|---|---|
| Conversion Method | BT.601 (luma), BT.709 (HDTV), Average | BT.601 |
| Input Channel Order | BGR (OpenCV / camera), RGB | BGR |
| Output 3 Channels | on / off | off (1-channel gray) |

The output payload gets `grayscale: {method, width, height, channels}`.

## Notes for plugin authors

- Import only from `AiTawan.sdk`.
- Read images with `images.read(msg.img)` and write results with `images.write(result, owner=self)`. With `owner=self`, one memory block per node is reused, so streaming uses no extra memory.
- Run CPU-heavy work with `await self.run_blocking(...)`.
- Raise `NodeUserError("readable reason")` to mark the node red with that message.
