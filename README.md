# multilabeller

Contour annotation tool for images (circles, ellipses, polygons/freehand) with
detector plugins for pre-detection followed by manual fine-tuning. Annotations
are stored in HDF5 (`/<image>/img`, `/<image>/contours/cnt_XXXXXX`).

## Install and run

```bash
pip install -e .            # add ".[sam]" for Segment Anything
multilabeller               # or: python -m multilabeller [folder | file.h5] [--config my.yml]
```

* **Folder of images**: annotations are saved to `<output_path>/<folder name>.h5`
  (`output_path` in `config.yml`). Reopening the folder continues from that file.
* **.h5 file**: the first save asks where to write (default `<name>_modified.h5`).

Press **F1** in the application for shortcuts and mouse actions. Shortcuts are
configured in `src/multilabeller/config.yml`.

## Layout

```
src/multilabeller/
  core/        no GUI: shapes, annotations, .h5 I/O, image sources, session, detectors
  gui_qt/      PySide6 interface
  config.yml
  (other files: legacy Tk interface, main.py)
tests/         pytest (core + GUI driven offscreen)
```

## Detector plugins

```python
# my_detectors.py
from multilabeller.core.detectors import Detector, contours_from_mask

class BubbleUNet(Detector):
    name = "Bubble U-Net"
    description = "My network"

    def load(self):                  # once, in a worker thread
        self.model = ...

    def detect(self, image):         # HxWx3 uint8 BGR (or HxW)
        mask = self.model(image)     # binary or label mask
        return contours_from_mask(mask, min_area=20)
```

Register it in `config.yml`:

```yaml
detectors:
  plugins: ["/path/to/my_detectors.py"]
```

or as an entry point (`multilabeller.detectors` group) of an installed package.
Detector output is shown in yellow; it turns red once edited by hand.

## Tests

```bash
pip install pytest && pytest
```
