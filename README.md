# CNNs for citrus diseases

This project trains a convolutional neural network on citrus leaf images to classify healthy tissue from HLB (Huanglongbing). A companion script runs the exported TensorFlow SavedModel on a Raspberry Pi (for example flown over an orchard), scores each captured frame in a loop, and writes GPS-tagged CSV rows when diseased leaves are detected so locations can be mapped later.

<p align="center">
  <video src="media/video3.mp4" controls width="720">Demo flight over a citrus orchard with the Pi payload.</video>
</p>

## Software & libraries

- TensorFlow and Keras (the original notebook targeted `tensorflow==2.3.x` on Raspberry Pi Python 3.7).
- OpenCV (`cv2`), NumPy.
- scikit-learn for `LabelEncoder`, train/test split, and related utilities.
- Jupyter, Matplotlib, and tqdm for the training notebook workflow.
- On the Pi: `picamera` or `fswebcam` for capture; `gpsd` with Python `gps` bindings for fixes.
- The trained weights live under `citrus_disease_model/` next to `DetectCitrusDisease.py`; the big shard is stored via **Git LFS** on GitHub. After cloning, run **`git lfs install`** once, then **`git lfs pull`** in the repo root so `variables.data-*` is the real checkpoint (not a tiny pointer file).

## Concepts

- CNN image classification — conv layers on RGB leaves resized to 150×150 in the edge preprocessing path.
- Supervised folders — labeled `healthy` vs `hlb` image directories feeding the notebook pipeline.
- Data augmentation — ImageDataGenerator-style transforms during training as defined in the notebook.
- Train/validation split — held-out evaluation before exporting the SavedModel.
- SavedModel plus pickle — `tf.keras.models.load_model` on `citrus_disease_model/`; pickled label encoder beside it.
- Edge loop — capture, normalize, softmax/argmax, then GPS read and CSV append only when the class is not `healthy`.

## Hardware

- Raspberry Pi (mounted on an airframe/over an orchard in the science-fair demo).
- Pi Camera Module or a USB webcam (the script switches between `picamera` and `fswebcam` paths).
- GPS receiver exposed through `gpsd` for latitude, longitude, and altitude on diseased hits.
- Drone/airframe hardware is yours to provision; follow local regulations for flight and imaging.

<p align="center">
  <img src="media/image1.jpeg" width="48%" alt="Raspberry Pi with Pi Camera and GPS on the bench" />
  <img src="media/image2.jpeg" width="48%" alt="Pi Camera module mounted on the edge enclosure" />
</p>
<p align="center">
  <img src="media/image3.jpeg" width="48%" alt="Drone airframe with Pi payload mounted for the science-fair demo" />
  <img src="media/image4.jpeg" width="48%" alt="Custom Pi + camera mount on the quadcopter" />
</p>
<p align="center">
  <video src="media/video1.mp4" controls width="240">Orchard flight</video>
  <video src="media/video2.mp4" controls width="240">Orchard flight</video>
</p>
