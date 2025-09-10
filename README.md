
# 🚀 YOLOv11 Medical & Industrial Demos

This repository showcases the use of **Ultralytics YOLOv11 models** for **real-world medical and industrial applications**, including 🧠 **brain tumor detection & segmentation**, 🦺 **PPE detection**, and 🐔 **chicken disease classification**.

All experiments were trained with **Roboflow datasets** and tested in **Google Colab**, with results saved automatically under `/runs/`.

---

## 📌 Features

* Run **YOLOv11 pretrained and custom-trained models** in Colab
* Perform tasks:

  * ✅ **Brain Tumor Detection** (Object Detection)
  * ✅ **Brain Tumor Segmentation** (Instance Segmentation)
  * ✅ **PPE Detection** (Safety helmets, vests, etc.)
  * ✅ **Chicken Disease Classification** (Healthy vs Sick)
* Save predictions automatically in `/content/runs/`
* Visualize results inline with `.show()`
* Works on both **images and videos**

---

## 📂 Project Structure

```
YOLOv11-Medical-Industrial-Classification-Ditection-Segmentation-Tracking-PPE/
│── brain_tumor_detection.ipynb          # Brain tumor object detection
│── brain_tumor_segmentation.ipynb       # Brain tumor instance segmentation
│── ppe_detection.ipynb                  # PPE detection
│── chicken_disease_classification.ipynb # Chicken disease classification
│── requirements.txt                     # Dependencies
│── README.md                            # Documentation
```

---

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/vipunsanjana/YOLOv11-Medical-Industrial-Classification-Ditection-Segmentation-Tracking-PPE.git
cd YOLOv11-Medical-Industrial-Classification-Ditection-Segmentation-Tracking-PPE

# Install dependencies (Python 3.8+ recommended)
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Brain Tumor Detection

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  
results = model("tumor_scan.jpg", save=True)  
results[0].show()
```

### 2. PPE Detection

```python
model = YOLO("/content/runs/detect/train/weights/best.pt")  
results = model("ppe_test.jpg", save=True)  
results[0].show()
```

### 3. Brain Tumor Segmentation

```python
model = YOLO("yolo11n-seg.pt")  
results = model("tumor_scan.jpg", save=True)  
results[0].show()
```

### 4. Chicken Disease Classification

```python
model = YOLO("yolo11n-cls.pt")  
results = model("chicken.jpg", save=True)  
results[0].show()
```

---

## 📊 Example Output

```
- runs/detect/   → Object Detection results (Brain Tumor, PPE)
- runs/segment/  → Segmentation results (Brain Tumor masks)
- runs/classify/ → Classification results (Chicken disease)
```

---

## 🛠️ Tech Stack

* Python 3.8+
* Ultralytics YOLOv11
* Roboflow
* SAM2

---

## 👨‍💻 Author

**Vipun Sanjana**
*Software Engineer | AI & ML | Fullstack DevOps*

---