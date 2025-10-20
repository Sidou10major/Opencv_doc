# 🧠 Traitement et Analyse des Images — Documentation OpenCV
**Université M'hamed Bougara de Boumerdès (UMBB)**  
**Master : Intelligence Artificielle Appliquée (I2A)**  
**Module : Traitement et Analyse des Images**  
**Bibliothèque : OpenCV (cv2) — Python**

---

## 📘 CHAPITRE I — Définitions et notions de base liées à l’image

### 1. Image numérique et résolution
Une **image numérique** est une matrice de pixels.  
Chaque pixel représente une intensité lumineuse (en niveaux de gris ou couleurs RGB).

```python
import cv2
import numpy as np
img = cv2.imread('image.jpg')       # lecture d'une image couleur
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # conversion en niveaux de gris
print(img.shape)  # (hauteur, largeur, canaux)
```

- **Résolution spatiale** : nombre de pixels (ex: 1920×1080)
- **Résolution radiométrique** : nombre de bits/pixel (8 bits = 256 niveaux)

### 2. Convolution
La convolution applique un **noyau** (filtre) sur l’image.

```python
kernel = np.ones((3,3), np.float32)/9
filtered = cv2.filter2D(gray, -1, kernel)
```

### 3. Histogramme
L’histogramme décrit la distribution des intensités.

```python
hist = cv2.calcHist([gray], [0], None, [256], [0,256])
```

### 4. Texture
Les **textures** sont des motifs répétitifs détectables via des statistiques (variance locale, GLCM, LBP…).

### 5. Codage et espaces de représentation
Espaces courants : **RGB**, **HSV**, **LAB**, **GRAY**.

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
```

### 6. Formats d’images
- **Sans perte** : PNG, TIFF  
- **Avec perte** : JPEG  
- **Lecture/écriture** :
```python
cv2.imwrite('output.png', img)
```

### 7. Bruit
Types : **gaussien**, **poivre et sel**, **speckle**.

### 8. Compression
OpenCV prend en charge la lecture d’images compressées (JPEG, PNG), mais la compression/décompression avancée relève de `PIL` ou `imageio`.

---

## 🧹 CHAPITRE II — Prétraitement d’images

### 1. Filtrage spatial
Filtres linéaires et non-linéaires :

```python
# Filtre moyenneur
blur = cv2.blur(img, (5,5))

# Filtre gaussien
gauss = cv2.GaussianBlur(img, (5,5), 0)

# Filtre médian
median = cv2.medianBlur(img, 5)
```

### 2. Amélioration et rehaussement de contraste
```python
alpha, beta = 1.5, 30
contrast = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
```

### 3. Égalisation d’histogramme
```python
equalized = cv2.equalizeHist(gray)
```

### 4. Restauration d’images
Exemples : débruitage, correction de flou.

```python
denoised = cv2.fastNlMeansDenoising(gray)
```

### 5. Super résolution
OpenCV propose des modules `dnn_superres` pour la SR par réseaux neuronaux :
```python
from cv2 import dnn_superres
sr = dnn_superres.DnnSuperResImpl_create()
```

### 6. Transformations affines
Rotation, translation, mise à l’échelle :

```python
(h, w) = img.shape[:2]
M = cv2.getRotationMatrix2D((w/2, h/2), 45, 1.0)
rotated = cv2.warpAffine(img, M, (w, h))
```

---

## 🧩 CHAPITRE III — Segmentation d’images

### 1. Découpage par bloc / Quadtree
- Découpage basé sur la variance ou la texture (implémentation personnalisée).

### 2. Détection de contours
```python
edges = cv2.Canny(gray, 100, 200)
```

### 3. Segmentation en régions
Croissance de régions, fusion/division : souvent réalisées via `cv2.connectedComponents` ou algorithmes personnalisés.

### 4. Segmentation par classification pixellaire
Approches basées sur clustering :
```python
Z = gray.reshape((-1,1))
Z = np.float32(Z)
_, labels, centers = cv2.kmeans(Z, 2, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
            10, cv2.KMEANS_RANDOM_CENTERS)
segmented = centers[labels.flatten()].reshape(gray.shape)
```

### 5. Seuillage et binarisation
```python
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 11, 2)
```

### 6. Morphologie mathématique
```python
kernel = np.ones((5,5), np.uint8)
erosion = cv2.erode(thresh, kernel, iterations=1)
dilation = cv2.dilate(thresh, kernel, iterations=1)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
```

### 7. Détection des composants connexes
```python
num_labels, labels_im = cv2.connectedComponents(thresh)
```

### 8. Contours actifs (Snakes)
Implémentation via `cv2.grabCut` pour la segmentation semi-automatique :

```python
mask = np.zeros(img.shape[:2], np.uint8)
bgdModel = np.zeros((1,65), np.float64)
fgdModel = np.zeros((1,65), np.float64)
rect = (50,50,450,290)
cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
```

---

## 🧬 CHAPITRE IV — Extraction de l’information caractéristique

### 1. Détection de points d’intérêt
```python
orb = cv2.ORB_create()
kp, des = orb.detectAndCompute(gray, None)
img_kp = cv2.drawKeypoints(gray, kp, None, color=(0,255,0))
```

### 2. Descripteurs locaux
- SIFT, SURF (brevets, parfois non inclus)
- ORB, BRISK (libres et rapides)

### 3. Représentation vectorielle
Lescripteurs sont souvent stockés comme vecteurs dans un espace de caractéristiques pour la comparaison ultérieure.

---

## 🔍 CHAPITRE V — Similarité et mise en correspondance d’images

### 1. Correspondance de descripteurs
```python
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)
matches = sorted(matches, key=lambda x:x.distance)
```

### 2. Similarité entre images
Basée sur corrélation ou histogrammes :

```python
hist1 = cv2.calcHist([img1],[0],None,[256],[0,256])
hist2 = cv2.calcHist([img2],[0],None,[256],[0,256])
sim = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
```

---

## 📚 Ressources utiles
- OpenCV official documentation: [https://docs.opencv.org/](https://docs.opencv.org/)
- Tutorials (Python): [https://docs.opencv.org/master/d6/d00/tutorial_py_root.html](https://docs.opencv.org/master/d6/d00/tutorial_py_root.html)
- GitHub examples: [https://github.com/opencv/opencv-python](https://github.com/opencv/opencv-python)

---

**Auteur :** Boudaoud Sid Ahmed  
**Année universitaire :** 2025–2026  
**Usage :** Support pour les TPs du module *Traitement et Analyse des Images* (Master I2A, UMBB)
