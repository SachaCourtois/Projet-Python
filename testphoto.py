
import os
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CHARGEMENT DES IMAGES
# ==========================================

base_dir = os.path.dirname(os.path.abspath(__file__))

image1_path = os.path.join(base_dir, 'testphoto.jpeg')
image2_path = os.path.join(base_dir, 'table.jpg')

img1 = cv.imread(image1_path)
img2 = cv.imread(image2_path)

if img1 is None:
    raise FileNotFoundError(f"Impossible de lire : {image1_path}")

if img2 is None:
    raise FileNotFoundError(f"Impossible de lire : {image2_path}")


# ==========================================
# 2. CONVERSION EN NIVEAUX DE GRIS
# ==========================================

img1_gray = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
img2_gray = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)


# ==========================================
# 3. REDIMENSIONNEMENT POUR LE TRAITEMENT
# ==========================================

def resize_image(img, max_width=1600, max_height=1200):

    scale = min(
        max_width / img.shape[1],
        max_height / img.shape[0],
        1.0
    )

    if scale < 1.0:
        img = cv.resize(
            img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_AREA
        )

    return img


img1_small = resize_image(img1_gray)
img2_small = resize_image(img2_gray)


# ==========================================
# 4. DETECTION DES FEATURES AVEC ORB
# ==========================================

orb = cv.ORB_create(
    nfeatures=5000,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=20,
    fastThreshold=20
)

keypoints1, descriptors1 = orb.detectAndCompute(
    img1_small, None
)

keypoints2, descriptors2 = orb.detectAndCompute(
    img2_small, None
)

print("Points image 1 :", len(keypoints1))
print("Points image 2 :", len(keypoints2))

if descriptors1 is None or descriptors2 is None:
    raise ValueError("Aucun descripteur détecté dans une des images.")


# ==========================================
# 5. BRUTE FORCE MATCHING KNN
# ==========================================
bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)

knn_matches = bf.knnMatch(
    descriptors1,
    descriptors2,
    k=2
)

good_matches = []

for pair in knn_matches:

    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < 0.75 * n.distance:
        good_matches.append(m)


# ==========================================
# 6. SELECTION DES MEILLEURES CORRESPONDANCES
# ==========================================

# On conserve les 100 meilleurs matches maximum
good_matches = knn_matches[:100]

print("Nombre de matches affichés :", len(good_matches))


# ==========================================
# 7. DESSIN DES CORRESPONDANCES
# ==========================================

matching_result = cv.drawMatches(
    img1_small,
    keypoints1,
    img2_small,
    keypoints2,
    good_matches,
    None,
    matchColor=(0, 255, 0),
    singlePointColor=(255, 0, 0),
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)


# ==========================================
# 8. AMELIORATION DE LA LISIBILITE
# ==========================================

# Agrandissement pour une meilleure visualisation
matching_result = cv.resize(
    matching_result,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv.INTER_CUBIC
)


# ==========================================
# 9. SAUVEGARDE EN HAUTE QUALITE
# ==========================================

output_path = os.path.join(
    base_dir,
    "feature_matching_final.png"
)

cv.imwrite(output_path, matching_result)

print("Image sauvegardée :", output_path)


# ==========================================
# 10. AFFICHAGE AVEC MATPLOTLIB
# ==========================================

plt.figure(figsize=(20, 12), dpi=200)

plt.imshow(
    cv.cvtColor(matching_result, cv.COLOR_BGR2RGB)
)

plt.axis("off")
plt.title("ORB Feature Matching", fontsize=18)

plt.tight_layout()

plt.show()


# ==========================================
# 11. AFFICHAGE AVEC OPENCV
# ==========================================

cv.namedWindow("testphoto", cv.WINDOW_NORMAL)
cv.imshow("testphoto", img1)

cv.namedWindow("table", cv.WINDOW_NORMAL)
cv.imshow("table", img2)

cv.namedWindow("Matching Result", cv.WINDOW_NORMAL)
cv.imshow("Matching Result", matching_result)

cv.waitKey(0)
cv.destroyAllWindows()
