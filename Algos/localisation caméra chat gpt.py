
import cv2 as cv
import numpy as np

# --------------------------------------------------
# 1. CHARGEMENT DES IMAGES
# --------------------------------------------------

map_img = cv.imread("table.jpg")
photo = cv.imread("testphoto.jpeg")

if map_img is None or photo is None:
    raise FileNotFoundError("Impossible de charger table.jpg ou testphoto.jpeg")

map_h, map_w = map_img.shape[:2]
photo_h, photo_w = photo.shape[:2]

print("Dimensions du plan :", map_w, "x", map_h)
print("Dimensions photo :", photo_w, "x", photo_h)


# --------------------------------------------------
# 2. DIMENSIONS REELLES DU TERRAIN (EN MM)
# --------------------------------------------------

TABLE_LENGTH = 3000.0  # X : gauche vers droite
TABLE_WIDTH = 2000.0   # Y : bas vers haut


# --------------------------------------------------
# 3. CALIBRATION DE LA CAMERA
# Remplacer ces valeurs par celles de ta calibration
# --------------------------------------------------

fx = 1200.0  # A REMPLACER
fy = 1200.0  # A REMPLACER
cx = photo_w / 2
cy = photo_h / 2

camera_matrix = np.array([
    [fx, 0,  cx],
    [0,  fy, cy],
    [0,  0,  1]
], dtype=np.float64)

# Remplacer également par les coefficients réels
dist_coeffs = np.zeros((5, 1), dtype=np.float64)


# --------------------------------------------------
# 4. DETECTION DES POINTS ORB
# --------------------------------------------------

orb = cv.ORB_create(nfeatures=8000)

kp_map, des_map = orb.detectAndCompute(map_img, None)
kp_photo, des_photo = orb.detectAndCompute(photo, None)

if des_map is None or des_photo is None:
    raise RuntimeError("Pas assez de points caractéristiques détectés.")


# --------------------------------------------------
# 5. APPARIEMENT DES DESCRIPTEURS
# --------------------------------------------------

bf = cv.BFMatcher(cv.NORM_HAMMING)

matches_knn = bf.knnMatch(des_map, des_photo, k=2)

good_matches = []

for pair in matches_knn:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

print("Correspondances retenues :", len(good_matches))

if len(good_matches) < 10:
    raise RuntimeError("Pas assez de correspondances fiables.")


# --------------------------------------------------
# 6. CONVERSION DES PIXELS DU PLAN EN COORDONNEES
#    REELLES (X,Y,Z) EN MILLIMETRES
# --------------------------------------------------

object_points = []
image_points = []

for match in good_matches:

    # Position du point dans table.jpg
    px, py = kp_map[match.queryIdx].pt

    # Conversion pixel -> millimètres
    X = (px / (map_w - 1)) * TABLE_LENGTH

    # L'origine Y=0 est en bas du terrain
    Y = (1.0 - py / (map_h - 1)) * TABLE_WIDTH

    # Le terrain est un plan : Z=0
    object_points.append([X, Y, 0.0])

    # Position correspondante dans la photo caméra
    u, v = kp_photo[match.trainIdx].pt
    image_points.append([u, v])

object_points = np.asarray(object_points, dtype=np.float64)
image_points = np.asarray(image_points, dtype=np.float64)


# --------------------------------------------------
# 7. ESTIMATION DE LA POSITION DE LA CAMERA
# --------------------------------------------------

success, rvec, tvec, inliers = cv.solvePnPRansac(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs,
    iterationsCount=3000,
    reprojectionError=5.0,
    confidence=0.999,
    flags=cv.SOLVEPNP_EPNP
)

if not success or inliers is None or len(inliers) < 6:
    raise RuntimeError("Echec de solvePnPRansac.")

print("Nombre d'inliers PnP :", len(inliers))

# Raffinement avec les correspondances retenues
inlier_indices = inliers.ravel()

object_inliers = object_points[inlier_indices]
image_inliers = image_points[inlier_indices]

rvec, tvec = cv.solvePnPRefineLM(
    object_inliers,
    image_inliers,
    camera_matrix,
    dist_coeffs,
    rvec,
    tvec
)


# --------------------------------------------------
# 8. CALCUL DE LA POSITION DE LA CAMERA
# --------------------------------------------------

R, _ = cv.Rodrigues(rvec)

# solvePnP donne la transformation monde -> caméra.
# On inverse cette transformation pour obtenir
# la position de la caméra dans le repère du terrain.

camera_position = -R.T @ tvec

camera_x = float(camera_position[0, 0])
camera_y = float(camera_position[1, 0])
camera_z = float(camera_position[2, 0])

print("\nPOSITION ESTIMEE DE LA CAMERA")
print("X =", round(camera_x, 1), "mm")
print("Y =", round(camera_y, 1), "mm")
print("Z =", round(camera_z, 1), "mm")


# --------------------------------------------------
# 9. ERREUR DE REPROJECTION
# --------------------------------------------------

projected_points, _ = cv.projectPoints(
    object_inliers,
    rvec,
    tvec,
    camera_matrix,
    dist_coeffs
)

errors = np.linalg.norm(
    projected_points.reshape(-1, 2) - image_inliers,
    axis=1
)

print("Erreur moyenne de reprojection :",
      round(float(np.mean(errors)), 2), "pixels")


# --------------------------------------------------
# 10. AFFICHAGE DE LA POSITION SUR LE PLAN
# --------------------------------------------------

result = map_img.copy()

print("\nVérification des coordonnées :")
print("Camera X :", camera_x)
print("Camera Y :", camera_y)
print("Camera Z :", camera_z)

print("Terrain X : 0 à", TABLE_LENGTH)
print("Terrain Y : 0 à", TABLE_WIDTH)

# Conversion des coordonnées réelles vers les pixels
map_x = int(camera_x / TABLE_LENGTH * (map_w - 1))
map_y = int((1 - camera_y / TABLE_WIDTH) * (map_h - 1))

# Dessiner le point même s'il est hors du terrain
if 0 <= map_x < map_w and 0 <= map_y < map_h:

    cv.circle(result, (map_x, map_y), 15, (0, 0, 255), -1)

    cv.circle(result, (map_x, map_y), 20, (255, 255, 255), 3)

    cv.putText(
        result,
        "CAMERA",
        (map_x + 25, map_y - 20),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

else:
    print("La caméra est estimée en dehors de la carte.")

# Redimensionnement pour l'affichage
screen_width = 1200
scale = screen_width / map_w

display = cv.resize(
    result,
    (screen_width, int(map_h * scale))
)

cv.namedWindow("Position camera", cv.WINDOW_NORMAL)

cv.imshow("Position camera", display)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("position_camera.jpg", result)
