# Documentation technique --- ORB Feature Matching avec Lowe et RANSAC

## 1. Objectif du programme

Ce programme compare deux images :

-   `testphoto.jpeg` : la photographie rapprochée à localiser ;
-   `table.jpg` : l'image générale du plateau, utilisée comme référence.

Il détecte des points caractéristiques dans les deux images avec ORB,
compare leurs descripteurs, filtre les associations ambiguës avec le
ratio test de Lowe, puis utilise RANSAC pour conserver les
correspondances compatibles avec une même homographie.

Le programme affiche et sauvegarde une image montrant les
correspondances retenues.

> Important : une correspondance retenue par RANSAC est cohérente avec
> le modèle géométrique estimé. Cela ne prouve pas à 100 % qu'elle
> désigne le même détail physique. Les motifs répétitifs du plateau
> (feuilles, lignes de grille, chiffres) peuvent encore créer des
> ambiguïtés.

------------------------------------------------------------------------

## 2. Bibliothèques importées

``` python
import os
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
```

-   `os` : permet de manipuler les chemins et les fichiers du système.
-   `cv2` (importé sous le nom `cv`) : bibliothèque OpenCV, utilisée
    pour lire les images, détecter les points caractéristiques, comparer
    les descripteurs et afficher les résultats.
-   `numpy` (importé sous le nom `np`) : permet de manipuler des
    tableaux numériques, notamment les coordonnées des points.
-   `matplotlib.pyplot` (importé sous le nom `plt`) : permet d'afficher
    le résultat dans une figure.

------------------------------------------------------------------------

## 3. Chargement des images

``` python
base_dir = os.path.dirname(os.path.abspath(__file__))
```

-   `__file__` désigne le chemin du fichier Python en cours d'exécution.
-   `os.path.abspath(__file__)` transforme ce chemin en chemin absolu.
-   `os.path.dirname(...)` récupère le dossier qui contient le script.

`base_dir` contient donc le dossier du programme. Cela évite de dépendre
du dossier depuis lequel le terminal a été lancé.

``` python
image1_path = os.path.join(base_dir, 'testphoto.jpeg')
image2_path = os.path.join(base_dir, 'table.jpg')
```

`os.path.join` construit les chemins des deux images en utilisant le
dossier du script. Les deux images doivent donc se trouver dans ce
dossier, sauf si les chemins sont adaptés.

``` python
img1 = cv.imread(image1_path)
img2 = cv.imread(image2_path)
```

`cv.imread` lit les fichiers et les charge sous forme de tableaux NumPy.

Par défaut, OpenCV lit une image couleur dans l'ordre des canaux **BGR**
(bleu, vert, rouge), et non RGB.

Si le fichier est introuvable ou illisible, `imread` renvoie `None`.

``` python
if img1 is None:
    raise FileNotFoundError(image1_path)

if img2 is None:
    raise FileNotFoundError(image2_path)
```

Ces tests arrêtent le programme immédiatement si une image n'a pas été
chargée. `raise` déclenche une exception et affiche le chemin concerné.
Cela évite de poursuivre avec une image inexistante.

------------------------------------------------------------------------

## 4. Conversion en niveaux de gris

``` python
img1_gray = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
img2_gray = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)
```

`cv.cvtColor` convertit les images BGR en niveaux de gris.

-   `img1_gray` contient la version en niveaux de gris de la
    photographie rapprochée.
-   `img2_gray` contient la version en niveaux de gris de l'image de
    référence.
-   `cv.COLOR_BGR2GRAY` indique à OpenCV la conversion à effectuer.

ORB travaille sur l'intensité des pixels et n'a pas besoin de conserver
les trois canaux de couleur. La conversion réduit donc la quantité de
données à traiter.

Conséquence : dans cette version, la couleur n'est pas utilisée pour
distinguer deux détails. Deux motifs de couleurs différentes mais de
formes et de contrastes proches peuvent donc être confondus.

------------------------------------------------------------------------

## 5. Redimensionnement des images

``` python
def resize_image(img, max_width=1600, max_height=1200):
```

Cette fonction reçoit une image `img` et définit une largeur maximale de
1600 pixels ainsi qu'une hauteur maximale de 1200 pixels.

``` python
scale = min(
    max_width / img.shape[1],
    max_height / img.shape[0],
    1.0
)
```

`img.shape` contient les dimensions du tableau :

-   `img.shape[0]` : hauteur ;
-   `img.shape[1]` : largeur ;
-   `img.shape[2]` : nombre de canaux, pour une image couleur.

Le programme calcule trois limites d'échelle :

1.  l'échelle nécessaire pour ne pas dépasser 1600 pixels de largeur ;
2.  l'échelle nécessaire pour ne pas dépasser 1200 pixels de hauteur ;
3.  `1.0`, qui interdit d'agrandir une image déjà plus petite.

`min(...)` choisit la plus petite valeur. Le rapport largeur/hauteur est
ainsi conservé et l'image n'est jamais agrandie.

``` python
if scale < 1.0:
```

Le redimensionnement n'est effectué que si l'image dépasse au moins une
des dimensions maximales.

``` python
img = cv.resize(
    img,
    None,
    fx=scale,
    fy=scale,
    interpolation=cv.INTER_AREA
)
```

-   `cv.resize` redimensionne l'image.
-   `None` signifie que la taille de sortie sera calculée à partir des
    facteurs `fx` et `fy`.
-   `fx=scale` applique l'échelle à la largeur.
-   `fy=scale` applique la même échelle à la hauteur.
-   `cv.INTER_AREA` est une interpolation généralement adaptée à la
    réduction d'une image.

``` python
return img
```

La fonction renvoie l'image redimensionnée, ou l'image d'origine si
aucune réduction n'était nécessaire.

``` python
img1_small = resize_image(img1_gray)
img2_small = resize_image(img2_gray)
```

Les deux images en niveaux de gris sont redimensionnées séparément. Les
points ORB et les coordonnées calculées ensuite appartiennent à ces
images redimensionnées.

**Point important :** les coordonnées produites par la suite sont
exprimées dans le repère des images `img1_small` et `img2_small`, pas
nécessairement dans celui des images originales.

------------------------------------------------------------------------

## 6. Détection des points caractéristiques avec ORB

``` python
orb = cv.ORB_create(
    nfeatures=4000,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=20,
    fastThreshold=20
)
```

Cette instruction crée un détecteur et extracteur ORB (*Oriented FAST
and Rotated BRIEF*).

ORB réalise deux opérations :

1.  il détecte des points caractéristiques, appelés *keypoints* ;
2.  il calcule pour chaque point un descripteur binaire qui décrit son
    voisinage.

Les paramètres utilisés :

### `nfeatures=4000`

Nombre maximal de points caractéristiques que l'algorithme cherche à
conserver.

Ce n'est pas une garantie d'obtenir exactement 4000 points : le nombre
réel dépend du contenu de l'image.

### `scaleFactor=1.2`

Facteur d'échelle entre deux niveaux successifs de la pyramide d'images.

ORB examine plusieurs résolutions pour détecter des caractéristiques de
tailles différentes. Une valeur de 1.2 correspond à un compromis courant
entre couverture des échelles et coût de calcul.

### `nlevels=8`

Nombre de niveaux de la pyramide d'images utilisés par ORB.

Cela permet de rechercher des caractéristiques à plusieurs échelles.

### `edgeThreshold=20`

Marge utilisée près des bords de l'image pour éviter de détecter des
points dont le voisinage nécessaire au calcul du descripteur dépasserait
l'image.

### `fastThreshold=20`

Seuil du détecteur FAST utilisé pour repérer les coins. Augmenter ce
seuil rend généralement la détection moins sensible et peut réduire le
nombre de points détectés. Le résultat dépend toutefois de l'image.

``` python
keypoints1, descriptors1 = orb.detectAndCompute(img1_small, None)
keypoints2, descriptors2 = orb.detectAndCompute(img2_small, None)
```

`detectAndCompute` détecte les points et calcule leurs descripteurs.

Pour chaque image :

-   `keypoints` contient les informations sur les points détectés :
    position, échelle, orientation, etc. ;
-   `descriptors` contient les signatures binaires associées aux points.

Le `None` indique qu'aucun masque n'est fourni : ORB peut examiner toute
l'image.

Les deux images sont traitées indépendamment. Les points de `keypoints1`
appartiennent à `img1_small`, tandis que ceux de `keypoints2`
appartiennent à `img2_small`.

``` python
print("Points image 1 :", len(keypoints1))
print("Points image 2 :", len(keypoints2))
```

Ces lignes affichent le nombre de points détectés dans chaque image.
Elles ne donnent pas le nombre de correspondances entre les images.

``` python
if descriptors1 is None or descriptors2 is None:
    raise ValueError("Aucun descripteur détecté.")
```

Si ORB n'a produit aucun descripteur dans au moins une image, le
programme s'arrête. Il serait impossible d'effectuer le matching sans
descripteurs.

------------------------------------------------------------------------

## 7. Matching avec KNN et Brute Force

``` python
bf = cv.BFMatcher(
    cv.NORM_HAMMING,
    crossCheck=False
)
```

Cette instruction crée un comparateur de descripteurs (*Brute Force
Matcher*).

-   `cv.NORM_HAMMING` choisit la distance de Hamming. Elle compte le
    nombre de bits différents entre deux descripteurs binaires ORB.
-   `crossCheck=False` désactive le contrôle de réciprocité intégré.
    C'est nécessaire ici pour utiliser `knnMatch` avec plusieurs
    voisins.

Plus la distance de Hamming est faible, plus les deux descripteurs sont
similaires. Une faible distance ne prouve cependant pas que les points
représentent le même détail réel.

``` python
knn_matches = bf.knnMatch(
    descriptors1,
    descriptors2,
    k=2
)
```

`knnMatch` compare les descripteurs des deux images.

Pour chaque descripteur de la première image, il recherche les deux
descripteurs les plus proches dans la deuxième image.

-   `k=2` demande les deux meilleurs candidats ;
-   `knn_matches` contient les résultats de ces recherches ;
-   chaque paire contient normalement deux objets `DMatch`, classés du
    plus proche au deuxième plus proche.

Un objet `DMatch` contient notamment :

-   `queryIdx` : indice du descripteur dans la première image ;
-   `trainIdx` : indice du descripteur correspondant dans la deuxième
    image ;
-   `distance` : distance entre les deux descripteurs.

------------------------------------------------------------------------

## 8. Ratio test de Lowe

``` python
good_matches = []
```

Crée une liste vide qui recevra les correspondances passant le test de
Lowe.

``` python
ratio_threshold = 0.75
```

Définit le seuil du ratio test.

``` python
for pair in knn_matches:
```

Parcourt chaque paire de candidats obtenue avec KNN.

``` python
if len(pair) < 2:
    continue
```

Vérifie que la paire contient bien deux candidats. Si ce n'est pas le
cas, la paire est ignorée.

``` python
m, n = pair
```

-   `m` représente le meilleur candidat, donc celui dont la distance est
    la plus faible ;
-   `n` représente le deuxième meilleur candidat.

``` python
if m.distance < ratio_threshold * n.distance:
    good_matches.append(m)
```

Le meilleur candidat est conservé si sa distance est suffisamment plus
faible que celle du deuxième candidat.

La condition correspond à :

\[ d_1 \< 0{,}75 `\times `{=tex}d_2 \]

où `d1` est la distance du meilleur candidat et `d2` celle du deuxième.

Le but est d'écarter les associations ambiguës : si les deux candidats
sont presque aussi proches, le meilleur n'est pas suffisamment distinct.

Le seuil `0.75` est un point de départ, pas une valeur universellement
optimale. Il peut être ajusté en fonction des images.

``` python
print("Matches après Lowe :", len(good_matches))
```

Affiche le nombre de correspondances conservées après le ratio test.

**À retenir :** Lowe filtre les correspondances ambiguës à partir des
descripteurs. Il ne vérifie pas encore leur cohérence géométrique dans
l'image.

------------------------------------------------------------------------

## 9. Préparation et filtrage géométrique avec RANSAC

### Vérifier le nombre de correspondances

``` python
if len(good_matches) < 4:
    raise ValueError(
        "Pas assez de correspondances pour calculer une homographie."
    )
```

Une homographie possède huit degrés de liberté indépendants (la matrice
3 × 3 est définie à un facteur d'échelle près). Il faut au minimum
quatre correspondances non dégénérées pour l'estimer.

Quatre correspondances suffisent mathématiquement dans le cas idéal,
mais davantage sont nécessaires en pratique pour obtenir une estimation
robuste avec RANSAC.

### Extraire les coordonnées des points

``` python
src_pts = np.float32([
    keypoints1[m.queryIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)
```

Cette expression construit la liste des positions des points de la
première image qui participent aux correspondances retenues par Lowe.

Décomposition :

-   `for m in good_matches` parcourt les correspondances ;
-   `m.queryIdx` donne l'indice du point dans `keypoints1` ;
-   `.pt` récupère ses coordonnées `(x, y)` ;
-   `np.float32(...)` convertit les coordonnées en nombres flottants 32
    bits ;
-   `.reshape(-1, 1, 2)` met les données dans la forme attendue par
    OpenCV : nombre de points × 1 × 2 coordonnées.

`src_pts` représente donc les points sources, dans `testphoto.jpeg`
redimensionnée.

``` python
dst_pts = np.float32([
    keypoints2[m.trainIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)
```

Même opération pour les points correspondants dans la deuxième image.

-   `m.trainIdx` donne l'indice du point dans `keypoints2`.
-   `dst_pts` représente les points de destination, dans `table.jpg`
    redimensionnée.

L'ordre est important : chaque point de `src_pts` correspond au point
placé au même rang dans `dst_pts`.

### Calculer l'homographie

``` python
H, mask = cv.findHomography(
    src_pts,
    dst_pts,
    cv.RANSAC,
    3.0,
    maxIters=5000,
    confidence=0.995
)
```

C'est l'une des instructions centrales du programme.

`cv.findHomography` estime une transformation projective entre les
points sources et les points de destination.

**La matrice `H`**

`H` est une matrice 3 × 3 qui transforme les coordonnées de
`testphoto.jpeg` vers celles de `table.jpg`.

Elle peut être représentée ainsi :

\[ H =
```{=tex}
\begin{bmatrix}
h_{11} & h_{12} & h_{13}\\
h_{21} & h_{22} & h_{23}\\
h_{31} & h_{32} & h_{33}
\end{bmatrix}
```
\]

Pour un point source `(x, y)`, la transformation projective donne, après
normalisation :

\[ x' = `\frac{h_{11}x+h_{12}y+h_{13}}`{=tex}
{h\_{31}x+h\_{32}y+h\_{33}} \]

\[ y' = `\frac{h_{21}x+h_{22}y+h_{23}}`{=tex}
{h\_{31}x+h\_{32}y+h\_{33}} \]

`H` est calculée automatiquement à partir des correspondances fournies.
Elle n'est pas définie manuellement.

**Le masque `mask`**

`mask` indique quelles correspondances sont considérées comme
compatibles avec l'homographie estimée :

-   `1` : *inlier*, correspondance compatible avec le modèle ;
-   `0` : *outlier*, correspondance rejetée par le modèle.

**Les paramètres de `findHomography`**

-   `src_pts` : coordonnées dans l'image rapprochée ;
-   `dst_pts` : coordonnées correspondantes dans l'image de référence ;
-   `cv.RANSAC` : méthode robuste qui estime le modèle en présence de
    correspondances incorrectes ;
-   `3.0` : seuil d'erreur de reprojection, en pixels, dans le repère
    des points fournis ;
-   `maxIters=5000` : nombre maximal d'itérations de RANSAC ;
-   `confidence=0.995` : niveau de confiance demandé pour arrêter la
    recherche lorsque les conditions de l'algorithme sont satisfaites.

RANSAC teste des hypothèses de transformation à partir de sous-ensembles
de correspondances, puis recherche celles qui sont compatibles avec le
modèle. Il ne garantit pas que chaque inlier soit une correspondance
physique correcte.

### Vérifier le calcul

``` python
if H is None or mask is None:
    raise ValueError("Impossible de calculer une homographie fiable.")
```

Si OpenCV n'a pas réussi à calculer l'homographie ou le masque, le
programme s'arrête.

Cette vérification confirme que des résultats ont été retournés, mais ne
suffit pas à démontrer que l'homographie est correcte. Il faut aussi
contrôler la qualité et la répartition des inliers, ainsi que la zone
projetée.

### Conserver les inliers

``` python
inlier_matches = [
    m for m, keep in zip(good_matches, mask.ravel())
    if keep
]
```

Cette compréhension de liste parcourt simultanément :

-   `good_matches`, la liste des correspondances après Lowe ;
-   `mask.ravel()`, le masque RANSAC aplati en une liste de valeurs.

`zip` associe chaque correspondance à son indicateur RANSAC.

La condition `if keep` ne conserve que les correspondances dont le
masque vaut `1`.

`inlier_matches` contient donc les correspondances acceptées par RANSAC.

``` python
print("Matches après RANSAC :", len(inlier_matches))
```

Affiche le nombre d'inliers.

``` python
print(
    "Taux de correspondances géométriquement cohérentes :",
    round(100 * len(inlier_matches) / len(good_matches), 2),
    "%"
)
```

Calcule le pourcentage d'inliers parmi les correspondances après Lowe :

\[ `\text{Taux}`{=tex} = `\frac{\text{nombre d'inliers}}`{=tex}
{`\text{nombre de matches après Lowe}`{=tex}} `\times 100`{=tex} \]

`round(..., 2)` arrondit le résultat à deux décimales.

Ce taux mesure la proportion de correspondances compatibles avec
l'homographie retenue. Un taux élevé est encourageant, mais ne garantit
pas à lui seul une localisation correcte : des motifs répétitifs peuvent
parfois produire un modèle erroné mais cohérent.

------------------------------------------------------------------------

## 10. Dessiner les correspondances validées

``` python
matching_result = cv.drawMatches(
    img1_small,
    keypoints1,
    img2_small,
    keypoints2,
    inlier_matches,
    None,
    matchColor=(0, 255, 0),
    singlePointColor=None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)
```

`cv.drawMatches` crée une image de visualisation des correspondances.

Les arguments :

-   `img1_small` : première image, à gauche ;
-   `keypoints1` : points détectés dans la première image ;
-   `img2_small` : deuxième image, à droite ;
-   `keypoints2` : points détectés dans la deuxième image ;
-   `inlier_matches` : seules les correspondances retenues par RANSAC
    sont dessinées ;
-   `None` : OpenCV crée automatiquement l'image de sortie ;
-   `matchColor=(0, 255, 0)` : les traits de correspondance sont verts
    en BGR ;
-   `singlePointColor=None` : aucune couleur spécifique n'est imposée
    aux points isolés ;
-   `cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS` : n'affiche pas les
    points qui ne participent pas aux correspondances dessinées.

Le résultat est une image composée des deux images côte à côte, avec des
traits reliant les points correspondants.

Attention : ce dessin affiche les correspondances, mais ne dessine pas
le contour de la zone localisée. Pour afficher ce contour, il faut
projeter les quatre coins avec `cv.perspectiveTransform` et dessiner le
polygone sur l'image de référence.

------------------------------------------------------------------------

## 11. Agrandissement du résultat

``` python
matching_result = cv.resize(
    matching_result,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv.INTER_CUBIC
)
```

Cette instruction agrandit l'image de matching d'un facteur 1,5
horizontalement et verticalement.

-   `fx=1.5` : largeur multipliée par 1,5 ;
-   `fy=1.5` : hauteur multipliée par 1,5 ;
-   `cv.INTER_CUBIC` : interpolation cubique, utilisée ici pour obtenir
    un agrandissement visuellement plus doux.

Cet agrandissement sert uniquement à améliorer la lisibilité. Il ne
détecte pas de nouveaux points et n'améliore pas la précision du
matching.

------------------------------------------------------------------------

## 12. Sauvegarde de l'image

``` python
output_path = os.path.join(
    base_dir,
    "feature_matching_final.png"
)
```

Construit le chemin complet du fichier de sortie dans le même dossier
que le script.

``` python
cv.imwrite(output_path, matching_result)
```

Enregistre l'image de visualisation au format PNG.

`cv.imwrite` renvoie un booléen indiquant si l'écriture a réussi. Le
code actuel ne vérifie pas ce retour.

``` python
print("Image sauvegardée :", output_path)
```

Affiche le chemin de sauvegarde dans le terminal.

------------------------------------------------------------------------

## 13. Affichage avec Matplotlib

``` python
plt.figure(figsize=(20, 12), dpi=200)
```

Crée une figure de 20 pouces de largeur et 12 pouces de hauteur, avec
une résolution d'affichage de 200 points par pouce.

``` python
plt.imshow(
    cv.cvtColor(matching_result, cv.COLOR_BGR2RGB)
)
```

OpenCV utilise l'ordre BGR alors que Matplotlib attend généralement RGB.

`cv.cvtColor(..., cv.COLOR_BGR2RGB)` réordonne les canaux pour afficher
correctement les couleurs.

`plt.imshow` affiche l'image dans la figure.

``` python
plt.axis("off")
```

Masque les axes et les graduations.

``` python
plt.title("ORB Feature Matching - Lowe + RANSAC")
```

Ajoute un titre à la figure.

``` python
plt.tight_layout()
```

Ajuste automatiquement les marges pour limiter les chevauchements.

``` python
plt.show()
```

Affiche la figure.

------------------------------------------------------------------------

## 14. Affichage avec OpenCV

``` python
cv.namedWindow("testphoto", cv.WINDOW_NORMAL)
cv.imshow("testphoto", img1)
```

Crée une fenêtre nommée `testphoto`, redimensionnable grâce à
`cv.WINDOW_NORMAL`, puis affiche l'image originale en couleur.

``` python
cv.namedWindow("table", cv.WINDOW_NORMAL)
cv.imshow("table", img2)
```

Crée une deuxième fenêtre et affiche l'image originale du plateau.

``` python
cv.namedWindow("Matching Result", cv.WINDOW_NORMAL)
cv.imshow("Matching Result", matching_result)
```

Crée une troisième fenêtre et affiche le résultat des correspondances.

``` python
cv.waitKey(0)
```

Attend qu'une touche soit pressée. La valeur `0` signifie qu'il n'y a
pas de délai automatique.

``` python
cv.destroyAllWindows()
```

Ferme toutes les fenêtres créées par OpenCV.

------------------------------------------------------------------------

## 15. Vue d'ensemble du traitement

Le programme suit cette chaîne :

1.  **Chargement** : lire la photographie rapprochée et l'image
    générale.
2.  **Prétraitement** : convertir en niveaux de gris et réduire les
    dimensions si nécessaire.
3.  **Détection ORB** : détecter les points caractéristiques et calculer
    leurs descripteurs.
4.  **Matching KNN** : trouver les deux candidats les plus proches pour
    chaque descripteur de la première image.
5.  **Ratio test de Lowe** : éliminer les associations trop ambiguës.
6.  **RANSAC et homographie** : estimer la transformation géométrique et
    identifier les correspondances compatibles avec celle-ci.
7.  **Visualisation** : dessiner les correspondances retenues.
8.  **Export** : sauvegarder et afficher le résultat.

### Schéma simplifié

``` text
testphoto.jpeg                 table.jpg
      |                             |
      v                             v
 Conversion en niveaux de gris
      |                             |
      v                             v
 Redimensionnement des images
      |                             |
      v                             v
 Détection ORB et descripteurs
      |                             |
      +-------------+---------------+
                    |
                    v
               KNN Matching
                    |
                    v
              Ratio de Lowe
                    |
                    v
             Points correspondants
                    |
                    v
             Homographie + RANSAC
                    |
             +------+------+
             |             |
             v             v
          Inliers       Outliers
             |
             v
       Dessin des matches
             |
             v
       Image de résultat
```

------------------------------------------------------------------------

## 16. Limites et précautions pour ce plateau

Les deux images montrent une même surface plane, photographiée à des
échelles et des perspectives différentes. Une homographie est donc une
hypothèse géométrique adaptée, sous réserve que la surface soit
suffisamment plane et que les images montrent bien la même zone.

Quelques limites restent importantes :

-   **Motifs répétitifs :** plusieurs feuilles, intersections de grille
    ou chiffres peuvent se ressembler. ORB peut associer deux détails
    différents.
-   **RANSAC :** il élimine les correspondances incompatibles avec
    l'homographie estimée, mais un groupe de faux matches cohérent peut
    parfois être conservé.
-   **Répartition spatiale :** des inliers concentrés dans une petite
    zone ne garantissent pas une bonne localisation de toute la
    photographie.
-   **Qualité de l'image :** flou, reflets, ombres, perspective forte ou
    différences d'éclairage peuvent diminuer le nombre de
    correspondances fiables.
-   **Niveaux de gris :** la couleur n'est pas exploitée dans cette
    version.

Pour renforcer la validation, il est utile de contrôler la répartition
des inliers sur les deux images, l'erreur de reprojection, la forme et
la position du quadrilatère projeté, ainsi que la présence de points
dans plusieurs zones distinctives de la photographie.

### Attention aux coordonnées

`H` est calculée entre `img1_small` et `img2_small`. Toute projection
utilisant cette matrice doit donc partir de coordonnées exprimées dans
`img1_small` et produit des coordonnées dans `img2_small`.

Si l'on souhaite dessiner le contour sur l'image originale `img2`, il
faut tenir compte du facteur de redimensionnement de l'image de
référence ou recalculer la transformation dans les repères originaux.

------------------------------------------------------------------------

## 17. Différence entre matching et localisation de la zone

Le code actuel dessine les correspondances validées, mais **il ne
dessine pas encore la zone retrouvée sur l'image générale**.

Pour obtenir cette zone, on peut ajouter après le calcul de `H` :

``` python
# Dimensions de l'image rapprochée redimensionnée
h, w = img1_small.shape

# Quatre coins de l'image rapprochée
corners = np.float32([
    [0, 0],
    [w - 1, 0],
    [w - 1, h - 1],
    [0, h - 1]
]).reshape(-1, 1, 2)

# Transformation des coins vers le repère de table.jpg redimensionnée
projected_corners = cv.perspectiveTransform(corners, H)

# Préparer une copie couleur de l'image de référence
reference_display = cv.cvtColor(img2_small, cv.COLOR_GRAY2BGR)

# Dessiner le quadrilatère de la zone localisée
cv.polylines(
    reference_display,
    [np.int32(projected_corners)],
    True,
    (0, 255, 0),
    4
)

cv.imshow("Zone retrouvee", reference_display)
```

Cette étape utilise l'homographie calculée à partir du matching. Elle ne
réalise pas une nouvelle recherche : elle transforme les quatre coins de
la photographie rapprochée dans le repère de l'image de référence.

Il faut examiner le quadrilatère obtenu : il doit se trouver sur la
bonne zone du plateau et avoir une forme plausible. Un quadrilatère
aberrant peut signaler une homographie incorrecte.

------------------------------------------------------------------------

## 18. Résumé des variables importantes

  -----------------------------------------------------------------------
  Variable                            Contenu
  ----------------------------------- -----------------------------------
  `img1`                              Photographie rapprochée originale

  `img2`                              Image générale originale

  `img1_gray`                         Photographie en niveaux de gris

  `img2_gray`                         Image générale en niveaux de gris

  `img1_small`                        Photographie redimensionnée

  `img2_small`                        Image générale redimensionnée

  `orb`                               Détecteur et extracteur ORB

  `keypoints1`                        Points caractéristiques de la
                                      première image

  `keypoints2`                        Points caractéristiques de la
                                      deuxième image

  `descriptors1`                      Descripteurs ORB de la première
                                      image

  `descriptors2`                      Descripteurs ORB de la deuxième
                                      image

  `bf`                                Comparateur Brute Force

  `knn_matches`                       Deux meilleurs candidats par
                                      descripteur source

  `good_matches`                      Correspondances ayant passé le
                                      ratio test de Lowe

  `src_pts`                           Coordonnées sources des
                                      correspondances

  `dst_pts`                           Coordonnées de destination des
                                      correspondances

  `H`                                 Homographie de la première image
                                      redimensionnée vers la deuxième

  `mask`                              Masque des inliers et outliers de
                                      RANSAC

  `inlier_matches`                    Correspondances retenues par RANSAC

  `matching_result`                   Image de visualisation des
                                      correspondances
  -----------------------------------------------------------------------

## 19. Conclusion

Le programme ne se contente pas de comparer les pixels des deux images.
Il recherche des caractéristiques locales, compare leurs descripteurs,
puis vérifie si les associations peuvent être expliquées par une
transformation géométrique commune.

ORB et Lowe sélectionnent des candidats intéressants ; RANSAC vérifie
leur cohérence géométrique ; l'homographie `H` représente la
transformation estimée entre les deux images.

Le résultat est une localisation géométrique fondée sur les
correspondances détectées, mais sa fiabilité doit toujours être
contrôlée visuellement et à l'aide de mesures complémentaires.
