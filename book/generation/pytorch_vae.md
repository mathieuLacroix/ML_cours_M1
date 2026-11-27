# PyTorch : autoencodeurs variationnels

Ce chapitre présente les notions manquantes pour l'implémentation d'un autoencoder variationnel pour générer des images.


```{important}
Il n'est pas possible de générer des images nettes avec un autoencodeur variationnel simple.
En effet, pour générer des images nettes, il faudrait complexifier l'architecture (ajouter d'autres couches, appliquer un autoencodeur variationnel hiérarchique, augmenter la taille de l'espace latent, etc), et surtout, il faudrait bien plus de puissance de calcul et de temps pour l'entraînement ![^ex:temps_entrainement] 

[^ex:temps_entrainement]: Le réseau VAE hiérachique proposé dans @vahdat2020nvae génère de très belles images mais il faut près de 4 jours d'entraînement sur le dataset Celeba d'où est tiré le dataset que l'on utilisera pour générer des images.
```

Comme la génération porte sur des images, nous utiliserons des réseaux convolutifs.
L'encodeur sera un réseau convolutif diminuant progressivement la hauteur et la largeur du tenseur tout en augmentant sa taille. Pour cela, on pourra utiliser la convolution présentée [ici](#cnn:couches-de-convolution). Par contre, contrairement à une tâche de classification, l'objectif est de revenir au même format pour le tenseur de sortie que celui d'entrée. On utilisera alors la **_convolution transposée_** ou **_déconvolution_**. De plus, les valeurs dans le tenseur de sortie doivent être comprises dans l'intervalle [0,1][^niveau_canal]. On utilisera alors la fonction d'activation sigmoïde.

[^niveau_canal]: Pour chaque canal, la valeur indique le niveau de couleur de chaque pixel.



## Calculs avec les tenseurs

Nous aurons besoin de faire quelques calculs avec les tenseurs : exponentiel, au carré, somme des éléments d'un tenseur, etc. Toutes ces opérations sont implémentées sous forme de fonctions/méthodes dans PyTorch. À chaque fois, il existe deux possibilités : `torch.fonction(t[,...])` ou `t.fonction([...])` où `t` est un tenseur.

### Somme des éléments d'un tenseur

On peut utiliser la fonction `sum` :

```python
t = torch.Tensor([1,2,3])
print(t.sum()) # affiche tensor(6.)

# autre possibilité
print(torch.sum(t))
```


### Mettre au carré

On peut utiliser la fonction puissance `pow` : 
```python
t = torch.Tensor([1,2,3])
print(t.pow(2)) # affiche tensor([1., 4., 9. ])

# autre possibilité
print(torch.pow(t, 2))
```

### Exponentiel

Pour appliquer la fonction exponentiel à tous les élements d'un tenseur, on utilise la fonction `exp` : 
```python
t = torch.Tensor([0,1,2])
print(t.exp()) # affiche tensor([1.0000, 2.7183, 7.3891])

# autre possibilité
print(torch.exp(t))
```

### Produit Hadamard

Pour faire le produit terme à terme de deux tenseurs, il suffit d'utiliser l'opérateur `*` : 
```python
t1 = torch.Tensor([1, 2, 3])
t2 = torch.Tensor([4, 5, 6])
print(t1 * t2) # affiche tensor([ 4., 10., 18.])
```

## Tenseurs aléatoires

Pour créer un tenseur $t$ dont les éléments sont indépendamment tirés aléatoirement selon la loi normale de centre 0 et de variance 1, on peut utiliser `randn`. On passe entre paramètre les dimensions du tenseur :
```python
t = torch.randn(2,3)
print(t) # affiche par exemple 
         # tensor([[ 1.7928,  0.3322, -0.0607],
         # [ 0.9543, -0.1217,  0.1088]])
```

Si on souhaite créer un tenseur aléatoire de même forme qu'un tenseur `t`, on peut utiliser `rand_like` : 
```python
t = torch.Tensor(2,3)
t2 = torch.randn_like(t)
print(t2) # affiche par exemple 
          # tensor([[ 1.7928,  0.3322, -0.0607],
          # [ 0.9543, -0.1217,  0.1088]])
```

Si l'on souhaite que les éléments du tenseur soient indépendamment tirés selon la loi normale $\mathcal{N}(\mu,\sigma^2)$, on tire un tenseur aléatoire comme précédemment puis on modifie de la manière suivante : 
```python
t = torch.randn(2,3) * sigma + mu
```

**Remarque :** `sigma` et `mu` peuvent être des tenseurs si les centres et écart-types sont différents pour chaque élément.

## Fonction d'activation sigmoïde

La fonction sigmoïde (ou fonction logistique) est une fonction d'activation en deep learning lorsque l'on souhaite une sortie dans l'intervale $[0,1]$. Cette fonction est appliquée à chaque composante d'un vecteur, comme la fonction ReLU. Elle est définie de la manière suivante :
$$
x \mapsto \frac{1}{1 + e^{-x}} 
$$



La [](#fonction_logistique)[^src_image_sigmoide] donne le graphe de la fonction sigmoïde.

```{figure} img/logistiquef1.png
:label: fonction_logistique
```

En PyTorch, pour ajouter une fonction d'activation sigmoïde dans un réseau de neurones, on utilise la méthode `Sigmoid` de la classe `torch.nn`: 
```{code} python
nn.Sigmoid()
```

[^src_image_sigmoide]: L'image est issue du site [bibmath.net](https://www.bibmath.net/dico/index.php?action=affiche&quoi=./s/sigmoide.html).


## Transférer les images générées sur CPU et les visualiser

Le modèle prédit des images sous forme de tenseurs 3D. Ces tenseurs sont sur le GPU (si la prédiction a été faite sur GPU) donc il faut les transférer vers le CPU avec `cpu()`. On peut les transformer en données NumPy avec `numpy()` afin de pouvoir les afficher avec matplotlib.

**Attention :** Afin de pouvoir convertir un tenseur PyTorch en un tableau multidimensionnel (ndarray) NumPy, il faut que le tenseur ne soit pas utilisé pour le calcul de gradient. Il faut donc créer la copie CPU avec `torch.no_grad`[^detach] : 

[^detach]: ou utiliser `detach()` pour détacher le gradient

```python
with torch.no_grad():
    # images est une copie sur CPU de prédictions qui est sur GPU
    # correspond à un ensemble d'images prédites
    images = predictions.cpu()

for i in range(len(images)):
    # image est la ième d'images
    # comme les images sont stockées sous forme de tenseurs (Profondeur, Hauteur, Largeur),
    # on permute pour avoir un tableau NumPy (Hauteur, Largeur, Profondeur)
    # Cette image pourra ensuite être affichée imshow avec pyplot de matplotlib
    image = images[i].permute(1, 2, 0).numpy()
```

## Fonction de loss : erreur quadratique 

Le terme de reconstruction revient à minimiser l'erreur quadratique $\|x - \mu_\phi(z)\|^2$ entre l'entrée $x$ et sa reconstruction $\mu_\phi(z)$. Pour cela, on utilisera la fonction `mse_loss` définie `torch.nn.functional`. Cette fonction prend en paramètre la prédiction `x_hat` et l'entrée `x`. On fixe le paramètre `reduction` à `"sum"` pour obtenir la somme sur toutes les entrées.


```python
import torch.nn.functional as F
print(F.mse_loss(x_hat, x, reduction="sum"))
```

**Attention :** pour obtenir le terme de reconstruction, il faut diviser par la taille du batch pour obtenir l'erreur quadratique moyenne sur le batch.


## Upsampling : suréchantillonnage au plus proche voisin

Le principe d'un autoencodeur variationnel est de condenser la représentation d'une image (surtout sa hauteur et sa largeur) dans un espace latent. Pour cela, la hauteur et la largeur sont réduites (la profondeur augmente) en utilisant des couches de convolution avec un stride supérieur à 1[^dowsampling_methods]. C'est ce que l'on appelle l'étape d'encodage ou **_downsampling_**.

[^dowsampling_methods]: Il y a d'autres manières pour réduire la hauteur et la largeur d'un tenseur telles que le [max-pooling](#max-pooling).

Une représentation latente est tirée aléatoire et l'image est alors reconstruite avec le décodeur (étape de **upsampling**). Durant cette phase, la hauteur et la largeur doivent être augmentées (la profondeur diminue) afin de retrouver le format de l'image en entrée. Pour cela, on utilisera la couche `upsampling` de Pytorch.

La couche `upsampling` a deux paramètres : `scale_factor` et `mode`. Étant donné un tenseur en entrée, l'upsampling est appliqué séparément sur chaque canal. Il consiste à remplacer une valeur par un carré de valeurs de côté `scale_factor`. Le tenseur en sortie a donc la même profondeur mais ses hauteur et largeur sont multipliées par `scale_factor`.
Le paramètre `mode` indique comment sont attribuées les valeurs dans le carré. Si ce mode est égal à `"nearest"`, alors toutes les valeurs du carré sont remplies avec la valeur associée dans le tenseur en entrée. La [](#fig_upsampling) [^src_img_upsampling] illustre l'upsampling.

[^src_img_upsampling]: Cette figure provient de ce [billet](https://medium.com/@syed_hasan/autoencoders-theory-pytorch-implementation-a2e72f6f7cb7).

:::{figure} img/upsampling.webp
:label:fig_upsampling
Exemple d'unsampling sur un canal avec un agrandissement (`scale_factor`) de 2 pour un canal et la méthode du plus proche voisin (`mode = "nearest"`). Les hauteurs et largeurs sont donc doublées par rapport à l'entrée.
:::


