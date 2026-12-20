# CNN de zéro vs transfert d'apprentissage (Animals-10)
Khady Cissé, Master IA

## Objectif
Comparer un CNN entraîné de zéro et un ResNet-18 préentraîné sur 10 classes.

## Environnement
Google Colab, GPU Tesla T4, Python 3.13.18. Versions : voir requirements.txt.

## Données
Animals-10 (Kaggle, alessiocorrado99/animals10), téléchargé avec KaggleHub le 12/12/2026.
Version : Version 2 (614,35 Mo). 26 179 images, un dossier par classe (raw-img/).
Aucune image illisible, aucun doublon exact, aucune exclusion.
Étiquettes fausses observées et conservées : un chien classé « Écureuil », un rhinocéros classé « Éléphant », des chevaux classés « Vache ».

## Protocole
Split stratifié 70/15/15, graine 42 (artifacts/split.csv). Images 224x224,
batch 32, 10 époques maximum, arrêt anticipé (patience 3), ReduceLROnPlateau.
Augmentation sur le train seulement. Graines, modèle et optimiseur
réinitialisés à chaque essai.

## Modèles
- A : 4 blocs Conv-BatchNorm-ReLU-MaxPool (32 à 256 filtres), Dropout 0,4.
  BatchNorm après chaque convolution pour stabiliser l'apprentissage ;
  Dropout avant la couche finale pour limiter le surapprentissage.
- B : ResNet-18 (IMAGENET1K_V1), base gelée, BatchNorm en mode eval pour
  garder les statistiques ImageNet ; tête Dropout 0,3 + Linear(512, 10) entraînée.

## Lancer les 4 expériences
Ouvrir notebook.ipynb, choisir un GPU, puis exécuter les cellules dans l'ordre.
A1, B1 : SGD (lr 0,01, momentum 0,9). A2, B2 : Adam (lr 0,001).

## Sélection, rechargement et évaluation
Meilleur checkpoint selon le F1 macro de validation (A2 et B2 retenus).
Les checkpoints restent sur Drive (cnn-animals10/checkpoints) et sont régénérés
en relançant les entraînements. La cellule du test final les recharge et les évalue.

## Résultats
| Modèle | F1 validation | F1 test | Accuracy test |
|---|---|---|---|
| A1 | 0,602 | - | - |
| A2 | 0,628 | 0,638 | 0,667 |
| B1 | 0,955 | - | - |
| B2 | 0,960 | 0,953 | 0,958 |

Analyse détaillée dans le notebook, figures et tableaux dans results/.
Le transfert converge plus vite et est bien meilleur ; Adam fait un peu mieux que SGD.

## Limites et pistes
Une seule graine, un learning rate par optimiseur. Répéter les essais, entraîner
le CNN plus longtemps, faire du fine-tuning, nettoyer les étiquettes.

## Vidéo
Lien : https://app.visla.us/clip/1584388938720674293
