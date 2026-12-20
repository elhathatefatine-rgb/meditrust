# Fiche projet : MediTrust

## Titre
MediTrust : un pipeline d'IA médicale de confiance (apprentissage fédéré, calibration, robustesse adversariale, quantification et apprentissage continu)

## Problématique
Un modèle d'IA médicale doit répondre à quatre exigences que l'on traite d'ordinaire séparément :
- **Confidentialité** : entraîner sans mettre les images des hôpitaux en commun. Limite : FedAvg seul ne donne pas de garantie formelle (pas de confidentialité différentielle) ; les hôpitaux sont simulés par un découpage d'un seul jeu de données.
- **Fiabilité** : savoir quand le modèle doute (calibration, risque-couverture, statut « à vérifier par un médecin »). La calibration est mesurée, sans gain garanti.
- **Robustesse** : une perturbation minime ne doit pas changer le diagnostic (FGSM, PGD-10, entraînement adversarial).
- **Frugalité** : tourner sur du matériel modeste (quantification INT8 dynamique ; gain de taille démontré, gain de latence non garanti).

Un seul modèle (DeiT-Tiny pré-entraîné) est construit puis soumis à ces exigences, de l'entraînement au déploiement.

## Rôle des thèmes
| Thème | Rôle | Résultat mesuré |
|---|---|---|
| T4 Vision Transformers | modèle principal contre baseline ResNet18 | accuracy, F1, AUROC |
| T10 Apprentissage fédéré | 5 clients simulés, FedAvg écrit à la main, IID contre non-IID (Dirichlet), 3 graines, même budget de données que le centralisé | écart centralisé / IID / non-IID |
| T9 XAI et calibration | ECE, temperature scaling, courbe risque-couverture | ECE avant/après, taux d'erreur selon la couverture |
| T11 ML adversarial | FGSM puis PGD-10 (FGSM seul surestime la robustesse), entraînement adversarial fédéré | accuracy en fonction de ε |
| T12 IA frugale / Edge | quantification INT8 dynamique PyTorch | taille, latence, accuracy |
| T1 Attention | attention rollout (adapté au ViT, contrairement à Grad-CAM) | cartes, avec leurs limites d'interprétation |
| T13 Apprentissage continu | nouvel hôpital = décalage de domaine ; fine-tuning naïf contre EWC | oubli sur l'hôpital A, adaptation sur B |

## Données
PathMNIST (MedMNIST v2/v3, https://medmnist.com) : histologie colorectale, 9 classes. Le test provient d'une autre cohorte clinique que l'entraînement, ce qui mesure aussi la robustesse au décalage de domaine.

## Expériences comparatives
1. CNN contre ViT en centralisé.
2. Centralisé contre fédéré IID contre fédéré non-IID (3 graines).
3. Avant contre après temperature scaling (ECE, NLL).
4. Modèle standard contre adversarial (accuracy en fonction de ε, FGSM et PGD-10).
5. FP32 contre INT8 (taille, latence, accuracy).
6. Fine-tuning naïf contre EWC (oubli).

## Interface
Application Gradio : image déposée, trois meilleures classes avec probabilités, carte d'attention, statut « à vérifier par un médecin » sous un seuil de confiance réglable, temps d'inférence FP32 et INT8.

## Avertissement
Prototype de recherche, non utilisable pour le dépistage ni le diagnostic.
