# MediTrust : un pipeline d'IA médicale de confiance

Prototype de recherche sur **PathMNIST** (histologie colorectale, 9 classes de tissus) qui soumet un seul modèle de diagnostic (Vision Transformer) à quatre exigences que l'on traite d'ordinaire séparément.

| Exigence | Question | Technique |
|---|---|---|
| Confidentialité (partielle) | Peut-on entraîner sans mettre les images en commun ? | Apprentissage fédéré (FedAvg écrit à la main) |
| Fiabilité | Le modèle sait-il quand il doute ? | Calibration, seuil « à vérifier par un médecin » |
| Robustesse | Une perturbation invisible change-t-elle le diagnostic ? | Attaques FGSM et PGD-10, entraînement adversarial |
| Frugalité | Peut-il tourner sur du matériel modeste ? | Quantification INT8 |

S'y ajoutent l'explicabilité (attention rollout), l'apprentissage continu (EWC) et une interface Gradio. Le modèle fédéré est le **tronc commun** : chaque expérience en dérive.

> **Avertissement.** Ce dépôt est un prototype de recherche. Il ne constitue pas un outil de diagnostic médical (voir la section « Limites »).

Cadre : projet de cours. Équipe, encadrant et établissement : **[à compléter]**.

---

## 1. Thèmes couverts

| Thème | Où | Comparaison réalisée |
|---|---|---|
| T1 Attention / transformers | `src/explain.py` | cartes d'attention (rollout), modèle standard vs adversarial |
| T4 Vision Transformers | `src/train.py` | ResNet18 vs DeiT-Tiny |
| T9 XAI et calibration | `src/calibrate.py` | ECE avant/après temperature scaling, risque-couverture |
| T10 Apprentissage fédéré | `src/federated.py` | centralisé vs fédéré IID vs fédéré non-IID (3 graines) |
| T11 ML adversarial | `src/fgsm.py`, `src/pgd.py`, `--adv_eps` | modèle standard vs entraînement adversarial |
| T12 IA frugale / Edge | `src/quantize.py` | FP32 vs INT8 |
| T13 Apprentissage continu | `src/continual.py` | fine-tuning naïf vs EWC |

## 2. Données et modèles

- **PathMNIST** (MedMNIST v2/v3, https://medmnist.com) : 89 996 images d'entraînement, 10 004 de validation, 7 180 de test. Téléchargées en 64×64, agrandies à 224×224 à la volée (exigence du ViT pré-entraîné), normalisées à moyenne 0,5 et écart-type 0,5.
- Le jeu de test provient d'une **autre cohorte clinique** que l'entraînement : il mesure aussi la robustesse au décalage de domaine (validation ≈ 0,99, test ≈ 0,94 à 0,97).
- **DeiT-Tiny** (≈ 5,7 M de paramètres, pré-entraîné ImageNet, `timm`) comme modèle principal ; **ResNet18** (≈ 11,7 M) comme baseline.

## 3. Structure du dépôt

```
meditrust/
├── app.py                 interface Gradio
├── find_cases.py          cherche des erreurs et des cas « à vérifier » dans le test
├── check_examples.py      prédictions sur les images de examples/
├── requirements.txt
├── src/
│   ├── data.py            chargement de PathMNIST
│   ├── train.py           entraînement centralisé (cnn, vit)
│   ├── federated.py       FedAvg, découpage Dirichlet, entraînement adversarial, graines
│   ├── aggregate.py       moyenne ± écart-type sur les graines
│   ├── calibrate.py       ECE, temperature scaling, fiabilité, risque-couverture
│   ├── fgsm.py  pgd.py    attaques
│   ├── quantize.py        quantification INT8 dynamique
│   ├── explain.py         attention rollout
│   ├── confusion.py       matrice de confusion sur le test complet
│   └── continual.py       EWC
├── results/               JSON et graphiques de toutes les expériences
├── examples/              images de démonstration
├── checkpoints/           non versionné (poids des modèles)
└── data/                  non versionné (PathMNIST, ≈ 1 Go)
```

## 4. Installation (Windows, CMD)

```bat
git clone https://github.com/elhathatefatine-rgb/meditrust.git
cd meditrust
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
mkdir data checkpoints
```

Sous Linux ou Colab : `mkdir -p data checkpoints results`. Le premier appel télécharge PathMNIST (≈ 1 Go). Un GPU est nécessaire pour les entraînements (Colab T4) ; l'interface, la quantification et la matrice de confusion tournent sur CPU. Les poids (`checkpoints/`) ne sont pas versionnés : régénérez-les avec les commandes ci-dessous.

## 5. Reproduire les expériences

Toutes les commandes se lancent depuis la racine du dépôt.

```bat
:: 1. CNN vs ViT (5 époques, environ 26 et 30 min sur T4)
python -m src.train cnn
python -m src.train vit

:: 2. Fédéré : centralisé, IID, non-IID (environ 12 min chacun sur T4) ; graines 0, 1, 2
python -m src.federated --clients 1
python -m src.federated --clients 5 --alpha 100
python -m src.federated --clients 5 --alpha 0.5
python -m src.federated --clients 1 --seed 1
python -m src.federated --clients 5 --alpha 100 --seed 1
python -m src.federated --clients 5 --alpha 0.5 --seed 1
python -m src.federated --clients 1 --seed 2
python -m src.federated --clients 5 --alpha 100 --seed 2
python -m src.federated --clients 5 --alpha 0.5 --seed 2
python -m src.aggregate

:: 3. Calibration
python -m src.calibrate checkpoints/fed_k5_a0.5.pt

:: 4. Attaques sur le modèle fédéré non-IID
python -m src.fgsm checkpoints/fed_k5_a0.5.pt
python -m src.pgd checkpoints/fed_k5_a0.5.pt

:: 5. Entraînement adversarial (environ 28 min sur T4), puis mêmes attaques
python -m src.federated --clients 5 --alpha 0.5 --adv_eps 2
python -m src.fgsm checkpoints/fed_k5_a0.5_adv2.pt
python -m src.pgd checkpoints/fed_k5_a0.5_adv2.pt

:: 6. Quantification INT8 (CPU)
python -m src.quantize checkpoints/fed_k5_a0.5.pt
python -m src.quantize checkpoints/fed_k5_a0.5_adv2.pt

:: 7. Explicabilité et analyse d'erreurs
python -m src.explain checkpoints/fed_k5_a0.5.pt
python -m src.confusion checkpoints/fed_k5_a0.5.pt
python -m src.confusion checkpoints/fed_k5_a0.5_adv2.pt

:: 8. Apprentissage continu (EWC)
python -m src.continual checkpoints/fed_k5_a0.5.pt
```

**Interface** (poids `fed_k5_a0.5.pt` et `fed_k5_a0.5_adv2.pt` requis dans `checkpoints/`) :

```bat
python app.py
```

puis ouvrir http://127.0.0.1:7860 : dépôt d'une image, choix du modèle (standard ou renforcé), seuil de confiance réglable ; sorties : trois meilleures classes avec probabilités, carte d'attention, statut « à vérifier par un médecin » si la confiance est sous le seuil, temps d'inférence FP32 et INT8.

## 6. Protocole

- Optimiseur AdamW (weight decay 1e-2), batch 64. Centralisé : lr 3e-4, 5 époques, checkpoint choisi sur la validation. Fédéré : lr 1e-4, 8 rounds, 1 époque locale, 5 clients, 20 000 images (budget Colab).
- Découpage non-IID par loi de Dirichlet (α=100 ≈ IID ; α=0,5 = déséquilibre marqué). FedAvg : moyenne des poids pondérée par la taille de chaque client.
- Le test n'est utilisé que pour la mesure finale. Les attaques et la quantification sont mesurées sur des sous-ensembles à graine fixe (2 000, 1 000 et 2 000 images).
- Attaques : ε en unités de 1/255 sur l'échelle pixel [0,1], appliquées à l'image agrandie à 224×224. PGD-10 : pas 2,5ε/10, départ aléatoire. Entraînement adversarial : FGSM avec départ aléatoire (ε=2/255), moitié d'exemples propres et moitié d'exemples adversariaux dans chaque batch.

## 7. Résultats

### 7.1 CNN contre ViT (test complet, 5 époques, 1 graine)

| Modèle | Paramètres | Accuracy | F1 macro | AUROC |
|---|---|---|---|---|
| ResNet18 | ≈ 11,7 M | 0,9343 | 0,9048 | 0,9947 |
| DeiT-Tiny | ≈ 5,7 M | 0,9468 | 0,9274 | 0,9978 |

### 7.2 Centralisé, fédéré IID, fédéré non-IID (test complet, moyenne ± écart-type sur 3 graines)

| Configuration | Accuracy | F1 macro | AUROC |
|---|---|---|---|
| Centralisé (20 000 images, 8 époques) | 0,9393 ± 0,0045 | 0,9172 ± 0,0118 | 0,9949 ± 0,0015 |
| Fédéré IID (α=100) | **0,9651 ± 0,0043** | **0,9496 ± 0,0062** | 0,9978 ± 0,0002 |
| Fédéré non-IID (α=0,5) | 0,9565 ± 0,0027 | 0,9391 ± 0,0037 | 0,9975 ± 0,0001 |

Accuracy par graine (0, 1, 2) : centralisé 0,9344 / 0,9432 / 0,9403 ; IID 0,9681 / 0,9602 / 0,9670 ; non-IID 0,9589 / 0,9536 / 0,9568.

Le fédéré dépasse le centralisé sur chaque graine, et le non-IID coûte environ 0,9 point face à l'IID. Ce résultat **n'établit pas** une supériorité du fédéré : le jeu de test provient d'un autre centre clinique, le moyennage a un effet régularisant, et l'optimisation centralisée est plus instable (la validation fluctue d'un round à l'autre). Un contrôle centralisé (3 graines) montre qu'une partie de l'écart tient à l'optimisation : avec lr 3e-5, le centralisé passe de 0,9393 ± 0,0045 à **0,9512 ± 0,0070**, ce qui ramène l'écart à 0,5 point du non-IID et 1,4 point de l'IID. Avec 63 pas par round au lieu de l'époque complète, il atteint 0,9427 ± 0,0200 (variance trop grande pour conclure). La validation est d'environ 0,98 pour le centralisé (lr 1e-4 ou 3e-5) et le fédéré, alors que le test (autre cohorte) va de 0,93 à 0,97. Les JSON des runs de contrôle ont été recopiés du journal Colab (originaux non sauvegardés). Ces explications restent des hypothèses : un seul taux plus faible a été essayé.

### 7.3 Calibration (modèle fédéré non-IID)

| | ECE avant | ECE après (T=0,97) | NLL avant | NLL après |
|---|---|---|---|---|
| Validation | 0,0035 | 0,0039 | 0,0716 | 0,0715 |
| Test | 0,0114 | 0,0126 | 0,1252 | 0,1260 |

Le modèle est déjà bien calibré : le temperature scaling n'apporte aucun gain. La courbe risque-couverture (`results/calibration_fed_k5_a0.5.png`) montre l'utilité de la confiance comme signal de rejet : l'erreur passe d'environ 4 % (toutes les images acceptées) à environ 0,7 % si l'on s'abstient sur les 20 % de prédictions les moins sûres (lecture graphique approximative).

### 7.4 Robustesse aux attaques

Accuracy de test complète : standard 0,9589 (F1 0,9433, AUROC 0,9976) ; adversarial 0,9423 (F1 0,9201, AUROC 0,9962).

| ε (en /255) | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Standard, FGSM (2 000 images) | 0,965 | 0,507 | 0,408 | 0,319 | 0,246 |
| Adversarial, FGSM (2 000 images) | 0,9405 | 0,820 | 0,867 | 0,636 | 0,453 |
| Standard, **PGD-10** (1 000 images) | | 0,122 | 0,013 | 0,001 | |
| Adversarial, **PGD-10** (1 000 images) | | 0,563 | 0,417 | 0,258 | |

Un changement invisible d'un niveau de gris suffit à effondrer le modèle standard. L'entraînement adversarial apporte un gain réel (PGD-10 à 2/255 : 0,013 → 0,417) au prix d'environ 1,7 point d'accuracy propre. **FGSM surestimait la robustesse du modèle renforcé** (0,867 contre 0,417 à 2/255, courbe FGSM non monotone, signe de masquage de gradient), d'où l'ajout de PGD.

### 7.5 Quantification INT8 dynamique (CPU Colab, 2 000 images)

| Modèle | Précision | Taille | Latence médiane (1 image) | Accuracy |
|---|---|---|---|---|
| Standard | FP32 | 22,2 Mo | 33,0 ms | 0,9650 |
| Standard | INT8 | 6,3 Mo | 34,5 ms | 0,9635 |
| Adversarial | FP32 | 22,2 Mo | 32,9 ms | 0,9405 |
| Adversarial | INT8 | 6,3 Mo | 45,3 ms | 0,9410 |

Taille divisée par 3,5 sans perte d'accuracy mesurable, mais **aucun gain de latence** sur ce CPU (machine partagée, DeiT-Tiny très petit, seules les couches `Linear` sont quantifiées). Latence : médiane de 7 répétitions de 30 inférences. `torch.ao.quantization` est déprécié (suppression annoncée dans PyTorch 2.10) ; consigner la version de `torch` utilisée.

### 7.6 Apprentissage continu (EWC, 2 000 images de test)

Le « nouvel hôpital » B est simulé par un échange des canaux R et B (proxy grossier d'une autre coloration). Le modèle de départ est le fédéré non-IID.

| Configuration | Accuracy hôpital A | Accuracy hôpital B | Moyenne |
|---|---|---|---|
| Avant adaptation | 0,964 | 0,656 | 0,810 |
| Fine-tuning naïf (λ=0) | 0,939 | 0,935 | 0,937 |
| EWC λ=1 | 0,959 | 0,915 | 0,937 |
| EWC λ=10 | 0,967 | 0,9015 | 0,934 |
| EWC λ=100 | 0,966 | 0,854 | 0,910 |
| EWC λ=1000 | 0,964 | 0,7725 | 0,868 |

EWC supprime l'oubli (λ=10) mais au prix de l'adaptation : compromis stabilité/plasticité, sans gain sur la moyenne. Les valeurs de `results/continual.json` ont été recopiées du journal d'exécution Colab (le fichier d'origine avait été perdu à une réinitialisation de session).

### 7.7 Analyse des erreurs (test complet, 7 180 images)

| Classe | Rappel standard | Rappel adversarial |
|---|---|---|
| adipose | 0,998 | 0,999 |
| background | 1,000 | 1,000 |
| debris | 0,991 | 0,935 |
| lymphocytes | 0,994 | 0,997 |
| mucus | 0,985 | 0,948 |
| smooth muscle | 0,909 | 0,775 |
| normal colon mucosa | 0,973 | 0,989 |
| cancer-associated stroma | 0,784 | 0,786 |
| colorectal adenocarcinoma epithelium | 0,916 | 0,916 |

- Les erreurs se concentrent sur **stroma ↔ muscle lisse** (124 des 295 erreurs du modèle standard, soit 42 %) et sur l'adénocarcinome.
- **Point de sécurité** : sur 1 233 adénocarcinomes, 41 sont prédits « muqueuse normale » (standard), dont **25 avec une confiance ≥ 0,9** que le seuil ne rattrape pas. Pour le modèle adversarial : 36, dont 11 confiants. La baisse des erreurs confiantes tient en grande partie à un modèle moins sûr de lui, non à moins d'erreurs (41 → 36).
- Sur les 1 500 premières images du test (modèle standard, seuil 0,9) : 65 erreurs dont 39 sous le seuil ; en n'acceptant que les prédictions confiantes, l'erreur passe de 4,3 % à 1,9 % au prix de 8,7 % d'images envoyées au médecin, dont 70 % étaient pourtant justes (`find_cases.py`).

### 7.8 Explicabilité

Les cartes d'attention rollout (`results/attention_*.png`) sont **diffuses, avec des pics sur les bords**. Les images PathMNIST étant des patchs de texture 64×64 dont la classe est définie par le tissu entier, une attention diffuse est cohérente, mais ces cartes ne prouvent pas que le modèle « regarde la lésion » : l'attention n'est pas une explication causale.

## 8. Limites

- **Une seule graine** pour toutes les expériences sauf la comparaison centralisé/fédéré (3 graines). Les écarts de l'ordre du point sont des indices, pas des preuves.
- **Décalage de domaine** : le test provient d'un autre centre ; l'accuracy de test mélange qualité d'apprentissage et robustesse à ce décalage.
- **Robustesse** : mesurée face à FGSM et PGD-10, sans AutoAttack ni garantie certifiée ; les attaques ne portent que sur les modèles FP32.
- **INT8** : aucune accélération mesurée sur le CPU de Colab ; robustesse du modèle quantifié non évaluée (pas de gradient en quantification dynamique).
- **EWC** : coloration de l'hôpital B simulée grossièrement ; pas de comparaison avec un rejeu de données.
- **Fédéré simulé** sur une seule machine, 20 000 images, sans communication réelle ni confidentialité différentielle. Les « hôpitaux » sont des découpages de Dirichlet d'un seul jeu de données. FedAvg évite de mettre les images en commun mais ne protège pas contre l'inversion de gradients : la confidentialité n'est que partielle.
- **Explicabilité** : attention rollout, sans méthode basée sur les gradients.
- **Sécurité clinique** : 40 % des erreurs, et 61 % des adénocarcinomes pris pour de la muqueuse normale, passent avec une confiance élevée. Le seuil de confiance ne suffit pas ; ne pas utiliser ce prototype pour du dépistage ou du diagnostic.

## 9. Historique de reproductibilité

Entraînements exécutés sur Google Colab (GPU T4) ; analyses locales (CPU, Windows). Graine par défaut : 0 (`--seed`). Versions des paquets dans `requirements.txt`.

## Licence et crédits

Données : MedMNIST (https://medmnist.com), PathMNIST dérivé de NCT-CRC-HE-100K et CRC-VAL-HE-7K (Kather et al.). Modèles pré-entraînés : `timm` (resnet18, deit_tiny_patch16_224). Licence du code : **[à choisir]**.
