# Rapport — Détection de contenu généré par IA

## 0. Métadonnées
- Notebook : `ai_text_detection.ipynb`, 46 cellules (32 code, 14 markdown).
- Versions (cellule 4) : transformers 4.57.6, huggingface_hub 0.36.2, TensorFlow 2.21.0 ; `tf-keras` via la cellule 3.
- Matériel (cellule 5) : GPU détecté (`/physical_device:GPU:0`), modèle non imprimé.
- Dataset (cellule 7) : `artem9k/ai-text-detection-pile`.
- Artefact (cellule 40) : modèle poussé sur `Elmahdi/ai-text-detector` (Hub), pas dans `./ai_text_detector/`.

## 1. Résumé exécutif
- Pipeline complet sous TensorFlow 2.21.0 avec GPU.
- 1 392 522 lignes brutes réduites à 1 500 textes équilibrés (750/750).
- Baseline TF-IDF + LinearSVC : `C=10`, F1 CV 0,8360, F1 test 0,8772.
- DistilBERT (66,9 M paramètres), 3 epochs : F1 test 0,8743 ; `EarlyStopping` non déclenché.
- Écart in-domain : 0,0029 en faveur de la baseline ; le transformer ne gagne pas.
- OOD (400 textes, même source) : DistilBERT 0,8696 contre 0,8380.
- Robustesse cross-modèle non prouvée : l'OOD reste mono-source.

## 2. Problématique et objectifs
La détection IA subit un décalage de distribution : un détecteur peut apprendre des artefacts propres à un générateur plutôt qu'un signal universel. Le watermarking est fort mais exige un générateur coopératif et résiste mal à la paraphrase ou à l'édition humaine. Le projet compare une baseline TF-IDF + LinearSVC et un DistilBERT fine-tuné, in-domain puis sur un générateur non vu ; ce second point reste limité par le protocole OOD (§3 et §7).

## 3. Jeu de données
Le code charge `artem9k/ai-text-detection-pile` (cellule 7), non HC3.

| Élément | Valeur |
|---|---|
| Lignes brutes | 1 392 522 (1 028 146 humains / 364 376 IA) |
| Échantillon équilibré | 1 500 (750 humains / 750 IA) |
| Sources IA | une seule : `ai` |
| Train / Val / Test | 770 / 165 / 165 |
| OOD final utilisé | 400 (200 IA / 200 humains), même source |
| OOD externe construit, non utilisé | 600 (300 `alt_llm` / 300 humains), `dmitva/human_ai_generated_text` |

La cellule 13 construit un OOD externe de 600 lignes, mais la cellule 14 réaffecte `ood_test` à 400 lignes de même source, retirées du jeu principal ; les splits et le §6 utilisent ces 400 lignes, jamais le set externe : limite expérimentale majeure. L'EDA (cellule 17) donne une médiane IA de 297 mots contre 190, mais une moyenne humaine supérieure (389 contre 381) et plus dispersée (écart-type 514 contre 301) : indice partiel.

## 4. Baseline — TF-IDF + LinearSVC
### 4.1 Principe
**TF-IDF** pondère un terme par sa fréquence locale (TF) et sa rareté globale (IDF) ; `ngram_range=(1,2)` ajoute les bigrammes, `sublinear_tf=True` compresse les comptes via un logarithme, et `max_features=20000` garde les 20 000 n-grammes les plus informatifs. **LinearSVC** est un SVM linéaire qui maximise la marge entre classes ; `C` règle le compromis marge/erreur, testé sur `{0.1, 1, 10}`. Cette baseline est rapide et interprétable, mais ignore l'ordre des mots et la sémantique du style.

### 4.2 Résultats
La grille retient `C=10` avec un F1 de validation croisée de 0,8360 (cellule 20).

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LinearSVC | 0,8727 | 0,8427 | 0,9146 | 0,8772 |

Le rapport (cellule 21) donne 14 faux positifs et 7 faux négatifs (classe 0 : rappel 0,8313 ; classe 1 : rappel 0,9146) ; la matrice (cellule 23) est une figure sans valeurs imprimées.

> ⚠️ métrique non capturée dans le notebook : les valeurs de la learning curve ne sont pas imprimées ; seule la figure de la cellule 22 existe. Pour savoir si le F1 plafonne à N≈___, ré-exécuter la cellule 22 en affichant `train_sizes` et `val_mean`.

## 5. Modèle affiné — DistilBERT + TensorFlow
### 5.1 Principe
**DistilBERT** est une version distillée de BERT : 6 couches, environ 40 % de paramètres en moins, 97 % des performances GLUE et 60 % plus rapide, compatible avec le T4. Le fine-tuning capture le style contextuel (transitions, hedging, ponctuation, co-occurrences) que les n-grammes ignorent, mais peut mémoriser un générateur. `TFAutoModelForSequenceClassification` (`num_labels=2`) passe l'état `[CLS]` dans une couche dense, produisant deux logits puis un softmax.

La recette est standard : `max_length=256`, `batch=16`, `AdamW(lr=2e-5, weight_decay=0.01)`, `SparseCategoricalCrossentropy(from_logits=True)`, `EarlyStopping(patience=2)`. Le taux `2e-5` évite l'oubli catastrophique. Le notebook épingle `transformers<5.0` et `tf-keras` (cellule 3) car Transformers v5 a supprimé le backend TF et TF 2.21 utilise Keras 3 alors que Transformers 4.x est en Keras 2.

### 5.2 Résultats
Le modèle (66 955 010 paramètres, cellule 25) est entraîné ainsi (cellule 27) :

| Epoch | Train loss | Val loss | Train acc | Val acc |
|---|---:|---:|---:|---:|
| 1 | 0,5366 | 0,3537 | 0,7403 | 0,8485 |
| 2 | 0,2445 | 0,2571 | 0,9078 | 0,8970 |
| 3 | 0,1273 | 0,1601 | 0,9558 | 0,9394 |

`EarlyStopping` n'a pas été déclenché : la `val_loss` baisse à chaque epoch ; le meilleur poids est l'epoch 3 (`restore_best_weights=True`). L'écart train/validation reste modéré (0,9558 contre 0,9394), avec un léger surapprentissage.

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| DistilBERT (TF) | 0,8727 | 0,8588 | 0,8902 | 0,8743 |

Le rapport (cellule 29) donne 12 faux positifs et 9 faux négatifs (d'après les rappels par classe) ; la matrice (cellule 30) est une figure.

## 6. Comparaison Baseline vs DistilBERT
| Modèle | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LinearSVC | 0,8727 | 0,8427 | 0,9146 | 0,8772 |
| DistilBERT (TF) | 0,8727 | 0,8588 | 0,8902 | 0,8743 |

- DistilBERT perd 0,0029 point de F1 (0,8743 contre 0,8772) à accuracy égale : le gain de calcul n'est pas justifié in-domain.
- La baseline a un meilleur rappel (0,9146 contre 0,8902) et rate moins d'IA (7 FN contre 9), mais flagge plus d'humains (14 FP contre 12) ; DistilBERT est plus précis et prudent.
- La baseline échoue sur des textes formels ou journalistiques ; DistilBERT sur le créatif, le wiki de jeu ou le bruit multilingue (§8). Sur l'OOD, DistilBERT reprend l'avantage (0,8696 contre 0,8380), avec la réserve du §7.

## 7. Robustesse cross-modèle (§6 of notebook)
L'OOD final contient 400 textes : 200 IA de la même source `ai`, tenus à l'écart de l'entraînement, et 200 humains (cellules 14 et 15). Aucun générateur différent n'est présent : ce n'est pas un test cross-modèle. Le set externe `dmitva` de 600 lignes (cellule 13) a été écrasé par la cellule 14 et n'a jamais servi.

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LinearSVC (OOD) | 0,8250 | 0,7802 | 0,9050 | 0,8380 |
| DistilBERT (OOD) | 0,8650 | 0,8411 | 0,9000 | 0,8696 |

La chute est de 3,9 points de F1 pour la baseline (0,8772 → 0,8380) et de 0,5 point pour DistilBERT (0,8743 → 0,8696) ; le rapport OOD (cellule 34) confirme 0,8601 pour les humains et 0,8696 pour les IA. C'est une stabilité de même source, pas une invariance cross-modèle ; pour tester GPT-4 ou Claude, ré-exécuter la cellule 13 sans la 14.

## 8. Analyse d'erreurs (§7 of notebook)
Deux faux positifs (humains prédits IA), cellule 37 :
- **Bernice King / mariage égalitaire**, probabilité IA 0,964, 228 mots : style journalistique formel, citations et transitions neutres.
- **Lapins de Stockholm**, probabilité IA 0,957, 429 mots : dépêche factuelle au passif, chiffres et tournures institutionnelles.

Deux faux négatifs (IA prédites humains) :
- **UESPWiki / Elder Scrolls**, probabilité IA 0,056, 262 mots : wiki de fiction, dialogue in-universe et entités très spécifiques.
- **Texte multilingue bruité** (« Para una étodo… »), probabilité IA 0,082, 119 mots : caractères corrompus interprétés comme des traces humaines.

En production, un faux positif est coûteux en académique : accuser un étudiant sur un score de 0,964 est inacceptable sans preuve humaine. Un faux négatif coûte surtout en détection de plagiat ; le seuil doit donc être choisi selon l'usage.

## 9. Limites et pistes d'amélioration
- **Taille** : 1 500 textes, dont 770 pour l'entraînement ; les écarts de 0,3 point ne sont pas significatifs.
- **Mono-générateur** : une seule source `ai` et un OOD final de même source ; le set externe de 600 lignes n'a pas été évalué à cause de l'ordre des cellules 13 et 14.
- **Style seul** : pas de watermarking ; perplexité, burstiness, entropie et diversité lexicale complémenteraient utilement le signal, surtout sur les faux négatifs créatifs.
- **Explicabilité et calibration** : LIME ou attention rollout justifieraient un faux positif ; temperature scaling et seuil coût-sensible amélioreraient l'usage réel.
- **Fragilité technique** : le pin `transformers<5.0` et le shim `tf-keras` devront être réévalués à chaque montée de version.

## 10. Conclusion
Le projet a construit une chaîne complète, avec une baseline compétitive et un DistilBERT fine-tuné sous TensorFlow. In-domain, la baseline devance DistilBERT de 0,0029 point de F1 (0,8772 contre 0,8743) : le gain du transformer n'est pas démontré sur ce volume. Sur l'OOD, DistilBERT atteint 0,8696 contre 0,8380, mais cet OOD reste mono-source ; la généralisation à un autre générateur n'est pas prouvée. Verdict : la détection par style est un signal utile, pas encore une solution de production autonome.

## 11. Annexe — Comment répondre aux questions du jury (defense prep)
**Pourquoi TF-IDF comme baseline ?**  
Rapide, interprétable et solide sur des vecteurs creux, sans GPU. Son F1 test de 0,8772 (cellule 21) rend le gain du transformer difficile à revendiquer.

**Pourquoi DistilBERT et pas BERT-base ou RoBERTa ?**  
40 % de paramètres en moins et plus rapide, pour des performances GLUE proches, donc compatible avec le T4 ; il fait 66,9 M paramètres (cellule 25).

**Comment expliquez-vous la chute de F1 en cross-modèle ?**  
L'OOD est de même source et DistilBERT n'y perd que 0,5 point (cellule 34). La baseline perd 3,9 points sur ce même OOD, signe de sensibilité au décalage.

**Le modèle généralise-t-il à GPT-4 ou Claude ?**  
Aucune preuve : le set externe `dmitva` de 600 lignes (cellule 13) a été écrasé par la cellule 14. Relancer la cellule 13 sans la 14 et réévaluer.

**Quelle différence entre watermarking et détection par style ?**  
Le watermarking insère un signal vérifiable mais exige un générateur coopératif et résiste mal à la paraphrase. La détection par style est post-hoc et probabiliste ; notre modèle n'utilise que le style (cellules 25 à 30).

**Comment géreriez-vous un faux positif en production ?**  
Pas de sanction automatique : un humain examine, surtout à 0,964 (cellule 37). Il faut calibrer le seuil et prévoir un appel.

**Votre jeu de données est-il équilibré ?**  
Oui, 750/750 après sous-échantillonnage (cellule 8), avec des splits stratifiés 385/385, 83/82 et 83/82 (cellule 15). Mais une seule source IA est présente.

**Peut-on contourner votre détecteur ?**  
Oui : paraphrase, traduction, édition humaine ou prompting adversarial cassent les indices appris. Les faux négatifs de la cellule 37 montrent déjà que des textes atypiques passent.
