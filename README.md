# 🧬 UMLS Anonymisation & Clinical Term Analysis SPAcy Toolkit

> **Auteur :** Aziz BEN AMMAR  
> **Année :** 2025  
> **Projet réalisé dans le cadre d’un stage en NLP biomédical au CHU de Strasbourg sous direction du DR.Fabacher Thibaut**  
> *Extraction, anonymisation et analyse de textes cliniques à partir du vocabulaire UMLS.*

---

## 🚀 Description du projet

Ce projet regroupe un ensemble d’outils Python destinés à :
- **extraire des entités médicales UMLS** dans des documents textuels (via Aho–Corasick),
- **préparer et découper les textes** en séquences de différentes longueurs,
- **mesurer la densité de terminologie clinique** dans ces séquences,
- et **visualiser les résultats** pour évaluer le risque d’exposition d’informations sensibles.

L’objectif final est d’étudier **le lien entre la longueur des séquences** et **le niveau d’information clinique**, afin d’optimiser les stratégies d’anonymisation.

---

## 🧱 Structure du projet

```
UMLS_Anonymisation/
│
├── src/                         # Code source
│   ├── Cleaner.py               # Filtrage MRCONSO.RRF (anglais/français)
│   ├── Extractor.py             # Extraction des entités UMLS (Aho–Corasick)
│   ├── Extracteur_Final.py      # Variante orientée local avec logging et filtrage
│   ├── exploration.py           # Analyse exploratoire (fréquences, doublons)
│   ├── Duplicate_remover.py     # Suppression des doublons d’entités
│   ├── sequencer.py             # Génération de séquences textuelles (fenêtre glissante)
│   ├── Merger_counter.py        # Fusion séquences ↔ termes et comptage
│   ├── Compteur.py              # Analyse de densité et risque d’exposition
│   └── Graph.py                 # Visualisations (courbes, boxplots)
│
├── data/                        # Données brutes (MRCONSO.RRF, textes)
├── outputs/                     # Résultats (CSV, Excel, figures)
│
├── stopwords.txt                # Stopwords pour le filtrage linguistique
├── requirements.txt             # Dépendances Python
└── README.md                    # Ce fichier 🙂
```

---

## ⚙️ Installation

```bash
# Cloner le dépôt
git clone https://github.com/azizhax/UMLS_Anonymisation.git
cd UMLS_Anonymisation

# (Optionnel) Créer un environnement virtuel
python -m venv venv
source venv/bin/activate   # Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt

# Télécharger les ressources linguistiques
python -m spacy download en_core_sci_sm
python -m nltk.downloader punkt
```

---

## 🧩 Pipeline de traitement

### 1️⃣ Nettoyage du vocabulaire UMLS
Extraction des lignes anglaises et françaises depuis le fichier **MRCONSO.RRF** :

```bash
python src/Cleaner.py
```

➡️ Produit `MRCONSOFRENG.RRF` (vocabulaire bilingue).

---

### 2️⃣ Extraction des entités médicales
Détection des termes cliniques dans les documents textuels :

```bash
python src/Extractor.py --mrconso data/MRCONSOFRENG.RRF \
                        --input data/textes \
                        --output outputs/extractions \
                        --language ENG \
                        --format csv
```

➡️ Produit `extractions.csv` (terme, CUI, positions, etc.).

---

### 3️⃣ Génération de séquences textuelles
Création de fenêtres glissantes de 50 à 500 caractères :

```bash
python src/sequencer.py
```

➡️ Produit `doc_sequences_multi.csv`.

---

### 4️⃣ Fusion séquences ↔ termes cliniques
Association entre les séquences et les termes extraits :

```bash
python src/Merger_counter.py
```

➡️ Produit `merged_multi_sequence.csv` contenant le nombre de termes par séquence.

---

### 5️⃣ Visualisation et analyse
Création de graphiques pour évaluer la densité clinique :

```bash
python src/Graph.py
```

➡️ Produit :
- `mean_terms_per_length.png` : moyenne de termes par longueur  
- `boxplot_terms_distribution.png` : distribution complète  

---

## 📊 Exemple de sortie (CSV)

| Document | SeqLength | SequenceNumber | ClinicalTermCount |
|-----------|------------|----------------|--------------------|
| doc1.txt  | 50         | 1              | 2                  |
| doc1.txt  | 100        | 2              | 4                  |
| doc1.txt  | 200        | 3              | 9                  |

---

## 🧠 Interprétation des résultats

Les séquences plus longues contiennent plus de termes cliniques :  
👉 **plus de contexte = plus d’informations sensibles.**

Cette tendance permet :
- d’évaluer le **risque de réidentification**,
- de choisir une **longueur optimale de séquence** pour l’anonymisation,
- et d’ajuster la granularité des textes utilisés pour le NLP médical.

---

## 🧰 Technologies utilisées

| Catégorie | Outils |
|------------|--------|
| Extraction | pyahocorasick, spaCy, scispaCy |
| Analyse | pandas, nltk, openpyxl |
| Visualisation | matplotlib, numpy |
| Divers | tqdm, logging |

---

## 📈 Visualisation (exemple)

📊 **Distribution des termes cliniques en fonction de la taille des séquences :**

![Exemple de boxplot](outputs/boxplot_terms_distribution.png)

---

## 📄 Licence
Projet personnel réalisé à des fins de recherche et d'apprentissage.  
Utilisable librement à des fins non commerciales. *(Licence MIT)*

---

## 👤 Auteur

**Aziz BEN AMMAR**  
📧 benammaraziz@ymail.com  
🔗 [GitHub – azizhax](https://github.com/azizhax)
