"""
UMLS Entity Extraction Processing Tool
=====================================

Ce script permet d'extraire des entités médicales à partir de textes en utilisant le vocabulaire UMLS.
Il utilise l'algorithme Aho-Corasick pour une recherche efficace des termes médicaux dans de grands
corpus de textes, et applique différentes étapes de filtrage pour améliorer la qualité des extractions.

Fonctionnalités principales:
- Chargement et filtrage du dictionnaire UMLS à partir de MRCONSO.RRF
- Construction d'un automate Aho-Corasick pour une recherche de termes efficace
- Traitement de fichiers texte par chunks pour gérer de grands volumes de données
- Filtrage linguistique des entités extraites via spaCy
- Exportation des résultats en CSV ou JSON

Auteur: Aziz BEN AMMAR
Version: 1.0.0
License: MIT
GitHub: https://github.com/AzizHax
"""

# ==============================================================================
# IMPORTS ET CONFIGURATION
# ==============================================================================

# Imports standard
import os
import csv
import sys
import re
import time
import logging
import warnings
import argparse
from glob import glob
import asyncio
from pathlib import Path

# Imports tiers
import ahocorasick
import pandas as pd
import spacy

# Configuration des warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="spacy")

# Configuration pour Dask (si utilisé ultérieurement)
os.environ["DASK_DISTRIBUTED__COMM__COMPRESSION"] = "none"

# Configuration spécifique pour Windows/WSL
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ==============================================================================
# CONFIGURATION DU LOGGER
# ==============================================================================

def setup_logger(log_file="umls_processing.log"):
    """
    Configure le logger pour le script.
    
    Args:
        log_file (str): Nom du fichier de log
        
    Returns:
        logging.Logger: L'objet logger configuré
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logger()

# ==============================================================================
# CONSTANTES
# ==============================================================================

MIN_TERM_LENGTH = 3  # Longueur minimale pour considérer un terme

# Ajustement de la limite des champs CSV (pour éviter les OverflowError)
def adjust_csv_field_limit():
    """Ajuste la limite des champs CSV pour éviter les erreurs d'overflow."""
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int = int(max_int / 10)
    return max_int

# ==============================================================================
# FONCTIONS UTILITAIRES
# ==============================================================================

def timed_call(func, *args, **kwargs):
    """
    Mesure le temps d'exécution d'une fonction et journalise le résultat.
    
    Args:
        func: La fonction à exécuter
        *args, **kwargs: Arguments à passer à la fonction
        
    Returns:
        Le résultat de l'exécution de la fonction
    """
    logger.info(f"Lancement de {func.__name__}...")
    start = time.time()
    result = func(*args, **kwargs)
    elapsed = time.time() - start
    logger.info(f"{func.__name__} terminé en {elapsed:.2f} secondes.")
    return result


def load_stopwords(file_path):
    """
    Charge une liste de stopwords depuis un fichier texte.
    
    Le fichier peut contenir soit une expression régulière de la forme:
    (?i)\\b(word1|word2|...|wordN)\\b
    soit simplement une liste de mots séparés par des |
    
    Args:
        file_path (str): Chemin vers le fichier de stopwords
        
    Returns:
        set: Ensemble des stopwords en minuscules
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    # Extraction des mots de l'expression régulière le cas échéant
    prefix = "(?i)\\b("
    suffix = ")\\b"
    if content.startswith(prefix) and content.endswith(suffix):
        words_str = content[len(prefix):-len(suffix)]
    else:
        words_str = content
    
    # Création de l'ensemble des stopwords
    stopwords_list = [word.strip() for word in words_str.split("|") if word.strip()]
    stopwords_set = set(word.lower() for word in stopwords_list)
    logger.info(f"{len(stopwords_set)} stopwords chargés depuis {file_path}.")
    return stopwords_set


def is_valid_boundary(text, start, end):
    """
    Vérifie que les limites d'un terme extrait sont valides.
    
    Cette fonction garantit que le terme n'est pas une sous-partie d'un mot plus long.
    
    Args:
        text (str): Le texte source
        start (int): Index de début du terme
        end (int): Index de fin du terme
        
    Returns:
        bool: True si les limites sont valides, False sinon
    """
    if start > 0 and text[start - 1].isalnum():
        return False
    if end < len(text) and text[end].isalnum():
        return False
    return True

# ==============================================================================
# CHARGEMENT ET PRÉPARATION DU DICTIONNAIRE UMLS
# ==============================================================================

def load_umls_dictionary_simple(mrconso_path, language='ENG', stopwords=None):
    """
    Construit un dictionnaire UMLS filtré à partir du fichier MRCONSO.RRF.
    
    Args:
        mrconso_path (str): Chemin vers le fichier MRCONSO.RRF
        language (str): Code de langue à filtrer (par défaut 'ENG')
        stopwords (set, optional): Ensemble de stopwords à filtrer
        
    Returns:
        dict: Dictionnaire de termes UMLS {terme: {cui1, cui2, ...}}
    """
    if stopwords is None:
        stopwords = set()
        
    umls_dict = {}
    with open(mrconso_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='|')
        for row in reader:
            if len(row) < 15:
                continue
            if row[1] != language:
                continue
            
            cui = row[0]
            term = row[14].strip().lower()
            
            # Filtrage de base des termes
            if not term or len(term) < MIN_TERM_LENGTH or term in stopwords:
                continue
                
            umls_dict.setdefault(term, set()).add(cui)
    
    logger.info(f"Dictionnaire UMLS créé avec {len(umls_dict)} termes depuis MRCONSO.")
    return umls_dict


def build_automaton(umls_dict):
    """
    Construit un automate Aho-Corasick à partir du dictionnaire UMLS.
    
    Args:
        umls_dict (dict): Le dictionnaire UMLS {terme: {cui1, cui2, ...}}
        
    Returns:
        ahocorasick.Automaton: L'automate construit
    """
    logger.info("Construction de l'automate Aho-Corasick...")
    automaton = ahocorasick.Automaton()
    
    for term, cui_set in umls_dict.items():
        if len(term) < MIN_TERM_LENGTH:
            continue
        automaton.add_word(term, (term, cui_set))
    
    automaton.make_automaton()
    logger.info("Automate Aho-Corasick construit.")
    return automaton

# ==============================================================================
# EXTRACTION DES ENTITÉS
# ==============================================================================

def extract_entities_with_automaton(text, automaton):
    """
    Extrait les entités UMLS du texte à l'aide de l'automate Aho-Corasick.
    
    Args:
        text (str): Le texte à analyser
        automaton (ahocorasick.Automaton): L'automate Aho-Corasick
        
    Returns:
        list: Liste d'annotations (dictionnaires) avec les champs term, cui, start, end
    """
    entities = []
    text_lower = text.lower()
    
    for end_index, (term, cui_set) in automaton.iter(text_lower):
        start_index = end_index - len(term) + 1
        
        # Vérification des limites du terme
        if not is_valid_boundary(text_lower, start_index, end_index + 1):
            continue
            
        for cui in cui_set:
            entities.append({
                "term": term, 
                "cui": cui, 
                "start": start_index, 
                "end": end_index + 1
            })
    
    logger.debug(f"{len(entities)} entités extraites par l'automate.")
    return entities


def process_chunk(text_chunk, automaton):
    """
    Traite un morceau de texte pour en extraire les entités UMLS.
    
    Args:
        text_chunk (str): Le morceau de texte à traiter
        automaton (ahocorasick.Automaton): L'automate Aho-Corasick
        
    Returns:
        list: Liste des annotations extraites
    """
    return extract_entities_with_automaton(text_chunk, automaton)


def process_large_file(file_path, automaton, chunk_size=5000):
    """
    Traite un fichier en le divisant en chunks pour gérer les gros volumes.
    
    Args:
        file_path (str): Chemin vers le fichier à traiter
        automaton (ahocorasick.Automaton): L'automate Aho-Corasick
        chunk_size (int): Nombre de lignes par chunk
        
    Returns:
        list: Liste des entités extraites du fichier
    """
    all_results = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        chunk = []
        
        for line in f:
            chunk.append(line)
            if len(chunk) >= chunk_size:
                text_chunk = "".join(chunk)
                start_chunk = time.time()
                results = process_chunk(text_chunk, automaton)
                elapsed_chunk = time.time() - start_chunk
                logger.debug(f"Chunk de {chunk_size} lignes traité en {elapsed_chunk:.2f} s, {len(results)} entités extraites.")
                all_results.extend(results)
                chunk = []
                
        # Traitement du dernier chunk s'il reste des lignes
        if chunk:
            text_chunk = "".join(chunk)
            start_chunk = time.time()
            results = process_chunk(text_chunk, automaton)
            elapsed_chunk = time.time() - start_chunk
            logger.debug(f"Dernier chunk de {len(chunk)} lignes traité en {elapsed_chunk:.2f} s, {len(results)} entités extraites.")
            all_results.extend(results)
            
    return all_results


def process_files_in_folder(folder_path, automaton, chunk_size=5000):
    """
    Traite tous les fichiers .txt dans un dossier pour en extraire les entités UMLS.
    
    Args:
        folder_path (str): Chemin vers le dossier contenant les fichiers à traiter
        automaton (ahocorasick.Automaton): L'automate Aho-Corasick
        chunk_size (int): Nombre de lignes par chunk
        
    Returns:
        list: Liste des entités extraites de tous les fichiers
    """
    all_file_results = []
    txt_files = glob(os.path.join(folder_path, "*.txt"))
    logger.info(f"{len(txt_files)} fichiers .txt trouvés dans le dossier {folder_path}.")
    
    for file_path in txt_files:
        logger.info(f"Traitement du fichier {file_path}...")
        start_file = time.time()
        
        file_results = process_large_file(file_path, automaton, chunk_size=chunk_size)
        
        # Ajout du nom de fichier à chaque annotation
        for ann in file_results:
            ann["filename"] = os.path.basename(file_path)
            
        elapsed_file = time.time() - start_file
        logger.info(f"Fichier {os.path.basename(file_path)} traité en {elapsed_file:.2f} s, {len(file_results)} annotations extraites.")
        all_file_results.extend(file_results)
        
    return all_file_results

# ==============================================================================
# FILTRAGE DES RÉSULTATS
# ==============================================================================

def filter_annotations_batch(annotations, nlp, batch_size=100, n_process=1):
    """
    Filtre les annotations par lot en utilisant spaCy.
    
    Ne conserve que les annotations dont le terme contient au moins un nom (NOUN) 
    ou nom propre (PROPN).
    
    Args:
        annotations (list): Liste des annotations à filtrer
        nlp (spacy.Language): Le modèle spaCy chargé
        batch_size (int): Taille des lots pour le traitement par spaCy
        n_process (int): Nombre de processus à utiliser (parallélisation)
        
    Returns:
        list: Liste des annotations filtrées
    """
    filtered = []
    terms = [ann["term"] for ann in annotations]
    
    for ann, doc in zip(annotations, nlp.pipe(terms, batch_size=batch_size, n_process=n_process)):
        if any(token.pos_ in ["NOUN", "PROPN"] for token in doc):
            filtered.append(ann)
            
    return filtered


def filter_stopwords_dataset(annotations, extra_stopwords):
    """
    Filtre les annotations en supprimant celles dont le terme est dans la liste des stopwords.
    
    Args:
        annotations (list): Liste des annotations à filtrer
        extra_stopwords (set): Ensemble des stopwords à exclure
        
    Returns:
        list: Liste des annotations filtrées
    """
    filtered = [ann for ann in annotations if ann["term"] not in extra_stopwords]
    return filtered

# ==============================================================================
# SAUVEGARDE DES RÉSULTATS
# ==============================================================================

def save_to_csv(results, output_folder, filename="extractions.csv"):
    """
    Sauvegarde les résultats au format CSV.
    
    Args:
        results (list): Liste des annotations à sauvegarder
        output_folder (str): Dossier de sortie
        filename (str): Nom du fichier CSV
    """
    os.makedirs(output_folder, exist_ok=True)
    csv_path = os.path.join(output_folder, filename)
    
    df = pd.DataFrame(results)
    df = df[['filename', 'term', 'cui', 'start', 'end']]
    df.to_csv(csv_path, index=False)
    
    logger.info(f"{len(results)} enregistrements sauvegardés dans le fichier CSV {csv_path}.")


def save_to_json(results, output_folder, filename="extractions.json"):
    """
    Sauvegarde les résultats au format JSON.
    
    Args:
        results (list): Liste des annotations à sauvegarder
        output_folder (str): Dossier de sortie
        filename (str): Nom du fichier JSON
    """
    os.makedirs(output_folder, exist_ok=True)
    json_path = os.path.join(output_folder, filename)
    
    df = pd.DataFrame(results)
    df = df[['filename', 'term', 'cui', 'start', 'end']]
    df.to_json(json_path, orient='records', lines=True)
    
    logger.info(f"{len(results)} enregistrements sauvegardés dans le fichier JSON {json_path}.")

# ==============================================================================
# GESTION DES ARGUMENTS EN LIGNE DE COMMANDE
# ==============================================================================

def parse_arguments():
    """
    Parse les arguments de ligne de commande.
    
    Returns:
        argparse.Namespace: Les arguments parsés
    """
    parser = argparse.ArgumentParser(
        description='Outil d\'extraction d\'entités médicales UMLS à partir de fichiers texte',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--mrconso', type=str, required=True,
                        help='Chemin vers le fichier MRCONSO.RRF')
    
    parser.add_argument('--input', type=str, required=True,
                        help='Chemin vers le dossier contenant les fichiers texte à traiter')
    
    parser.add_argument('--output', type=str, required=True,
                        help='Chemin vers le dossier de sortie pour les résultats')
    
    parser.add_argument('--stopwords', type=str, default=None,
                        help='Chemin vers le fichier de stopwords (optionnel)')
    
    parser.add_argument('--language', type=str, default='ENG',
                        help='Code de langue pour le filtrage UMLS (ex: ENG, FRE)')
    
    parser.add_argument('--chunk-size', type=int, default=5000,
                        help='Nombre de lignes à traiter par chunk')
    
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Taille des lots pour le traitement spaCy')
    
    parser.add_argument('--n-process', type=int, default=1,
                        help='Nombre de processus pour le traitement parallèle')
    
    parser.add_argument('--format', type=str, choices=['csv', 'json', 'both'], default='csv',
                        help='Format de sortie des résultats')
    
    parser.add_argument('--debug', action='store_true',
                        help='Active les logs de niveau DEBUG')
    
    return parser.parse_args()

# ==============================================================================
# PROGRAMME PRINCIPAL
# ==============================================================================

def main():
    """
    Fonction principale qui orchestre le processus d'extraction.
    
    Cette fonction:
    1. Parse les arguments de ligne de commande
    2. Configure le logger
    3. Charge le dictionnaire UMLS
    4. Construit l'automate Aho-Corasick
    5. Traite les fichiers pour extraire les entités
    6. Filtre les résultats
    7. Sauvegarde les extractions
    """
    # Traitement des arguments
    args = parse_arguments()
    
    # Configuration du logger
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Ajustement de la limite des champs CSV
    adjust_csv_field_limit()
    
    # Chargement du modèle spaCy
    logger.info("Chargement du modèle spaCy...")
    spacy.prefer_gpu()  # Active le GPU si disponible
    nlp = spacy.load("en_core_sci_sm")
    stopwords = nlp.Defaults.stop_words
    
    logger.info("Début du traitement UMLS sur les fichiers du dossier.")
    
    # 1. Chargement du dictionnaire UMLS à partir de MRCONSO
    umls_dictionary = timed_call(load_umls_dictionary_simple, args.mrconso, language=args.language, stopwords=stopwords)
    logger.info(f"{len(umls_dictionary)} termes chargés dans le dictionnaire UMLS.")
    
    # 2. Construction de l'automate Aho-Corasick
    automaton = timed_call(build_automaton, umls_dictionary)
    
    # 3. Extraction des entités sur tous les fichiers du dossier
    all_entities = timed_call(process_files_in_folder, args.input, automaton, chunk_size=args.chunk_size)
    
    # 4. Filtrage des annotations en batch via nlp.pipe
    start_filter = time.time()
    filtered_entities = filter_annotations_batch(all_entities, nlp, batch_size=args.batch_size, n_process=args.n_process)
    elapsed_filter = time.time() - start_filter
    logger.info(f"Filtrage par batch terminé en {elapsed_filter:.2f} s, {len(filtered_entities)} annotations retenues.")
    
    # 5. Chargement des extra stopwords depuis le fichier et filtrage supplémentaire sur le dataset
    if args.stopwords:
        extra_stopwords = load_stopwords(args.stopwords)
        filtered_entities = filter_stopwords_dataset(filtered_entities, extra_stopwords)
        logger.info(f"Après filtrage extra des stopwords, {len(filtered_entities)} annotations restent.")
    
    # 6. Sauvegarde des résultats
    if args.format in ['csv', 'both']:
        timed_call(save_to_csv, filtered_entities, args.output, filename="extractions.csv")
    
    if args.format in ['json', 'both']:
        timed_call(save_to_json, filtered_entities, args.output, filename="extractions.json")
    
    logger.info("Traitement UMLS terminé avec succès.")


if __name__ == '__main__':
    # Support multiprocessing pour Windows
    from multiprocessing import freeze_support
    freeze_support()
    
    # Exécution du programme principal
    main()