#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script d'analyse de la présence de termes cliniques dans un corpus de documents texte.

Ce script permet de :
1. Charger une liste de termes cliniques depuis un fichier Excel
2. Analyser en parallèle un ensemble de documents texte
3. Compter les occurrences de chaque terme clinique dans chaque document
4. Générer un rapport détaillé avec diverses statistiques
"""

import os
import nltk
import pandas as pd
import time
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# Configuration du logger
def setup_logging(log_file='processing.log'):
    """
    Configure le système de journalisation pour le script.
    
    Args:
        log_file (str): Chemin du fichier de log
    
    Returns:
        logging.Logger: L'objet logger configuré
    """
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
            logging.StreamHandler()  # Affiche également dans la console
        ]
    )
    return logging.getLogger()


# Initialisation du logger
logger = setup_logging()


def prepare_nltk_resources():
    """
    Télécharge les ressources NLTK nécessaires pour la tokenisation.
    
    Returns:
        bool: True si les ressources ont été téléchargées avec succès
    """
    try:
        nltk.download('punkt', quiet=True)
        logger.info("Ressources NLTK chargées avec succès")
        return True
    except Exception as e:
        logger.error(f"Erreur lors du téléchargement des ressources NLTK : {e}")
        raise


def charger_termes_cliniques(chemin):
    """
    Charge les termes cliniques depuis un fichier Excel.
    
    Le fichier doit contenir une colonne nommée "term" contenant les termes cliniques.
    Si cette colonne n'existe pas, la première colonne sera utilisée.
    
    Args:
        chemin (str): Chemin vers le fichier Excel contenant les termes cliniques
    
    Returns:
        list: Liste des termes cliniques normalisés (minuscules, sans espaces superflus)
        
    Raises:
        FileNotFoundError: Si le fichier n'existe pas
        ValueError: Si le fichier est vide ou ne contient pas de termes
    """
    if not os.path.exists(chemin):
        error_msg = f"Le fichier Excel {chemin} n'existe pas."
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
    
    try:
        df = pd.read_excel(chemin)
        logger.info(f"Fichier Excel chargé: {chemin}, {len(df)} lignes")
    except Exception as e:
        logger.error(f"Erreur lors de la lecture du fichier Excel {chemin}: {e}")
        raise
    
    if df.empty:
        error_msg = f"Le fichier Excel {chemin} est vide."
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Recherche de la colonne contenant les termes
    if 'term' in df.columns:
        col_name = 'term'
    else:
        col_name = df.columns[0]
        logger.warning(f"La colonne 'term' n'existe pas dans {chemin}. Utilisation de la colonne: {col_name}")
    
    # Extraction et normalisation des termes
    termes = [str(terme).strip().lower() for terme in df[col_name] if pd.notna(terme)]
    
    # Filtrage des termes vides ou trop courts
    termes = [t for t in termes if len(t) > 1]
    
    if not termes:
        error_msg = f"Aucun terme clinique valide trouvé dans le fichier {chemin}."
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Statistiques sur les termes
    termes_uniques = set(termes)
    logger.info(f"{len(termes)} termes cliniques chargés ({len(termes_uniques)} uniques) depuis {chemin}")
    
    return termes


def analyser_texte_sliding(texte, termes_cliniques):
    """
    Analyse le texte et compte les occurrences non chevauchantes des termes cliniques.
    
    Utilise une approche par fenêtre glissante (sliding window) sur les tokens
    pour identifier les termes cliniques dans le texte. Les termes plus longs
    sont prioritaires pour éviter les chevauchements.
    
    Args:
        texte (str): Le texte à analyser
        termes_cliniques (list): Liste des termes cliniques à rechercher
    
    Returns:
        dict: Dictionnaire contenant les statistiques d'analyse
    """
    # Si le texte est vide, retourner des statistiques vides
    if not texte:
        return {
            "total occurrences des termes cliniques": 0,
            "nombre de termes cliniques différents": 0,
            "rapport occurrences/phrases": 0,
            "rapport occurrences/mots": 0,
            "occurrences par terme": {},
            "nombre de phrases": 0,
            "nombre total de tokens": 0,
            "nombre de tokens filtrés": 0
        }
    
    # Normalisation et tokenisation du texte
    texte_norm = texte.lower()
    tokens = nltk.tokenize.word_tokenize(texte_norm, language="english")
    tokens_filtered = [token for token in tokens if token.isalpha()]
    
    # Préparation des termes cliniques pour la recherche
    # Chaque terme est transformé en liste de tokens
    term_tokens_map = [(term, term.split()) for term in termes_cliniques]
    
    # Tri par longueur décroissante pour privilégier les correspondances longues
    term_tokens_map.sort(key=lambda x: len(x[1]), reverse=True)
    
    # Recherche des termes dans le texte
    occurrences = {}
    i = 0
    while i < len(tokens_filtered):
        matched = False
        for term, t_tokens in term_tokens_map:
            # Si on trouve un terme qui correspond à la position actuelle
            if i + len(t_tokens) <= len(tokens_filtered) and tokens_filtered[i:i+len(t_tokens)] == t_tokens:
                occurrences[term] = occurrences.get(term, 0) + 1
                i += len(t_tokens)  # Sauter les tokens qui font partie de la correspondance
                matched = True
                break
        if not matched:
            i += 1
    
    # Calcul des statistiques
    total_occurrences = sum(occurrences.values())
    nb_termes_diff_cliniques = len(occurrences)
    nb_phrases = len(nltk.tokenize.sent_tokenize(texte, language="english"))
    nb_tokens = len(tokens)
    nb_tokens_filtered = len(tokens_filtered)
    
    rapport_phrase = total_occurrences / nb_phrases if nb_phrases > 0 else 0
    rapport_mots = total_occurrences / nb_tokens_filtered if nb_tokens_filtered > 0 else 0
    
    return {
        "total occurrences des termes cliniques": total_occurrences,
        "nombre de termes cliniques différents": nb_termes_diff_cliniques,
        "rapport occurrences/phrases": rapport_phrase,
        "rapport occurrences/mots": rapport_mots,
        "occurrences par terme": occurrences,
        "nombre de phrases": nb_phrases,
        "nombre total de tokens": nb_tokens,
        "nombre de tokens filtrés": nb_tokens_filtered
    }


def process_document(chemin_fichier, termes_cliniques):
    """
    Traite un seul fichier texte et retourne son rapport d'analyse.
    
    Args:
        chemin_fichier (str): Chemin du fichier texte à analyser
        termes_cliniques (list): Liste des termes cliniques à rechercher
    
    Returns:
        tuple: (statistiques du document, message d'erreur ou None)
    """
    try:
        start_time = time.perf_counter()
        with open(chemin_fichier, 'r', encoding='utf-8') as f:
            texte = f.read()
        
        stats = analyser_texte_sliding(texte, termes_cliniques)
        
        end_time = time.perf_counter()
        processing_time = end_time - start_time
        
        stats["temps_traitement"] = processing_time
        stats["taille_fichier"] = os.path.getsize(chemin_fichier)
        
        return stats, None
    
    except UnicodeDecodeError:
        # Tentative avec un autre encodage si utf-8 échoue
        try:
            with open(chemin_fichier, 'r', encoding='latin-1') as f:
                texte = f.read()
            stats = analyser_texte_sliding(texte, termes_cliniques)
            return stats, "Avertissement: Encodage détecté comme latin-1 au lieu de UTF-8"
        except Exception as e:
            return None, f"Erreur d'encodage sur {chemin_fichier}: {e}"
    
    except Exception as e:
        return None, f"Erreur lors du traitement de {chemin_fichier}: {e}"


def moyenne_termes_diff(documents_stats):
    """
    Calcule la moyenne du nombre de termes cliniques différents sur une liste de documents.
    
    Args:
        documents_stats (list): Liste des statistiques de documents
    
    Returns:
        float: Moyenne du nombre de termes cliniques différents
    """
    if not documents_stats:
        return 0
    total = sum(stats["nombre de termes cliniques différents"] for stats in documents_stats)
    return total / len(documents_stats)


def calculer_statistiques_globales(documents_stats):
    """
    Calcule des statistiques globales sur l'ensemble des documents analysés.
    
    Args:
        documents_stats (dict): Dictionnaire des statistiques par document
    
    Returns:
        dict: Statistiques globales
    """
    if not documents_stats:
        return {
            "nb_documents": 0,
            "moyenne_termes_differents": 0,
            "total_occurrences": 0,
            "temps_total_traitement": 0,
            "termes_plus_frequents": []
        }
    
    stats_values = list(documents_stats.values())
    
    # Compiler toutes les occurrences de termes
    all_terms_occurrences = {}
    for stats in stats_values:
        for term, count in stats["occurrences par terme"].items():
            all_terms_occurrences[term] = all_terms_occurrences.get(term, 0) + count
    
    # Trouver les termes les plus fréquents
    top_terms = sorted(all_terms_occurrences.items(), key=lambda x: x[1], reverse=True)[:20]
    
    return {
        "nb_documents": len(documents_stats),
        "moyenne_termes_differents": moyenne_termes_diff(stats_values),
        "total_occurrences": sum(stats["total occurrences des termes cliniques"] for stats in stats_values),
        "temps_total_traitement": sum(stats.get("temps_traitement", 0) for stats in stats_values),
        "termes_plus_frequents": top_terms
    }


def traiter_documents(dossier, chemin_termes_cliniques, chemin_rapport, max_workers=None):
    """
    Traite tous les fichiers .txt d'un dossier en parallèle et génère un rapport.
    
    Args:
        dossier (str): Chemin du dossier contenant les fichiers texte
        chemin_termes_cliniques (str): Chemin du fichier Excel des termes cliniques
        chemin_rapport (str): Chemin où générer le rapport d'analyse
        max_workers (int, optional): Nombre maximum de processus parallèles
    
    Raises:
        NotADirectoryError: Si le dossier n'existe pas
        FileNotFoundError: Si aucun fichier texte n'est trouvé
    """
    if not os.path.isdir(dossier):
        error_msg = f"Le dossier {dossier} n'existe pas."
        logger.error(error_msg)
        raise NotADirectoryError(error_msg)
    
    # Créer le répertoire du rapport si nécessaire
    rapport_dir = os.path.dirname(chemin_rapport)
    if rapport_dir and not os.path.exists(rapport_dir):
        os.makedirs(rapport_dir)
    
    logger.info(f"Début du traitement des documents dans {dossier}")
    start_total = time.perf_counter()
    
    # Préparer les ressources NLTK
    prepare_nltk_resources()
    
    # Charger les termes cliniques
    termes_cliniques = charger_termes_cliniques(chemin_termes_cliniques)
    
    # Récupérer tous les fichiers .txt du dossier
    fichiers = [f for f in os.listdir(dossier) if f.endswith(".txt")]
    if not fichiers:
        logger.warning(f"Aucun fichier .txt trouvé dans le dossier {dossier}")
        raise FileNotFoundError("Aucun fichier .txt trouvé dans le dossier spécifié.")
    
    logger.info(f"{len(fichiers)} fichiers .txt trouvés dans {dossier}")
    
    documents_stats = {}
    erreurs = {}
    
    chemins_fichiers = [os.path.join(dossier, f) for f in fichiers]
    
    # Automatisation du nombre de workers basé sur le CPU si non spécifié
    if max_workers is None:
        import multiprocessing
        max_workers = max(1, multiprocessing.cpu_count() - 1)
    
    logger.info(f"Traitement parallèle avec {max_workers} processus")
    
    # Traitement parallèle avec ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {
            executor.submit(process_document, chemin, termes_cliniques): chemin 
            for chemin in chemins_fichiers
        }
        
        completed = 0
        for future in as_completed(future_to_file):
            chemin_fichier = future_to_file[future]
            nom_fichier = os.path.basename(chemin_fichier)
            
            try:
                stats, err = future.result()
                
                if err:
                    erreurs[chemin_fichier] = err
                    logger.warning(f"Document {nom_fichier} traité avec erreur: {err}")
                else:
                    documents_stats[chemin_fichier] = stats
                    logger.info(f"Document {nom_fichier} traité avec succès ({stats['total occurrences des termes cliniques']} occurrences)")
            
            except Exception as e:
                erreurs[chemin_fichier] = str(e)
                logger.error(f"Erreur dans le traitement de {nom_fichier}: {e}")
            
            completed += 1
            if completed % 10 == 0 or completed == len(chemins_fichiers):
                logger.info(f"Progression: {completed}/{len(chemins_fichiers)} documents traités")
    
    # Calcul des statistiques globales
    stats_globales = calculer_statistiques_globales(documents_stats)
    
    # Préparation du rapport
    rapport_lignes = []
    
    # En-tête du rapport
    rapport_lignes.append("=== RAPPORT D'ANALYSE DE TERMES CLINIQUES ===\n")
    rapport_lignes.append(f"Date d'analyse: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    rapport_lignes.append(f"Dossier analysé: {os.path.abspath(dossier)}\n")
    rapport_lignes.append(f"Fichier de termes cliniques: {os.path.basename(chemin_termes_cliniques)}\n")
    rapport_lignes.append(f"Nombre de documents analysés: {len(documents_stats)}\n")
    rapport_lignes.append(f"Nombre d'erreurs: {len(erreurs)}\n\n")
    
    # Statistiques globales
    rapport_lignes.append("=== STATISTIQUES GLOBALES ===\n")
    rapport_lignes.append(f"Nombre total d'occurrences des termes cliniques: {stats_globales['total_occurrences']}\n")
    rapport_lignes.append(f"Moyenne des termes cliniques différents par document: {stats_globales['moyenne_termes_differents']:.2f}\n")
    rapport_lignes.append(f"Temps total de traitement: {stats_globales['temps_total_traitement']:.2f} secondes\n\n")
    
    # Top 20 des termes les plus fréquents
    rapport_lignes.append("=== TERMES LES PLUS FRÉQUENTS (TOP 20) ===\n")
    for term, count in stats_globales['termes_plus_frequents']:
        rapport_lignes.append(f"  {term}: {count} occurrences\n")
    rapport_lignes.append("\n")
    
    # Statistiques par document
    rapport_lignes.append("=== ANALYSE DÉTAILLÉE PAR DOCUMENT ===\n\n")
    for chemin_fichier, stats in sorted(documents_stats.items(), key=lambda x: x[0]):
        nom_fichier = os.path.basename(chemin_fichier)
        rapport_lignes.append(f"--- Analyse du document: {nom_fichier} ---\n")
        rapport_lignes.append(f"Taille du fichier: {stats['taille_fichier'] / 1024:.2f} Ko\n")
        rapport_lignes.append(f"Temps de traitement: {stats['temps_traitement']:.2f} secondes\n")
        rapport_lignes.append(f"Nombre de phrases: {stats['nombre de phrases']}\n")
        rapport_lignes.append(f"Nombre total de tokens: {stats['nombre total de tokens']}\n")
        rapport_lignes.append(f"Nombre de tokens filtrés (alphabétiques): {stats['nombre de tokens filtrés']}\n")
        rapport_lignes.append(f"Total occurrences des termes cliniques: {stats['total occurrences des termes cliniques']}\n")
        rapport_lignes.append(f"Nombre de termes cliniques différents: {stats['nombre de termes cliniques différents']}\n")
        rapport_lignes.append(f"Rapport occurrences/phrases: {stats['rapport occurrences/phrases']:.2f}\n")
        rapport_lignes.append(f"Rapport occurrences/mots: {stats['rapport occurrences/mots']:.2f}\n")
        
        # Afficher les 10 termes les plus fréquents pour ce document
        if stats["occurrences par terme"]:
            rapport_lignes.append("Top 10 des termes les plus fréquents:\n")
            top_terms = sorted(stats["occurrences par terme"].items(), key=lambda x: x[1], reverse=True)[:10]
            for term, count in top_terms:
                rapport_lignes.append(f"  {term}: {count}\n")
        else:
            rapport_lignes.append("Aucun terme clinique trouvé dans ce document.\n")
        
        rapport_lignes.append("\n")
    
    # Ajout des éventuelles erreurs
    if erreurs:
        rapport_lignes.append("=== ERREURS DE TRAITEMENT ===\n")
        for chemin_fichier, err in erreurs.items():
            nom_fichier = os.path.basename(chemin_fichier)
            rapport_lignes.append(f"{nom_fichier}: {err}\n")
        rapport_lignes.append("\n")
    
    # Écriture du rapport
    try:
        with open(chemin_rapport, 'w', encoding='utf-8') as rapport_file:
            rapport_file.writelines(rapport_lignes)
        logger.info(f"Le rapport a été généré dans le fichier: {chemin_rapport}")
    except Exception as e:
        logger.error(f"Erreur lors de l'écriture du rapport dans {chemin_rapport}: {e}")
    
    end_total = time.perf_counter()
    total_time = end_total - start_total
    logger.info(f"Traitement de tous les documents terminé en {total_time:.2f} secondes.")


def main():
    """
    Fonction principale qui définit les paramètres et exécute le traitement.
    """
    # Chemins des fichiers et dossiers (à adapter selon l'environnement)
    dossier_documents = Path(r"C:\Users\Mega-Pc\Desktop\Stage\donnees_en")
    chemin_termes_cliniques = Path(r"C:\Users\Mega-Pc\Desktop\Stage\investigation\dataset_unique_par_fichier.xlsx")
    chemin_rapport = Path(r"C:\Users\Mega-Pc\Desktop\Stage\rapport_comptage.txt")
    
    # Vérifier l'existence des chemins
    if not dossier_documents.exists():
        logger.critical(f"Le dossier {dossier_documents} n'existe pas!")
        return 1
    
    if not chemin_termes_cliniques.exists():
        logger.critical(f"Le fichier de termes cliniques {chemin_termes_cliniques} n'existe pas!")
        return 1
    
    try:
        # Déterminer le nombre optimal de workers
        import multiprocessing
        max_workers = max(1, multiprocessing.cpu_count() - 1)
        
        logger.info(f"Lancement du traitement avec {max_workers} processus parallèles")
        traiter_documents(str(dossier_documents), str(chemin_termes_cliniques), 
                          str(chemin_rapport), max_workers=max_workers)
        return 0
    
    except Exception as e:
        logger.critical(f"Le traitement s'est arrêté avec l'erreur: {e}")
        import traceback
        logger.critical(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)