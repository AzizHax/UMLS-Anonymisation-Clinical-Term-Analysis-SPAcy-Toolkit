#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script de Traitement de Documents Textuels avec Fenêtre Glissante
-----------------------------------------------------------------

Ce script permet de traiter un ensemble de documents textuels en les découpant
en séquences de différentes longueurs à l'aide d'une technique de fenêtre glissante.
Les séquences générées sont enregistrées dans un fichier CSV pour une analyse ultérieure.

Fonctionnalités:
- Découpage de texte en séquences de longueurs multiples (de 50 à 500 caractères)
- Gestion de fenêtre glissante avec pas configurable
- Enregistrement des métadonnées de séquence (position, taille, etc.)
- Journalisation complète du processus


"""

import os
import nltk
import time
import logging
import csv
from typing import List, Tuple, Dict, Any


def configure_logging(log_file: str = 'processing_multi_seq.log') -> logging.Logger:
    """
    Configure le système de journalisation.
    
    Args:
        log_file: Nom du fichier de journal
        
    Returns:
        Logger configuré
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=log_file,
        filemode='w'
    )
    return logging.getLogger()


def download_nltk_resources() -> None:
    """
    Télécharge les ressources NLTK nécessaires.
    
    Raises:
        Exception: Si le téléchargement échoue
    """
    try:
        nltk.download('punkt')
    except Exception as e:
        logger.error(f"Erreur lors du téléchargement des ressources NLTK: {e}")
        raise e


def sliding_window_sequences(text: str, seq_length: int = 50, step: int = 50) -> List[Tuple[int, int, str]]:
    """
    Découpe le texte en séquences de longueur fixe avec un chevauchement configurable.
    
    Args:
        text: Le texte à découper
        seq_length: La longueur de chaque séquence en caractères
        step: Le pas de déplacement de la fenêtre en caractères
    
    Returns:
        Liste de tuples (index_début, index_fin, texte_séquence)
    
    Note:
        - Si le texte est plus court que seq_length, aucune séquence n'est générée
        - index_fin est l'indice du dernier caractère de la séquence (base 0)
    """
    sequences = []
    
    # Vérification si le texte est suffisamment long
    if len(text) < seq_length:
        logger.warning(f"Texte trop court pour générer des séquences de longueur {seq_length}")
        return sequences
        
    # Génération des séquences avec la fenêtre glissante
    for i in range(0, len(text) - seq_length + 1, step):
        seq = text[i:i + seq_length]
        sequences.append((i, i + seq_length - 1, seq))
        
    return sequences


def read_document(file_path: str) -> str:
    """
    Lit le contenu d'un document texte.
    
    Args:
        file_path: Chemin vers le fichier à lire
    
    Returns:
        Contenu textuel du document
    
    Raises:
        Exception: Si la lecture du fichier échoue
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except Exception as e:
        logger.error(f"Erreur lors de la lecture du fichier {os.path.basename(file_path)}: {e}")
        raise e


def save_to_csv(rows: List[Dict[str, Any]], output_path: str) -> None:
    """
    Enregistre les données dans un fichier CSV.
    
    Args:
        rows: Liste de dictionnaires contenant les données à enregistrer
        output_path: Chemin du fichier CSV de sortie
    
    Raises:
        Exception: Si l'écriture du fichier CSV échoue
    """
    try:
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ["Document", "SeqLength", "SequenceNumber", "StartPos", "EndPos", "Sequence"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        logger.info(f"Fichier CSV généré avec succès: {output_path}")
    except Exception as e:
        logger.error(f"Erreur lors de l'écriture du fichier CSV {output_path}: {e}")
        raise e


def process_documents_multi(input_dir: str, output_csv: str, seq_lengths: List[int], step: int) -> None:
    """
    Traite tous les documents textuels d'un répertoire en les découpant en séquences.
    
    Pour chaque document, le script:
    1. Lit le contenu textuel
    2. Génère des séquences de différentes longueurs avec la technique de fenêtre glissante
    3. Stocke les métadonnées et le contenu des séquences
    
    Args:
        input_dir: Répertoire contenant les documents textuels (.txt)
        output_csv: Chemin du fichier CSV de sortie
        seq_lengths: Liste des longueurs de séquence à générer
        step: Pas de déplacement de la fenêtre glissante
    
    Raises:
        NotADirectoryError: Si le répertoire d'entrée n'existe pas
        Exception: Si une erreur survient pendant le traitement
    """
    # Validation du répertoire d'entrée
    if not os.path.isdir(input_dir):
        error_msg = f"Le répertoire {input_dir} n'existe pas."
        logger.error(error_msg)
        raise NotADirectoryError(error_msg)
    
    start_total = time.perf_counter()
    logger.info(f"Démarrage du traitement des documents dans {input_dir}")
    logger.info(f"Longueurs de séquence: {seq_lengths}")
    logger.info(f"Pas de fenêtre glissante: {step}")
    
    rows = []  # Liste pour stocker toutes les entrées du CSV
    doc_count = 0  # Compteur de documents traités
    
    # Traitement de chaque fichier .txt dans le répertoire
    for filename in os.listdir(input_dir):
        if not filename.endswith(".txt"):
            continue
            
        doc_count += 1
        file_path = os.path.join(input_dir, filename)
        logger.info(f"Traitement du document {doc_count}: {filename}")
        start_file = time.perf_counter()
        
        try:
            # Lecture du document
            text = read_document(file_path)
            
            # Génération des séquences pour chaque longueur demandée
            for seq_length in seq_lengths:
                sequences = sliding_window_sequences(text, seq_length=seq_length, step=step)
                logger.info(f"Document {filename} - Longueur {seq_length}: {len(sequences)} séquences générées")
                
                # Enregistrement des métadonnées et du contenu de chaque séquence
                for seq_num, (start_idx, end_idx, seq_text) in enumerate(sequences, start=1):
                    rows.append({
                        "Document": filename,
                        "SeqLength": seq_length,
                        "SequenceNumber": seq_num,
                        "StartPos": start_idx,
                        "EndPos": end_idx,
                        "Sequence": seq_text
                    })
                    
            end_file = time.perf_counter()
            logger.info(f"Traitement de {filename} terminé en {end_file - start_file:.2f} secondes")
            
        except Exception as e:
            logger.error(f"Échec du traitement de {filename}: {e}")
            continue
    
    # Enregistrement des résultats dans le fichier CSV
    if rows:
        save_to_csv(rows, output_csv)
        logger.info(f"Total: {len(rows)} séquences générées à partir de {doc_count} documents")
    else:
        logger.warning("Aucune séquence n'a été générée")
    
    end_total = time.perf_counter()
    logger.info(f"Traitement complet terminé en {end_total - start_total:.2f} secondes")


def main():
    """
    Fonction principale coordonnant l'exécution du script.
    """
    # Configuration des paramètres
    dossier_documents = r"C:\Users\Mega-Pc\Desktop\Stage\donnees_en"
    output_csv_path = r"C:\Users\Mega-Pc\Desktop\Stage\doc_sequences_multi.csv"
    
    # Longueurs de séquence de 50 à 500 par pas de 50
    seq_lengths = list(range(50, 501, 50))
    
    # Pas de la fenêtre glissante
    step = 50
    
    try:
        # Configuration initiale
        download_nltk_resources()
        
        # Traitement des documents
        process_documents_multi(dossier_documents, output_csv_path, seq_lengths, step)
        
        logger.info("Traitement terminé avec succès")
    except Exception as e:
        logger.critical(f"Le traitement a été interrompu: {e}")
        raise


# Point d'entrée du script
if __name__ == "__main__":
    # Configuration du logger global
    logger = configure_logging()
    
    # Exécution du programme principal
    main()