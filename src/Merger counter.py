#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script d'Analyse de Termes Cliniques dans des Séquences Textuelles
------------------------------------------------------------------

Ce script combine deux ensembles de données:
1. Un jeu de données de termes cliniques avec leurs positions dans les documents
2. Un jeu de données de séquences textuelles extraites des mêmes documents

Le script identifie les séquences contenant des termes cliniques et calcule 
le nombre de termes par séquence, ce qui permet d'analyser la densité 
de terminologie clinique dans différentes parties des documents.

Auteur: Aziz BEN AMMAR
Date: 17 avril 2025
"""

import pandas as pd
import logging
import time
from typing import Tuple


def configure_logging(log_file: str = 'term_sequence_merge.log') -> logging.Logger:
    """
    Configure le système de journalisation.
    
    Args:
        log_file: Chemin du fichier de journal
        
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


def load_terms_dataset(file_path: str) -> pd.DataFrame:
    """
    Charge le jeu de données des termes cliniques.
    
    Args:
        file_path: Chemin vers le fichier Excel contenant les termes
        
    Returns:
        DataFrame des termes cliniques
        
    Raises:
        Exception: Si le chargement échoue
    """
    try:
        df = pd.read_excel(file_path)
        logger.info(f"Jeu de données des termes chargé avec succès: {df.shape[0]} entrées")
        
        # Normalisation des noms de colonnes
        if 'filename' in df.columns:
            df.rename(columns={'filename': 'Document'}, inplace=True)
            
        logger.info(f"Colonnes du jeu de données des termes: {df.columns.tolist()}")
        return df
    except Exception as e:
        logger.error(f"Erreur lors du chargement du jeu de données des termes: {e}")
        raise


def load_sequences_dataset(file_path: str) -> pd.DataFrame:
    """
    Charge le jeu de données des séquences textuelles.
    
    Args:
        file_path: Chemin vers le fichier CSV contenant les séquences
        
    Returns:
        DataFrame des séquences textuelles
        
    Raises:
        Exception: Si le chargement échoue
    """
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Jeu de données des séquences chargé avec succès: {df.shape[0]} entrées")
        logger.info(f"Colonnes du jeu de données des séquences: {df.columns.tolist()}")
        return df
    except Exception as e:
        logger.error(f"Erreur lors du chargement du jeu de données des séquences: {e}")
        raise


def merge_and_filter_datasets(df_sequences: pd.DataFrame, df_terms: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fusionne les jeux de données des séquences et des termes, puis filtre pour
    ne conserver que les séquences qui contiennent entièrement les termes.
    
    Args:
        df_sequences: DataFrame des séquences textuelles
        df_terms: DataFrame des termes cliniques
        
    Returns:
        Tuple contenant:
        - DataFrame résultant de la fusion
        - DataFrame filtré (séquences contenant des termes)
    """
    # Fusion des DataFrames sur la colonne "Document"
    merged_df = pd.merge(df_sequences, df_terms, on="Document", how="inner")
    logger.info(f"Fusion effectuée: {merged_df.shape[0]} lignes résultantes")
    
    # Filtrage: garde uniquement les séquences qui contiennent entièrement les termes
    # (StartPos <= start ET EndPos >= end)
    filtered_df = merged_df[
        (merged_df["StartPos"] <= merged_df["start"]) &
        (merged_df["EndPos"] >= merged_df["end"])
    ]
    
    retention_rate = (filtered_df.shape[0] / merged_df.shape[0]) * 100 if merged_df.shape[0] > 0 else 0
    logger.info(f"Filtrage effectué: {filtered_df.shape[0]} lignes conservées ({retention_rate:.2f}%)")
    
    return merged_df, filtered_df


def count_terms_per_sequence(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """
    Groupe les données par séquence et compte le nombre de termes cliniques
    dans chaque séquence.
    
    Args:
        filtered_df: DataFrame filtré contenant les correspondances séquence-terme
        
    Returns:
        DataFrame agrégé avec le compte de termes par séquence
    """
    # Colonnes à utiliser pour le regroupement
    groupby_columns = ["Document", "SequenceNumber", "StartPos", "EndPos", "Sequence"]
    
    # Regroupement et comptage
    grouped_df = filtered_df.groupby(groupby_columns, as_index=False).agg(
        ClinicalTermCount=("cui", "count")
    )
    
    logger.info(f"Agrégation effectuée: {grouped_df.shape[0]} séquences contiennent des termes")
    
    # Statistiques sur le nombre de termes par séquence
    term_counts = grouped_df["ClinicalTermCount"]
    logger.info(f"Statistiques des termes par séquence:")
    logger.info(f"  Moyenne: {term_counts.mean():.2f}")
    logger.info(f"  Médiane: {term_counts.median()}")
    logger.info(f"  Maximum: {term_counts.max()}")
    logger.info(f"  Minimum: {term_counts.min()}")
    
    return grouped_df


def save_results(df: pd.DataFrame, output_path: str) -> None:
    """
    Enregistre les résultats dans un fichier CSV.
    
    Args:
        df: DataFrame à enregistrer
        output_path: Chemin du fichier de sortie
        
    Raises:
        Exception: Si l'enregistrement échoue
    """
    try:
        df.to_csv(output_path, index=False)
        logger.info(f"Résultats enregistrés avec succès dans: {output_path}")
    except Exception as e:
        logger.error(f"Erreur lors de l'enregistrement des résultats: {e}")
        raise


def main():
    """
    Fonction principale qui coordonne le flux d'exécution du script.
    """
    start_time = time.perf_counter()
    
    # Chemins des fichiers
    terms_path = r"C:\Users\Mega-Pc\Desktop\Stage\investigation\dataset_unique_par_fichier.xlsx"
    sequences_path = r"C:\Users\Mega-Pc\Desktop\Stage\doc_sequences_multi.csv"
    output_path = r"C:\Users\Mega-Pc\Desktop\Stage\merged_multi_sequence_term_count.csv"
    
    try:
        # 1. Chargement des données
        logger.info("Démarrage du processus d'analyse...")
        df_terms = load_terms_dataset(terms_path)
        df_sequences = load_sequences_dataset(sequences_path)
        
        # 2. Fusion et filtrage des données
        merged_df, filtered_df = merge_and_filter_datasets(df_sequences, df_terms)
        
        # 3. Comptage des termes par séquence
        result_df = count_terms_per_sequence(filtered_df)
        
        # 4. Enregistrement des résultats
        save_results(result_df, output_path)
        
        # 5. Affichage d'un aperçu des résultats
        print("\nAperçu des résultats:")
        print(result_df.head())
        
        end_time = time.perf_counter()
        logger.info(f"Traitement terminé en {end_time - start_time:.2f} secondes")
        
    except Exception as e:
        logger.critical(f"Erreur critique lors de l'exécution: {e}")
        raise


if __name__ == "__main__":
    # Configuration du logger
    logger = configure_logging()
    
    # Exécution du script
    main()