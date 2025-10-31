#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script de Visualisation des Termes Cliniques par Taille de Séquence
-------------------------------------------------------------------

Ce script analyse la relation entre la taille des séquences textuelles
et la fréquence d'apparition des termes cliniques. Il produit deux
visualisations principales:

1. Un graphique linéaire montrant la moyenne des termes cliniques en fonction 
   de la taille des séquences
2. Un diagramme en boîte (boxplot) illustrant la distribution des termes 
   cliniques pour chaque taille de séquence

Ces visualisations aident à comprendre comment la densité de terminologie
clinique varie selon la longueur des segments de texte analysés.


"""

import pandas as pd
import matplotlib.pyplot as plt
import logging
import time
import numpy as np
from typing import List, Tuple, Optional


def configure_logging(log_file: str = 'graph_generation.log') -> logging.Logger:
    """
    Configure le système de journalisation.
    
    Args:
        log_file: Chemin du fichier journal
        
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


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Charge le jeu de données à partir d'un fichier CSV.
    
    Le fichier doit contenir au minimum les colonnes:
    Document, SequenceNumber, StartPos, EndPos, Sequence, ClinicalTermCount
    
    Args:
        file_path: Chemin vers le fichier CSV
        
    Returns:
        DataFrame pandas contenant les données
        
    Raises:
        Exception: Si le chargement échoue
    """
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Jeu de données chargé avec succès: {df.shape[0]} entrées")
        
        # Vérification des colonnes requises
        required_columns = ["Document", "SequenceNumber", "Sequence", "ClinicalTermCount"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            error_msg = f"Colonnes requises manquantes: {missing_columns}"
            logger.error(error_msg)
            raise ValueError(error_msg)
            
        return df
    except Exception as e:
        logger.error(f"Erreur lors du chargement du jeu de données: {e}")
        raise


def calculate_sequence_length(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule la longueur de chaque séquence textuelle.
    
    Args:
        df: DataFrame contenant une colonne 'Sequence'
        
    Returns:
        DataFrame avec la colonne 'SeqLength' ajoutée
    """
    df["SeqLength"] = df["Sequence"].apply(len)
    
    # Log des statistiques de longueur
    length_stats = df["SeqLength"].describe()
    logger.info(f"Statistiques de longueur des séquences:")
    logger.info(f"  Moyenne: {length_stats['mean']:.2f}")
    logger.info(f"  Minimum: {length_stats['min']}")
    logger.info(f"  Maximum: {length_stats['max']}")
    logger.info(f"  Nombre de tailles uniques: {df['SeqLength'].nunique()}")
    
    return df


def create_average_terms_chart(df: pd.DataFrame, output_path: str) -> None:
    """
    Crée un graphique linéaire de la moyenne des termes cliniques 
    en fonction de la taille des séquences.
    
    Args:
        df: DataFrame avec les colonnes 'SeqLength' et 'ClinicalTermCount'
        output_path: Chemin où sauvegarder le graphique
        
    Raises:
        Exception: Si la génération du graphique échoue
    """
    try:
        # Groupement par taille de séquence et calcul de la moyenne
        grouped_mean = df.groupby("SeqLength")["ClinicalTermCount"].mean().reset_index()
        logger.info(f"Calcul de la moyenne des termes par taille: {len(grouped_mean)} points de données")
        
        # Création du graphique
        plt.figure(figsize=(12, 7))
        plt.plot(grouped_mean["SeqLength"], grouped_mean["ClinicalTermCount"],
                 marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=6)
        
        # Ajout des étiquettes et du titre
        plt.xlabel("Taille de la séquence (caractères)", fontsize=12)
        plt.ylabel("Moyenne de termes cliniques", fontsize=12)
        plt.title("Relation entre la taille des séquences et la moyenne des termes cliniques", 
                  fontsize=14, fontweight='bold')
        
        # Amélioration de l'apparence
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        
        # Ajout d'une annotation avec les statistiques
        max_point = grouped_mean.loc[grouped_mean["ClinicalTermCount"].idxmax()]
        plt.annotate(f"Maximum: {max_point['ClinicalTermCount']:.2f}",
                    xy=(max_point["SeqLength"], max_point["ClinicalTermCount"]),
                    xytext=(10, -30), textcoords="offset points",
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2"))
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        logger.info(f"Graphique de moyenne généré et sauvegardé: {output_path}")
        
    except Exception as e:
        logger.error(f"Erreur lors de la création du graphique de moyenne: {e}")
        raise


def create_boxplot_chart(df: pd.DataFrame, output_path: str) -> None:
    """
    Crée un diagramme en boîte (boxplot) de la distribution des termes cliniques
    pour chaque taille de séquence.
    
    Args:
        df: DataFrame avec les colonnes 'SeqLength' et 'ClinicalTermCount'
        output_path: Chemin où sauvegarder le graphique
        
    Raises:
        Exception: Si la génération du graphique échoue
    """
    try:
        # Récupération des tailles de séquence uniques
        unique_lengths = sorted(df["SeqLength"].unique())
        logger.info(f"Création du boxplot pour {len(unique_lengths)} tailles de séquence différentes")
        
        # Préparation des données pour le boxplot
        data_boxplot = [df[df["SeqLength"] == length]["ClinicalTermCount"] for length in unique_lengths]
        
        # Création du graphique
        plt.figure(figsize=(14, 8))
        
        # Personnalisation des couleurs
        boxprops = dict(linestyle='-', linewidth=1.5, color='#1f77b4')
        flierprops = dict(marker='o', markerfacecolor='#ff7f0e', markersize=5, linestyle='none')
        medianprops = dict(linestyle='-', linewidth=2.5, color='#d62728')
        whiskerprops = dict(linestyle='--', linewidth=1.5, color='#1f77b4')
        capprops = dict(linestyle='-', linewidth=1.5, color='#1f77b4')
        
        # Création du boxplot
        bp = plt.boxplot(data_boxplot, patch_artist=True, labels=unique_lengths,
                        boxprops=boxprops, flierprops=flierprops, medianprops=medianprops,
                        whiskerprops=whiskerprops, capprops=capprops)
        
        # Personnalisation des boîtes
        for box in bp['boxes']:
            box.set(facecolor='#abd0e6', alpha=0.8)
        
        # Ajout des étiquettes et du titre
        plt.xlabel("Taille de la séquence (caractères)", fontsize=12)
        plt.ylabel("Nombre de termes cliniques par séquence", fontsize=12)
        plt.title("Distribution des termes cliniques en fonction de la taille des séquences", 
                 fontsize=14, fontweight='bold')
        
        # Amélioration de l'apparence
        plt.grid(True, axis="y", linestyle="--", alpha=0.7)
        plt.xticks(rotation=45 if len(unique_lengths) > 10 else 0, fontsize=10)
        plt.yticks(fontsize=10)
        
        # Ajout d'une annotation explicative
        plt.figtext(0.02, 0.02, 
                  "Note: Les boîtes représentent les quartiles Q1-Q3, la ligne centrale est la médiane.\n"
                  "Les moustaches s'étendent jusqu'aux valeurs extrêmes non aberrantes.", 
                  fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        logger.info(f"Diagramme en boîte généré et sauvegardé: {output_path}")
        
    except Exception as e:
        logger.error(f"Erreur lors de la création du diagramme en boîte: {e}")
        raise


def generate_statistics_summary(df: pd.DataFrame) -> None:
    """
    Génère et affiche un résumé statistique des données.
    
    Args:
        df: DataFrame contenant les données d'analyse
    """
    logger.info("Génération du résumé statistique:")
    
    # Statistiques globales
    total_sequences = df.shape[0]
    total_terms = df["ClinicalTermCount"].sum()
    avg_terms_per_seq = df["ClinicalTermCount"].mean()
    
    logger.info(f"Nombre total de séquences analysées: {total_sequences}")
    logger.info(f"Nombre total de termes cliniques: {total_terms}")
    logger.info(f"Moyenne globale de termes par séquence: {avg_terms_per_seq:.2f}")
    
    # Statistiques par taille de séquence
    size_stats = df.groupby("SeqLength").agg(
        count=("ClinicalTermCount", "count"),
        avg_terms=("ClinicalTermCount", "mean"),
        max_terms=("ClinicalTermCount", "max"),
        min_terms=("ClinicalTermCount", "min"),
        std_dev=("ClinicalTermCount", "std")
    ).reset_index()
    
    # Identification de la taille optimale (celle avec le plus de termes en moyenne)
    optimal_size = size_stats.loc[size_stats["avg_terms"].idxmax()]
    logger.info(f"Taille de séquence optimale: {optimal_size['SeqLength']} caractères")
    logger.info(f"  - Moyenne de termes: {optimal_size['avg_terms']:.2f}")
    logger.info(f"  - Écart-type: {optimal_size['std_dev']:.2f}")


def main():
    """
    Fonction principale qui coordonne le flux d'exécution du script.
    """
    start_time = time.perf_counter()
    
    # Chemins des fichiers
    input_csv = r"C:\Users\Mega-Pc\Desktop\Stage\merged_multi_sequence_term_count.csv"
    output_mean_chart = r"C:\Users\Mega-Pc\Desktop\Stage\average_terms_vs_seq_length.png"
    output_boxplot_chart = r"C:\Users\Mega-Pc\Desktop\Stage\boxplot_terms_per_sequence.png"
    
    try:
        logger.info("Démarrage de l'analyse et de la génération des graphiques...")
        
        # 1. Chargement du jeu de données
        df = load_dataset(input_csv)
        
        # 2. Calcul de la longueur des séquences
        df = calculate_sequence_length(df)
        
        # 3. Génération des statistiques
        generate_statistics_summary(df)
        
        # 4. Création du graphique de moyenne
        create_average_terms_chart(df, output_mean_chart)
        
        # 5. Création du diagramme en boîte
        create_boxplot_chart(df, output_boxplot_chart)
        
        end_time = time.perf_counter()
        logger.info(f"Processus terminé avec succès en {end_time - start_time:.2f} secondes")
        
    except Exception as e:
        logger.critical(f"Erreur critique lors de l'exécution: {e}")
        raise


if __name__ == "__main__":
    # Configuration du logger
    logger = configure_logging()
    
    # Exécution du script
    main()