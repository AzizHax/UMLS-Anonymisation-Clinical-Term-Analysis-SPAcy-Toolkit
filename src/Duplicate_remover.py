#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script d'extraction de termes uniques par fichier.

Ce script traite un fichier CSV contenant des termes extraits de multiples documents,
calcule leur fréquence d'apparition dans chaque fichier, puis crée un nouveau dataset
ne contenant que la première occurrence de chaque terme unique par fichier.

Le résultat est sauvegardé dans un fichier Excel pour analyse ultérieure.
"""

import os
import pandas as pd
import time
import logging
from pathlib import Path


def setup_logging():
    """Configure le système de journalisation pour le script."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()  # Affichage dans la console
        ]
    )
    return logging.getLogger(__name__)


def charger_donnees(chemin_csv, separateur=",", encodage="utf-8"):
    """
    Charge les données depuis un fichier CSV.
    
    Args:
        chemin_csv (str): Chemin vers le fichier CSV contenant les données
        separateur (str): Séparateur utilisé dans le fichier CSV
        encodage (str): Encodage du fichier CSV
        
    Returns:
        pandas.DataFrame: DataFrame contenant les données chargées
    """
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(chemin_csv):
        raise FileNotFoundError(f"Le fichier CSV {chemin_csv} n'existe pas.")
    
    start_time = time.time()
    logger.info(f"Chargement du fichier CSV: {chemin_csv}")
    
    try:
        df = pd.read_csv(chemin_csv, sep=separateur, encoding=encodage)
        
        # Statistiques sur les données chargées
        nb_lignes, nb_colonnes = df.shape
        logger.info(f"Données chargées: {nb_lignes} lignes, {nb_colonnes} colonnes")
        
        if 'filename' not in df.columns or 'term' not in df.columns:
            logger.warning("Les colonnes 'filename' ou 'term' sont absentes du fichier CSV.")
            colonnes_disponibles = ', '.join(df.columns)
            logger.info(f"Colonnes disponibles: {colonnes_disponibles}")
        
        nb_fichiers = df['filename'].nunique() if 'filename' in df.columns else 0
        nb_termes = df['term'].nunique() if 'term' in df.columns else 0
        logger.info(f"Données contenant {nb_fichiers} fichiers uniques et {nb_termes} termes uniques")
        
        elapsed_time = time.time() - start_time
        logger.info(f"Chargement terminé en {elapsed_time:.2f} secondes")
        
        return df
        
    except UnicodeDecodeError:
        logger.error(f"Erreur d'encodage. Tentative avec latin-1...")
        df = pd.read_csv(chemin_csv, sep=separateur, encoding="latin-1")
        logger.info("Chargement réussi avec encodage latin-1")
        return df
    except Exception as e:
        logger.error(f"Erreur lors du chargement du fichier CSV: {e}")
        raise


def calculer_frequences(df):
    """
    Calcule la fréquence d'apparition de chaque terme dans chaque fichier.
    
    Args:
        df (pandas.DataFrame): DataFrame contenant les colonnes 'filename' et 'term'
        
    Returns:
        pandas.DataFrame: DataFrame avec la colonne 'frequency' ajoutée
    """
    logger = logging.getLogger(__name__)
    logger.info("Calcul des fréquences d'apparition des termes par fichier...")
    
    start_time = time.time()
    
    # Vérification des colonnes requises
    if 'filename' not in df.columns or 'term' not in df.columns:
        logger.error("Les colonnes 'filename' et 'term' sont requises pour calculer les fréquences")
        return df
    
    # Calcul des fréquences
    df['frequency'] = df.groupby(['filename', 'term'])['term'].transform('count')
    
    # Statistiques sur les fréquences
    freq_mean = df['frequency'].mean()
    freq_max = df['frequency'].max()
    freq_min = df['frequency'].min()
    
    logger.info(f"Fréquence moyenne: {freq_mean:.2f}, min: {freq_min}, max: {freq_max}")
    logger.info(f"Calcul des fréquences terminé en {time.time() - start_time:.2f} secondes")
    
    return df


def extraire_termes_uniques(df):
    """
    Pour chaque fichier, ne conserve que la première occurrence de chaque terme.
    
    Args:
        df (pandas.DataFrame): DataFrame contenant les colonnes 'filename' et 'term'
        
    Returns:
        pandas.DataFrame: DataFrame filtré avec uniquement les premières occurrences
    """
    logger = logging.getLogger(__name__)
    logger.info("Extraction des termes uniques par fichier...")
    
    start_time = time.time()
    
    # Nombre d'entrées avant filtrage
    nb_lignes_avant = len(df)
    
    # Groupement par fichier et élimination des doublons de termes
    df_unique = df.groupby('filename', as_index=False).apply(
        lambda x: x.drop_duplicates(subset='term', keep='first')
    ).reset_index(drop=True)
    
    # Nombre d'entrées après filtrage
    nb_lignes_apres = len(df_unique)
    
    # Statistiques sur la réduction
    reduction = (1 - nb_lignes_apres / nb_lignes_avant) * 100 if nb_lignes_avant > 0 else 0
    
    logger.info(f"Réduction de {nb_lignes_avant} à {nb_lignes_apres} entrées ({reduction:.2f}% de réduction)")
    logger.info(f"Extraction des termes uniques terminée en {time.time() - start_time:.2f} secondes")
    
    return df_unique


def sauvegarder_excel(df, chemin_excel, nom_feuille="Extraction_Unique"):
    """
    Sauvegarde le DataFrame dans un fichier Excel.
    
    Args:
        df (pandas.DataFrame): DataFrame à sauvegarder
        chemin_excel (str): Chemin pour le fichier Excel de sortie
        nom_feuille (str): Nom de la feuille Excel
        
    Returns:
        str: Chemin du fichier Excel sauvegardé
    """
    logger = logging.getLogger(__name__)
    
    # Création du répertoire parent si nécessaire
    repertoire = os.path.dirname(chemin_excel)
    if repertoire and not os.path.exists(repertoire):
        os.makedirs(repertoire)
        logger.info(f"Répertoire créé: {repertoire}")
    
    start_time = time.time()
    logger.info(f"Sauvegarde du DataFrame dans {chemin_excel}...")
    
    try:
        with pd.ExcelWriter(chemin_excel, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name=nom_feuille, index=False)
        
        taille_fichier = os.path.getsize(chemin_excel) / (1024 * 1024)  # Taille en Mo
        logger.info(f"Sauvegarde réussie. Taille du fichier: {taille_fichier:.2f} Mo")
        logger.info(f"Sauvegarde terminée en {time.time() - start_time:.2f} secondes")
        
        return chemin_excel
        
    except Exception as e:
        logger.error(f"Erreur lors de la sauvegarde: {e}")
        raise


def afficher_apercu(df, n=10):
    """
    Affiche un aperçu des données avec un nombre spécifié de lignes.
    
    Args:
        df (pandas.DataFrame): DataFrame à afficher
        n (int): Nombre de lignes à afficher
    """
    logger = logging.getLogger(__name__)
    
    # Aperçu des données
    logger.info(f"\nAperçu des {min(n, len(df))} premières lignes:")
    print("\n" + df.head(n).to_string(index=False))
    
    # Statistiques supplémentaires
    if 'filename' in df.columns:
        fichiers_top = df['filename'].value_counts().head(5)
        logger.info("\nTop 5 des fichiers par nombre de termes uniques:")
        for fichier, count in fichiers_top.items():
            print(f" - {fichier}: {count} termes")
    
    if 'term' in df.columns and 'frequency' in df.columns:
        termes_top = df.nlargest(5, 'frequency')
        logger.info("\nTop 5 des termes par fréquence:")
        for _, row in termes_top.iterrows():
            print(f" - '{row['term']}' dans {row['filename']}: {row['frequency']} occurrences")


def main():
    """Fonction principale exécutant le pipeline de traitement complet."""
    # Configuration du logger
    logger = setup_logging()
    logger.info("Démarrage du script d'extraction de termes uniques par fichier")
    
    # Chemins des fichiers
    chemin_csv = Path("C:/Users/Mega-Pc/Desktop/Stage/Extraction_data/extractions_test.csv")
    repertoire_sortie = Path("C:/Users/Mega-Pc/Desktop/Stage/investigation")
    chemin_excel = repertoire_sortie / "dataset_unique_par_fichier.xlsx"
    
    try:
        # 1. Chargement des données
        df = charger_donnees(chemin_csv)
        
        # 2. Calcul des fréquences
        df = calculer_frequences(df)
        
        # 3. Extraction des termes uniques par fichier
        df_unique = extraire_termes_uniques(df)
        
        # 4. Sauvegarde du résultat
        chemin_sauvegarde = sauvegarder_excel(df_unique, chemin_excel)
        
        # 5. Affichage de l'aperçu
        afficher_apercu(df_unique)
        
        logger.info(f"\nTraitement terminé avec succès.")
        logger.info(f"Le dataset traité a été sauvegardé dans: {chemin_sauvegarde}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Erreur lors de l'exécution: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())