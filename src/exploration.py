#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script d'extraction et d'analyse de concepts médicaux
----------------------------------------------------
Ce script permet de traiter un fichier CSV contenant des concepts médicaux,
d'identifier leur fréquence d'apparition, de distinguer les concepts uniques 
des doublons, et d'exporter les résultats dans un fichier Excel structuré.

Auteur: Aziz BEN AMMAR
Date: 17 avril 2025
"""

import os
import pandas as pd
from typing import List, Any


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Charge les données depuis un fichier CSV.
    
    Args:
        filepath: Chemin vers le fichier CSV source
    
    Returns:
        DataFrame pandas contenant les données chargées
    """
    print(f"Chargement du fichier: {filepath}")
    return pd.read_csv(filepath, sep=",", encoding="utf-8")


def calculate_term_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule la fréquence d'apparition de chaque concept et
    l'ajoute au DataFrame d'origine.
    
    Args:
        df: DataFrame contenant les concepts à analyser
    
    Returns:
        DataFrame avec une colonne 'frequency' ajoutée
    """
    frequency_df = df['term'].value_counts().reset_index()
    frequency_df.columns = ['term', 'frequency']
    
    # Fusion avec le DataFrame original pour avoir la fréquence sur chaque ligne
    return df.merge(frequency_df, on='term')


def separate_unique_and_duplicates(df: pd.DataFrame) -> tuple:
    """
    Sépare les concepts uniques des concepts doublons.
    
    Args:
        df: DataFrame avec les colonnes 'term', 'cui' et 'frequency'
    
    Returns:
        Tuple de deux DataFrames (concepts uniques, concepts doublons groupés)
    """
    # Extraction des concepts uniques (fréquence = 1)
    unique_concepts = df[df['frequency'] == 1].drop_duplicates(subset=['term'])[['term', 'cui']]
    
    # Extraction et regroupement des concepts doublons (fréquence > 1)
    duplicates = df[df['frequency'] > 1]
    grouped_duplicates = duplicates.groupby('term').agg(
        frequency=('frequency', 'first'),
        cuis=('cui', lambda x: list(x))
    ).reset_index()
    
    # Tri des concepts doublons par ordre décroissant de fréquence
    grouped_duplicates = grouped_duplicates.sort_values(by='frequency', ascending=False)
    
    return unique_concepts, grouped_duplicates


def save_to_excel(unique_df: pd.DataFrame, duplicate_df: pd.DataFrame, filename: str) -> None:
    """
    Enregistre deux DataFrames dans un fichier Excel avec deux feuilles distinctes.
    
    Args:
        unique_df: DataFrame contenant les concepts uniques
        duplicate_df: DataFrame contenant les concepts doublons groupés
        filename: Nom du fichier Excel de sortie
    """
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        unique_df.to_excel(writer, sheet_name='Concepts_Uniques', index=False)
        duplicate_df.to_excel(writer, sheet_name='Concepts_Doublons', index=False)
    print(f"Le fichier '{filename}' a été enregistré avec succès.")


def display_results(unique_df: pd.DataFrame, duplicate_df: pd.DataFrame) -> None:
    """
    Affiche les résultats d'analyse des concepts.
    
    Args:
        unique_df: DataFrame des concepts uniques
        duplicate_df: DataFrame des concepts doublons groupés
    """
    print("\n===== RÉSULTATS D'ANALYSE =====")
    print(f"Nombre de concepts uniques: {len(unique_df)}")
    print(f"Nombre de concepts avec doublons: {len(duplicate_df)}")
    
    print("\nAperçu des concepts uniques:")
    print(unique_df.head(5).to_string(index=False))
    
    print("\nAperçu des concepts doublons (triés par fréquence):")
    print(duplicate_df.head(5).to_string(index=False))


def main():
    """
    Fonction principale qui coordonne l'exécution du script.
    """
    # 1. Configuration des chemins
    input_path = "C://Users//Mega-Pc//Desktop//Stage//Extraction_data//extractions_test.csv"
    output_dir = "C://Users//Mega-Pc//Desktop//Stage"
    output_file = os.path.join(output_dir, "resultats_concepts.xlsx")
    
    # 2. Chargement et traitement des données
    df = load_dataset(input_path)
    df_with_frequency = calculate_term_frequency(df)
    
    # 3. Séparation des concepts uniques et doublons
    unique_concepts, duplicate_concepts = separate_unique_and_duplicates(df_with_frequency)
    
    # 4. Enregistrement des résultats
    save_to_excel(unique_concepts, duplicate_concepts, output_file)
    
    # 5. Affichage des résultats pour vérification
    display_results(unique_concepts, duplicate_concepts)


if __name__ == "__main__":
    main()