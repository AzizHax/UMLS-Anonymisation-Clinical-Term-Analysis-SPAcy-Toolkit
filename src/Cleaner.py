#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script d'extraction des entrées en anglais et français du fichier MRCONSO.RRF de l'UMLS.

Ce script filtre le fichier MRCONSO.RRF pour n'en extraire que les lignes
correspondant aux langues anglaise (ENG) et française (FRE).
"""

import csv
import sys
import os
import time
from pathlib import Path


def set_csv_field_size_limit():
    """
    Ajuste la limite de taille des champs pour éviter l'erreur
    "Python int too large to convert to C long".
    
    Le script part de sys.maxsize et réduit progressivement la valeur
    en cas d'OverflowError, jusqu'à trouver une valeur acceptable.
    
    Returns:
        int: La limite de taille finalement appliquée
    """
    max_limit = sys.maxsize
    decrement_factor = 10  # On divise par 10 à chaque fois si nécessaire.
    
    while True:
        try:
            csv.field_size_limit(max_limit)
            print(f"Limite de taille de champ fixée à : {max_limit}")
            return max_limit
        except OverflowError:
            max_limit = int(max_limit / decrement_factor)


def extract_languages(input_path, output_path, languages=None):
    """
    Lit le fichier MRCONSO.RRF et filtre les lignes selon les langues spécifiées.
    
    Args:
        input_path (str): Chemin vers le fichier original MRCONSO.RRF.
        output_path (str): Chemin du fichier de sortie contenant les lignes filtrées.
        languages (list): Liste des codes de langue à extraire (par défaut: ['ENG', 'FRE']).
    
    Returns:
        tuple: (nombre total de lignes traitées, nombre de lignes extraites)
    """
    if languages is None:
        languages = ['ENG', 'FRE']
    
    # Conversion en majuscules pour éviter les problèmes de casse
    languages = [lang.upper() for lang in languages]
    
    # Ajuste la limite de taille des champs pour éviter l'erreur
    set_csv_field_size_limit()
    
    # Création du répertoire de sortie si nécessaire
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Compteurs pour les statistiques
    total_rows = 0
    extracted_rows = 0
    start_time = time.time()
    
    try:
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8', newline='') as outfile:
            
            reader = csv.reader(infile, delimiter='|')
            writer = csv.writer(outfile, delimiter='|')
            
            for row in reader:
                total_rows += 1
                
                # Affichage périodique de la progression
                if total_rows % 1000000 == 0:
                    elapsed = time.time() - start_time
                    print(f"Traité {total_rows:,} lignes, extrait {extracted_rows:,} en {elapsed:.2f} secondes")
                
                if row and len(row) > 1:
                    language = row[1].strip().upper()
                    if language in languages:
                        writer.writerow(row)
                        extracted_rows += 1
    
    except Exception as e:
        print(f"Erreur lors du traitement du fichier: {e}")
        return total_rows, extracted_rows
    
    return total_rows, extracted_rows


def main():
    """
    Fonction principale qui traite les arguments et exécute l'extraction.
    """
    # Chemins des fichiers (à adapter selon le contexte)
    input_file = Path("C:/Users/Mega-Pc/Desktop/conso/MRCONSO.RRF")
    output_file = Path("C:/Users/Mega-Pc/Desktop/Stage/clean_data/MRCONSOFRENG.RRF")
    
    # Vérification de l'existence du fichier d'entrée
    if not input_file.exists():
        print(f"ERREUR: Le fichier d'entrée '{input_file}' n'existe pas.")
        return 1
    
    print(f"Début de l'extraction des langues ENG et FRE depuis '{input_file}'")
    start_time = time.time()
    
    total_rows, extracted_rows = extract_languages(str(input_file), str(output_file))
    
    elapsed = time.time() - start_time
    print(f"\nExtraction terminée en {elapsed:.2f} secondes.")
    print(f"Lignes traitées: {total_rows:,}")
    print(f"Lignes extraites: {extracted_rows:,} ({extracted_rows/total_rows*100:.2f}% du total)")
    print(f"Les lignes en anglais et en français ont été enregistrées dans '{output_file}'.")
    
    # Vérification de la création du fichier de sortie
    if Path(output_file).exists() and Path(output_file).stat().st_size > 0:
        print(f"Taille du fichier de sortie: {Path(output_file).stat().st_size / (1024*1024):.2f} Mo")
    else:
        print("ATTENTION: Le fichier de sortie semble vide ou n'a pas été créé correctement.")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())