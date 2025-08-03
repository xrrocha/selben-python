#
# The complete, unified, and self-contained pipeline for cleaning and clustering
# school names, developed through an iterative, collaborative process.
#
# This final version incorporates all refined theories and fixes all identified bugs.
#
# The pipeline executes our full, refined theory:
#   1. GLOBAL ANALYSIS:
#      - Performs precise, ñ-aware normalization on all names from all files.
#      - Identifies high-confidence filler words using statistics and a local LLM.
#      - Generates a comprehensive typo map using a Phonetic + Lexical approach.
#   2. CANONICALIZATION:
#      - Applies the global typo map and scrubs fillers.
#      - Alphabetically sorts the remaining words to create a canonical key.
#   3. PARTITIONED CLUSTERING:
#      - Iterates through each geographical location.
#      - Performs efficient, deduplicated TF-IDF + HDBSCAN clustering.
#      - Saves results for each location to a separate file in the format:
#        cluster_index<TAB>raw_name
#

import re
import os
import glob
import pandas as pd
import numpy as np
import hdbscan
import Levenshtein
import ollama
from collections import Counter, defaultdict
from tqdm import tqdm
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer # <-- FIX: Correctly imported TfidfVectorizer
from fonetika.metaphone import Metaphone

# --- STAGE 0: PRECISE NORMALIZATION ---
def normalize_name(raw_name: str) -> str:
    mappings = {'Á': 'A', 'É': 'E', 'Í': 'I', 'Ó': 'O', 'Ú': 'U', 'Ü': 'U'}
    name = str(raw_name).upper().strip()
    for accented, unaccented in mappings.items():
        name = name.replace(accented, unaccented)
    name = re.sub(r'[^A-Z0-9\sÑ]', '', name)
    return ' '.join(name.split()).lower()

# --- STAGE 1: GLOBAL FILLER WORD IDENTIFICATION ---
def classify_words_with_local_llm(candidate_words, model_name='llama3:8b'):
    print(f"\n--- Sending {len(candidate_words)} candidates to local LLM ({model_name})... ---")
    all_classifications = {}
    try:
        prompt = f"""You are an expert linguist. Classify each word into one category: FILLER, MODIFIER, NAME, LOCATION, or OTHER. Provide your response as a simple list of WORD: CATEGORY pairs, and nothing else. Classify: {', '.join(candidate_words)}"""
        response = ollama.chat(model=model_name, messages=[{'role': 'user', 'content': prompt}], options={'temperature': 0.0})
        content = response['message']['content']
        for line in content.split('\n'):
            if ':' in line:
                try:
                    word, category = line.split(':', 1)
                    all_classifications[word.strip()] = category.strip().upper()
                except ValueError: continue
    except Exception as e:
        print(f"An error occurred during API call: {e}. Aborting LLM classification.")
        return {word: 'OTHER' for word in candidate_words}
    return all_classifications

def identify_global_fillers(all_names):
    print("--- STAGE 1: Identifying Global Filler Words ---")
    vectorizer = CountVectorizer(max_df=0.95, min_df=10)
    X = vectorizer.fit_transform(all_names)
    term_counts = np.asarray(X.sum(axis=0)).ravel()
    vocab = vectorizer.get_feature_names_out()
    stats_df = pd.DataFrame({'word': vocab, 'term_freq': term_counts})
    term_freq_threshold = stats_df['term_freq'].quantile(0.995)
    candidate_df = stats_df[stats_df['term_freq'] > term_freq_threshold].copy()
    classifications = classify_words_with_local_llm(list(candidate_df['word']))
    candidate_df['classification'] = candidate_df['word'].map(classifications)
    final_fillers = set(candidate_df[candidate_df['classification'] == 'FILLER']['word'])
    print(f"\nStage 1 Complete. Identified {len(final_fillers)} global filler words.")
    return final_fillers

# --- STAGE 2: GLOBAL TYPO CORRECTION MAP GENERATION ---
def normalized_levenshtein(s1, s2):
    if not s1 and not s2: return 1.0
    return 1 - (Levenshtein.distance(s1, s2) / max(len(s1), len(s2), 1))

def is_confirmed_typo(base, typo, counts, docs, co_occurrence):
    base_count = counts.get(base, 1)
    typo_count = counts.get(typo, 0)
    if (typo_count / base_count) >= 0.1: return False
    if len(docs[base].intersection(docs[typo])) > 0: return False
    if not co_occurrence[typo].issubset(co_occurrence[base]): return False
    return True

def generate_global_typo_map(names):
    print("\n--- STAGE 2: Generating Global Typo Map ---")
    word_counts = Counter(' '.join(names).split())
    vocabulary_set = set(word_counts.keys())
    docs_with_word = defaultdict(set)
    co_occurrence_map = defaultdict(set)
    for i, name in enumerate(tqdm(names, desc="Building co-occurrence map")):
        words_in_name = set(name.split())
        for word in words_in_name:
            docs_with_word[word].add(i)
            co_occurrence_map[word].update(words_in_name - {word})

    metaphone = Metaphone()
    phonetic_codes = {word: metaphone.transform(word) for word in tqdm(vocabulary_set, desc="Encoding phonetics")}
    base_forms = {word for word, count in word_counts.items() if count > 5}
    typo_candidates = {word for word, count in word_counts.items() if count <= 5}
    potential_pairs = set()
    alphabet = 'abcdefghijklmnopqrstuvwxyzñ'
    
    for base in tqdm(base_forms, desc="Generating lexical edits"):
        splits = [(base[:i], base[i:]) for i in range(len(base) + 1)]
        edits = set([L + R[1:] for L, R in splits if R] + [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1] + [L + c + R[1:] for L, R in splits if R for c in alphabet] + [L + c + R for L, R in splits for c in alphabet])
        for edit in edits:
            if edit in typo_candidates: potential_pairs.add((base, edit))

    phonetic_base_map = {phonetic_codes[word]: word for word in base_forms if phonetic_codes.get(word)}
    for typo in tqdm(typo_candidates, desc="Checking phonetic similarity"):
        typo_code = phonetic_codes.get(typo)
        if not typo_code: continue
        for base_code, base_word in phonetic_base_map.items():
            if normalized_levenshtein(typo_code, base_code) > 0.85:
                potential_pairs.add((base_word, typo))

    final_typo_map = {}
    for base, typo in tqdm(potential_pairs, desc="Confirming typos"):
        if is_confirmed_typo(base, typo, word_counts, docs_with_word, co_occurrence_map):
            final_typo_map[typo] = base
            
    print(f"\nStage 2 Complete. Found {len(final_typo_map)} confirmed typos.")
    return final_typo_map

# --- STAGE 3: CANONICALIZATION ---
def canonicalize_dataset(df, filler_words, typo_map):
    print("\n--- STAGE 3: Applying Final Canonicalization ---")
    
    def canonicalize_row(row):
        words = row['normalized_name'].split()
        corrected_words = [typo_map.get(word, word) for word in words]
        content_words = [word for word in corrected_words if word not in filler_words]
        return ' '.join(sorted(content_words))
        
    tqdm.pandas(desc="Canonicalizing names")
    df['canonical_name'] = df.progress_apply(canonicalize_row, axis=1)
    
    print("Canonicalization complete.")
    return df

# --- STAGE 4: PARTITIONED CLUSTERING ---
def cluster_partition(partition_df):
    unique_canonical_names = partition_df['canonical_name'].unique().tolist()
    if len(unique_canonical_names) < 3:
        return {name: -1 for name in unique_canonical_names}

    vectorizer = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(unique_canonical_names)
    
    clusterer = hdbscan.HDBSCAN(min_cluster_size=3, metric='euclidean', cluster_selection_method='eom', core_dist_n_jobs=-1)
    clusters = clusterer.fit_predict(tfidf_matrix.toarray())
    
    return {name: cluster_id for name, cluster_id in zip(unique_canonical_names, clusters)}

# --- MAIN EXECUTION ---
if __name__ == '__main__':
    # --- GLOBAL ANALYSIS ---
    school_names_dir = 'school-names'
    all_files = glob.glob(os.path.join(school_names_dir, '090105.tsv'))
    # all_files = glob.glob(os.path.join(school_names_dir, '[0-9]*.tsv'))
    
    print(f"Found {len(all_files)} geographical data files.")
    df_list = []
    for filepath in tqdm(all_files, desc="Reading all files"):
        try:
            df_part = pd.read_csv(filepath, sep='\t', header=None, names=['geo_code', 'raw_name', 'count'], on_bad_lines='skip')
            df_list.append(df_part)
        except Exception as e:
            print(f"Could not read {filepath}: {e}")
            
    master_df = pd.concat(df_list, ignore_index=True)
    master_df['normalized_name'] = master_df['raw_name'].astype(str).apply(normalize_name)
    
    filler_words = identify_global_fillers(master_df['normalized_name'].tolist())
    global_typo_map = generate_global_typo_map(master_df['normalized_name'].tolist())
    
    # --- CANONICALIZATION ---
    master_df = canonicalize_dataset(master_df, filler_words, global_typo_map)
    
    # --- LOCAL CLUSTERING ---
    output_dir = 'cluster-results'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n--- STAGE 4: Starting clustering for {master_df['geo_code'].nunique()} geographical partitions ---")
    for geo_code, partition_df in tqdm(master_df.groupby('geo_code'), desc="Clustering partitions"):
        partition_copy = partition_df.copy()
        
        cluster_map = cluster_partition(partition_copy)
        
        partition_copy['cluster_id'] = partition_copy['canonical_name'].map(cluster_map).fillna(-1).astype(int)
        
        final_data = partition_copy[['cluster_id', 'raw_name']].sort_values(by='cluster_id')
        
        output_filename = f"{geo_code}-clusters.tsv"
        output_path = os.path.join(output_dir, output_filename)
        
        final_data.to_csv(output_path, sep='\t', index=False, header=False)

    print(f"\n✅ End-to-end partitioned clustering complete. Results saved to '{output_dir}'.")
