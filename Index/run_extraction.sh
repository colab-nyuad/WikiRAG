#!/bin/bash

# WikiExtractor Script for Processing Wikipedia Dumps
# 
# This script processes Wikipedia XML dumps for multiple languages
# and creates the wiki_XX files used by the indexing pipeline.
#
# Prerequisites:
# 1. Install WikiExtractor: pip install wikiextractor
# 2. Download Wikipedia dumps for each language from https://dumps.wikimedia.org/
#    Format: {lang}wiki-latest-pages-articles.xml.bz2
# 3. Download templates for each language (optional but recommended)
#    Format: templates-{lang}.json
#
# Output:
# Creates directories for each language containing numbered wiki files:
# - enwiki/AA/wiki_00, wiki_01, ...
# - enwiki/AB/wiki_02, wiki_03, ...
# etc.

# List of languages
languages=(
    "viwiki" "cswiki" "arwiki" "bnwiki" "elwiki"
    "hiwiki" "swwiki" "tlwiki" "kabwiki" "euwiki"
    "zhwiki" "eswiki" "ptwiki" "ruwiki" "jawiki"
    "quwiki" "aywiki"
)

# Loop through each language
for lang in "${languages[@]}"; do
    echo "Processing $lang..."
    
    # Check if dump file exists
    if [ ! -f "${lang}-latest-pages-articles.xml.bz2" ]; then
        echo "Warning: ${lang}-latest-pages-articles.xml.bz2 not found, skipping..."
        continue
    fi
    
    # Run WikiExtractor
    wikiextractor "${lang}-latest-pages-articles.xml.bz2" \
        -ns 0 \
        --json \
        -b 1G \
        --processes 32 \
        --templates "templates-${lang}.json" \
        -o "${lang}"
    
    echo "Completed processing $lang"
done

echo "All extractions completed!"