"""
GRID corpus word-to-viseme mapping.

GRID uses a fixed vocabulary of command words.

We map each word to its dominant viseme based on pronunciation.

"""

# Viseme classes:
# 0: Silence
# 1: P, B, M (lips together)
# 2: F, V (lips-teeth)
# 3: TH (tongue-teeth)
# 4: T, D, N, L (tongue-alveolar)
# 5: K, G, NG (back of tongue)
# 6: S, Z (hissing)
# 7: SH, ZH, CH, J (hushing)
# 8: W (lip rounding)
# 9: R (r-colored)
# 10: Y (palatal)
# 11: AH, AA, AO (open vowels)
# 12: EH, AE, UH (mid vowels)
# 13: IH, IY, UW (closed vowels)

GRID_WORD_TO_VISEME = {
    'sil': 0,
    'sp': 0,
    'bin': 1,
    'blue': 1,
    'by': 1,
    'place': 1,
    'please': 1,
    'four': 2,
    'at': 4,
    'two': 4,
    'now': 4,
    'nine': 4,
    'lay': 4,
    'green': 5,
    'again': 5,
    'set': 6,
    'soon': 6,
    'zero': 6,
    'with': 8,
    'white': 8,
    'one': 8,
    'red': 9,
    'd': 4,
    'e': 12,
    'h': 11,
    'i': 13,
    'k': 5,
    'm': 1,
    'p': 1,
    'q': 5,
    'r': 9,
    'x': 6,
    'f': 2,  # F sound (lips-teeth)
}

def word_to_viseme(word):
    """Convert GRID word to viseme ID."""
    word_lower = word.lower().strip()
    if word_lower in GRID_WORD_TO_VISEME:
        return GRID_WORD_TO_VISEME[word_lower]
    else:
        print(f"Warning: Unknown GRID word '{word}', defaulting to silence (viseme 0)")
        return 0

def parse_grid_align_file(align_path):
    """
    Parse GRID word-level alignment file.
    
    Returns:
        List of tuples: (start_ms, end_ms, word, viseme_id)
    """
    alignment = []
    with open(align_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                start_ms = int(parts[0]) / 100.0
                end_ms = int(parts[1]) / 100.0
                word = parts[2]
                viseme_id = word_to_viseme(word)
                alignment.append((start_ms, end_ms, word, viseme_id))
    return alignment

