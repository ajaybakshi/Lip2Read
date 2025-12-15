"""
Phoneme to Viseme Mapping Utility

This module provides mapping from ARPAbet phonemes (used in GRID corpus) to
MPEG-4 viseme classes. Visemes are visual representations of phonemes - groups
of phonemes that produce similar lip shapes and facial movements.

MPEG-4 Viseme Standard:
The MPEG-4 standard defines 12 viseme classes that represent distinct visual
phoneme groups. This mapping is commonly used in lip reading and visual speech
recognition research. Each viseme class groups phonemes that have similar
articulatory features and visual appearance.

ARPAbet Phonemes:
The GRID corpus uses ARPAbet phoneme notation, which is a phonetic alphabet
designed for speech recognition. Each phoneme represents a distinct sound unit.

References:
- MPEG-4 Facial Animation Standard
- GRID Corpus documentation
"""

from pathlib import Path
from typing import Dict, List, Tuple


# Mapping from ARPAbet phonemes to MPEG-4 viseme classes (0-11)
ARPABET_TO_VISEME: Dict[str, int] = {
    # Viseme 0: Silence
    'sil': 0,  # Silence
    'sp': 0,   # Short pause
    'spn': 0,  # Spoken noise
    
    # Viseme 1: p/b/m - Bilabials (lips together)
    'p': 1,    # voiceless bilabial plosive
    'b': 1,    # voiced bilabial plosive
    'm': 1,    # bilabial nasal
    
    # Viseme 2: f/v - Labiodentals (lower lip touches upper teeth)
    'f': 2,    # voiceless labiodental fricative
    'v': 2,    # voiced labiodental fricative
    
    # Viseme 3: th/dh - Dental (tongue between teeth)
    'th': 3,   # voiceless dental fricative
    'dh': 3,   # voiced dental fricative
    
    # Viseme 4: t/d/s/z/n/l - Alveolar (tongue touches alveolar ridge)
    't': 4,    # voiceless alveolar plosive
    'd': 4,    # voiced alveolar plosive
    's': 4,    # voiceless alveolar fricative
    'z': 4,    # voiced alveolar fricative
    'n': 4,    # alveolar nasal
    'l': 4,    # alveolar lateral approximant
    
    # Viseme 5: sh/zh/ch/jh - Postalveolar (tongue behind alveolar ridge)
    'sh': 5,   # voiceless postalveolar fricative
    'zh': 5,   # voiced postalveolar fricative
    'ch': 5,   # voiceless postalveolar affricate
    'jh': 5,   # voiced postalveolar affricate
    
    # Viseme 6: k/g/ng - Velar (back of tongue touches soft palate)
    'k': 6,    # voiceless velar plosive
    'g': 6,    # voiced velar plosive
    'ng': 6,   # velar nasal
    
    # Viseme 7: r - Rhotic (r-sound)
    'r': 7,    # alveolar approximant / rhotic
    
    # Viseme 8: aa/ao/ah - Open back vowels
    'aa': 8,   # open back unrounded vowel
    'ao': 8,   # open-mid back rounded vowel
    'ah': 8,   # open central unrounded vowel
    
    # Viseme 9: e/i - Front vowels
    'eh': 9,   # open-mid front unrounded vowel
    'ih': 9,   # near-close near-front unrounded vowel
    'iy': 9,   # close front unrounded vowel
    'ey': 9,   # close-mid front unrounded vowel
    'ae': 9,   # near-open front unrounded vowel
    
    # Viseme 10: o/u - Back rounded vowels
    'ow': 10,  # close-mid back rounded vowel
    'uw': 10,  # close back rounded vowel
    'uh': 10,  # near-close near-back rounded vowel
    'aw': 10,  # open-mid back rounded vowel
    
    # Viseme 11: w/y/er/ax - Glides and schwa
    'w': 11,   # labial-velar approximant
    'y': 11,   # palatal approximant
    'er': 11,  # rhotic vowel / r-colored vowel
    'ax': 11,  # mid central vowel (schwa)
}

# Readable names for each viseme class
VISEME_NAMES: List[str] = [
    'silence',      # 0
    'p_b_m',        # 1
    'f_v',          # 2
    'th',           # 3
    't_d_s_z',      # 4
    'sh_ch_j',      # 5
    'k_g',          # 6
    'r',            # 7
    'aa',           # 8
    'e_i',          # 9
    'o_u',          # 10
    'w_y',          # 11
]


def phoneme_to_viseme(phoneme: str) -> int:
    """
    Convert an ARPAbet phoneme to its corresponding MPEG-4 viseme ID.
    
    Args:
        phoneme: ARPAbet phoneme string (case-insensitive, will be lowercased)
        
    Returns:
        Viseme ID (0-11) corresponding to the phoneme
        
    Raises:
        ValueError: If the phoneme is not found in the mapping
        
    Examples:
        >>> phoneme_to_viseme('p')
        1
        >>> phoneme_to_viseme('aa')
        8
        >>> phoneme_to_viseme('sil')
        0
    """
    phoneme_lower = phoneme.lower().strip()
    
    if phoneme_lower not in ARPABET_TO_VISEME:
        raise ValueError(
            f"Unknown phoneme: '{phoneme}'. "
            f"Known phonemes: {sorted(set(ARPABET_TO_VISEME.keys()))}"
        )
    
    return ARPABET_TO_VISEME[phoneme_lower]


def viseme_to_name(viseme_id: int) -> str:
    """
    Get the readable name for a viseme ID.
    
    Args:
        viseme_id: Viseme ID (0-11)
        
    Returns:
        Readable name string for the viseme
        
    Raises:
        ValueError: If viseme_id is out of valid range (0-11)
        
    Examples:
        >>> viseme_to_name(0)
        'silence'
        >>> viseme_to_name(1)
        'p_b_m'
        >>> viseme_to_name(11)
        'w_y'
    """
    if not 0 <= viseme_id < len(VISEME_NAMES):
        raise ValueError(
            f"Invalid viseme_id: {viseme_id}. "
            f"Valid range: 0-{len(VISEME_NAMES) - 1}"
        )
    
    return VISEME_NAMES[viseme_id]


def get_viseme_distribution(phoneme_list: List[str]) -> Dict[str, int]:
    """
    Count the frequency of each viseme in a sequence of phonemes.
    
    Args:
        phoneme_list: List of ARPAbet phoneme strings
        
    Returns:
        Dictionary mapping viseme names to their counts in the sequence
        
    Examples:
        >>> get_viseme_distribution(['p', 'aa', 't', 'p', 'aa'])
        {'p_b_m': 2, 'aa': 2, 't_d_s_z': 1}
    """
    viseme_counts: Dict[str, int] = {}
    
    for phoneme in phoneme_list:
        try:
            viseme_id = phoneme_to_viseme(phoneme)
            viseme_name = viseme_to_name(viseme_id)
            viseme_counts[viseme_name] = viseme_counts.get(viseme_name, 0) + 1
        except ValueError:
            # Skip unknown phonemes (could also log a warning)
            continue
    
    return viseme_counts


def parse_align_file(align_path: str) -> List[Tuple[int, int, str, int]]:
    """
    Parse a GRID corpus .align file and convert phonemes to visemes.
    
    GRID .align file format:
    Each line contains: start_time end_time phoneme
    Times are in milliseconds.
    
    Args:
        align_path: Path to the .align file
        
    Returns:
        List of tuples: (start_ms, end_ms, phoneme, viseme_id)
        Each tuple represents one phoneme segment with timing and viseme mapping.
        
    Raises:
        FileNotFoundError: If the align file doesn't exist
        ValueError: If the file format is invalid or contains unknown phonemes
        
    Examples:
        >>> parse_align_file('data/raw/GRID/s1/align/bbaf2n.align')
        [(0, 50, 'sil', 0), (50, 100, 'b', 1), ...]
    """
    align_file = Path(align_path)
    
    if not align_file.exists():
        raise FileNotFoundError(f"Alignment file not found: {align_path}")
    
    alignments = []
    
    with open(align_file, 'r') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Parse line: start_time end_time phoneme
            parts = line.split()
            
            if len(parts) < 3:
                raise ValueError(
                    f"Invalid format in {align_path} at line {line_num}: "
                    f"Expected 'start end phoneme', got '{line}'"
                )
            
            try:
                start_ms = int(float(parts[0]))  # Convert to int, handle floats
                end_ms = int(float(parts[1]))
                phoneme = parts[2]
                
                # Convert phoneme to viseme
                viseme_id = phoneme_to_viseme(phoneme)
                
                alignments.append((start_ms, end_ms, phoneme, viseme_id))
                
            except ValueError as e:
                if "Unknown phoneme" in str(e):
                    raise ValueError(
                        f"Unknown phoneme in {align_path} at line {line_num}: {parts[2]}"
                    ) from e
                else:
                    raise ValueError(
                        f"Invalid time values in {align_path} at line {line_num}: "
                        f"start={parts[0]}, end={parts[1]}"
                    ) from e
    
    return alignments


if __name__ == "__main__":
    """
    Test code demonstrating the phoneme-to-viseme mapping functionality.
    """
    print("=" * 60)
    print("Phoneme to Viseme Mapping Test")
    print("=" * 60)
    
    # Test 1: Basic phoneme to viseme conversion
    print("\n1. Testing phoneme_to_viseme():")
    print("-" * 60)
    test_phonemes = ['p', 'b', 'm', 'f', 'v', 'aa', 'iy', 'sil', 'sp']
    for phoneme in test_phonemes:
        viseme_id = phoneme_to_viseme(phoneme)
        viseme_name = viseme_to_name(viseme_id)
        print(f"  {phoneme:4s} -> Viseme {viseme_id:2d} ({viseme_name})")
    
    # Test 2: Viseme ID to name conversion
    print("\n2. Testing viseme_to_name():")
    print("-" * 60)
    for viseme_id in range(len(VISEME_NAMES)):
        name = viseme_to_name(viseme_id)
        print(f"  Viseme {viseme_id:2d} -> {name}")
    
    # Test 3: Viseme distribution
    print("\n3. Testing get_viseme_distribution():")
    print("-" * 60)
    sample_phonemes = [
        'sil', 'p', 'aa', 't', 'aa', 'k', 'aa', 'p', 'aa', 't',
        'aa', 'k', 'aa', 'p', 'aa', 't', 'aa', 'k', 'aa', 'sil'
    ]
    print(f"  Sample phoneme sequence: {' '.join(sample_phonemes)}")
    distribution = get_viseme_distribution(sample_phonemes)
    print("\n  Viseme distribution:")
    for viseme_name, count in sorted(distribution.items()):
        print(f"    {viseme_name:15s}: {count:3d}")
    
    # Test 4: Complete mapping overview
    print("\n4. Complete ARPAbet to Viseme Mapping:")
    print("-" * 60)
    viseme_groups: Dict[int, List[str]] = {}
    for phoneme, viseme_id in sorted(ARPABET_TO_VISEME.items()):
        if viseme_id not in viseme_groups:
            viseme_groups[viseme_id] = []
        viseme_groups[viseme_id].append(phoneme)
    
    for viseme_id in sorted(viseme_groups.keys()):
        viseme_name = viseme_to_name(viseme_id)
        phonemes = ', '.join(sorted(viseme_groups[viseme_id]))
        print(f"  Viseme {viseme_id:2d} ({viseme_name:15s}): {phonemes}")
    
    # Test 5: Example usage with alignment file format
    print("\n5. Example alignment file parsing:")
    print("-" * 60)
    print("  Example .align file content:")
    example_lines = [
        "0 50 sil",
        "50 100 p",
        "100 200 aa",
        "200 250 t",
        "250 300 aa",
        "300 350 k",
        "350 400 aa",
        "400 450 sil"
    ]
    for line in example_lines:
        print(f"    {line}")
    
    print("\n  Parsed alignment (with visemes):")
    example_alignments = []
    for line in example_lines:
        parts = line.split()
        start_ms = int(parts[0])
        end_ms = int(parts[1])
        phoneme = parts[2]
        viseme_id = phoneme_to_viseme(phoneme)
        viseme_name = viseme_to_name(viseme_id)
        example_alignments.append((start_ms, end_ms, phoneme, viseme_id))
        print(f"    {start_ms:4d}-{end_ms:4d} ms: {phoneme:4s} -> Viseme {viseme_id:2d} ({viseme_name})")
    
    # Test 6: Error handling
    print("\n6. Testing error handling:")
    print("-" * 60)
    try:
        phoneme_to_viseme('xyz')
    except ValueError as e:
        print(f"  ✓ Correctly raised ValueError for unknown phoneme: {e}")
    
    try:
        viseme_to_name(99)
    except ValueError as e:
        print(f"  ✓ Correctly raised ValueError for invalid viseme_id: {e}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)

