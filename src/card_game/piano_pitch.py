"""Transposer l'enregistrement d'une note de piano vers une autre note.

Dépendances : pip install numpy librosa soundfile

Exemples :
    python piano_pitch.py Grand_Piano_E4.wav "A#"
    python piano_pitch.py Grand_Piano_E4.wav "#C5" --garder-duree
"""

import argparse
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

DEMI_TONS = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
    "DO": 0,
    "RE": 2,
    "MI": 4,
    "FA": 5,
    "SOL": 7,
    "LA": 9,
    "SI": 11,
}
NOMS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def lire_note(note):
    """'A#', '#A', 'Bb3', 'La#4', 'ré'... -> (classe 0-11, octave ou None)."""
    texte = note.strip().upper().replace("♯", "#").replace("♭", "B").replace("É", "E")
    m = re.fullmatch(r"(#?)(SOL|DO|RE|MI|FA|LA|SI|[A-G])([#B]?)(-?\d)?", texte)
    if not m or (m[1] and m[3]):
        raise ValueError(f"Note non reconnue : {note!r}")
    alteration = m[1] or m[3]
    demi_ton = DEMI_TONS[m[2]] + {"#": 1, "B": -1, "": 0}[alteration]
    octave = None if m[4] is None else int(m[4])
    # Si# et Dob changent d'octave : on le reporte sur l'octave demandée
    if octave is not None:
        octave += demi_ton // 12
    return demi_ton % 12, octave


def detecter_frequence(signal, sr):
    """Fréquence fondamentale (Hz) de la note enregistrée."""
    mono = librosa.to_mono(signal)
    mono, _ = librosa.effects.trim(mono, top_db=40)  # retire les silences
    f0, voise, _ = librosa.pyin(
        mono[: 5 * sr], fmin=26, fmax=4300, sr=sr, frame_length=8192, resolution=0.02
    )
    if not np.any(voise):
        raise ValueError("Impossible de détecter la hauteur de la note.")
    return float(np.median(f0[voise]))


def ajuster_duree(signal, sr, duree):
    """Ramène le signal (canaux, échantillons) à 'duree' secondes."""
    if duree <= 0:
        raise ValueError("La durée doit être positive.")
    n = round(duree * sr)
    longueur = signal.shape[-1]

    if n > longueur:
        # On garde l'attaque intacte et on étire seulement la résonance
        attaque = min(int(0.3 * sr), longueur // 2)
        raccord = min(int(0.05 * sr), attaque)
        debut = attaque - raccord
        reste = signal[:, debut:]
        voulu = n - debut
        etire = librosa.effects.time_stretch(reste, rate=reste.shape[-1] / voulu)
        etire = librosa.util.fix_length(etire, size=voulu)
        fondu = np.linspace(0, 1, raccord)
        etire[:, :raccord] *= fondu
        etire[:, :raccord] += signal[:, debut:attaque] * (1 - fondu)
        return np.concatenate([signal[:, :debut], etire], axis=1)

    if n < longueur:
        # Coupe avec un fondu de sortie pour éviter un "clic"
        resultat = signal[:, :n].copy()
        fondu = min(int(0.15 * sr), n // 2)
        if fondu:
            resultat[:, -fondu:] *= np.linspace(1, 0, fondu)
        return resultat

    return signal


def changer_note(
    fichier_entree,
    note_cible,
    fichier_sortie=None,
    garder_duree=False,
    note_source=None,
    duree=None,
):
    """Crée un fichier audio transposé sur la note demandée.

    fichier_entree : audio contenant UNE seule note de piano
    note_cible     : 'A#', '#C', 'Bb3', 'Sol4'... Sans octave, on prend
                     l'octave la plus proche de la note d'origine
    fichier_sortie : chemin du résultat (généré automatiquement si absent)
    garder_duree   : False = rééchantillonnage (timbre et attaque plus nets,
                     mais la durée change) ; True = durée conservée
    note_source    : ex. 'E4', pour se passer de la détection automatique

    duree          : durée voulue en secondes (prioritaire sur garder_duree
                     pour la longueur finale)

    Retourne le chemin du fichier créé.
    """
    classe, octave = lire_note(note_cible)

    # soundfile : (échantillons, canaux) ; librosa : (canaux, échantillons)
    donnees, sr = sf.read(fichier_entree, dtype="float32", always_2d=True)
    signal = donnees.T

    # Numérotation MIDI : A4 = 69 = 440 Hz
    if note_source is None:
        midi_source = float(librosa.hz_to_midi(detecter_frequence(signal, sr)))
    else:
        c, o = lire_note(note_source)
        if o is None:
            raise ValueError("note_source doit préciser l'octave, ex. 'E4'.")
        midi_source = 12 * (o + 1) + c

    if octave is None:
        midi_cible = classe + 12 * round((midi_source - classe) / 12)
    else:
        midi_cible = 12 * (octave + 1) + classe

    ecart = midi_cible - midi_source  # en demi-tons (corrige aussi l'accordage)
    ratio = 2 ** (ecart / 12)

    if garder_duree:
        resultat = librosa.effects.pitch_shift(
            signal, sr=sr, n_steps=ecart, res_type="soxr_hq"
        )
    else:
        # Lire le son 'ratio' fois plus vite multiplie sa fréquence par 'ratio'
        resultat = librosa.resample(
            signal, orig_sr=sr * ratio, target_sr=sr, res_type="soxr_hq"
        )

    if duree is not None:
        resultat = ajuster_duree(resultat, sr, duree)

    crete = np.max(np.abs(resultat))
    if crete > 0.99:  # évite la saturation
        resultat *= 0.99 / crete

    if fichier_sortie is None:
        nom = f"{NOMS[midi_cible % 12]}{midi_cible // 12 - 1}"
        source = Path(fichier_entree)
        fichier_sortie = source.with_name(f"{source.stem}_vers_{nom}.wav")

    sf.write(fichier_sortie, resultat.T, sr, subtype="PCM_16")
    return str(fichier_sortie)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Transpose une note de piano.")
    p.add_argument("fichier")
    p.add_argument("note", help="ex. A#, #C, Bb3, Sol4")
    p.add_argument("-o", "--sortie")
    p.add_argument("--garder-duree", action="store_true")
    p.add_argument("--source", help="note d'origine, ex. E4")
    p.add_argument("--duree", type=float, help="durée en secondes")
    a = p.parse_args()
    print(changer_note(a.fichier, a.note, a.sortie, a.garder_duree, a.source, a.duree))
